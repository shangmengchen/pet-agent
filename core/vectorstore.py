import sqlite3
import threading
import time
from pathlib import Path

import numpy as np


class VectorStore:
    """SQLite 存向量，numpy 余弦检索。条目量在万级以内够用。"""

    def __init__(self, db_path: str, table: str):
        if not table.isidentifier():
            raise ValueError(f"非法表名: {table}")
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._t = table
        self._lock = threading.Lock()
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.execute(
            f"CREATE TABLE IF NOT EXISTS {table} ("
            "id INTEGER PRIMARY KEY, source TEXT NOT NULL, digest TEXT NOT NULL, "
            "text TEXT NOT NULL, vec BLOB NOT NULL, ts REAL NOT NULL)"
        )
        self._db.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_source ON {table}(source)")
        self._db.commit()

    @staticmethod
    def _norm(vec) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def add(self, text: str, vec, source: str = "", digest: str = "") -> None:
        blob = self._norm(vec).tobytes()
        with self._lock:
            self._db.execute(
                f"INSERT INTO {self._t} (source, digest, text, vec, ts) VALUES (?, ?, ?, ?, ?)",
                (source, digest, text, blob, time.time()),
            )
            self._db.commit()

    def source_digest(self, source: str) -> str | None:
        with self._lock:
            row = self._db.execute(
                f"SELECT digest FROM {self._t} WHERE source = ? LIMIT 1", (source,)
            ).fetchone()
        return row[0] if row else None

    def sources(self) -> set[str]:
        with self._lock:
            rows = self._db.execute(f"SELECT DISTINCT source FROM {self._t}").fetchall()
        return {r[0] for r in rows}

    def delete_source(self, source: str) -> None:
        with self._lock:
            self._db.execute(f"DELETE FROM {self._t} WHERE source = ?", (source,))
            self._db.commit()

    def count(self) -> int:
        with self._lock:
            return self._db.execute(f"SELECT COUNT(*) FROM {self._t}").fetchone()[0]

    def search(self, qvec, k: int) -> list[tuple[float, str]]:
        if k <= 0:
            return []
        with self._lock:
            rows = self._db.execute(f"SELECT text, vec FROM {self._t}").fetchall()
        if not rows:
            return []
        mat = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        scores = mat @ self._norm(qvec)
        top = np.argsort(-scores)[:k]
        return [(float(scores[i]), rows[i][0]) for i in top]

    def close(self) -> None:
        with self._lock:
            self._db.close()
