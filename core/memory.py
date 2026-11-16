import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

from core.base import Memory
from core.registry import register
from core.vectorstore import VectorStore


class LogStore:
    """生活日志的原始流水，按时间顺序保存。"""

    def __init__(self, db_path: str):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS logs (id INTEGER PRIMARY KEY, ts REAL NOT NULL, text TEXT NOT NULL)"
        )
        self._db.commit()

    def add(self, text: str) -> None:
        with self._lock:
            self._db.execute("INSERT INTO logs (ts, text) VALUES (?, ?)", (time.time(), text))
            self._db.commit()

    def recent(self, n: int = 10) -> list[tuple[float, str]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT ts, text FROM logs ORDER BY id DESC LIMIT ?", (n,)
            ).fetchall()
        return rows[::-1]

    def close(self) -> None:
        with self._lock:
            self._db.close()


@register("context", "vector_memory")
class VectorMemory(Memory):
    """长期记忆：写入时向量化，对话/观察时按语义召回。"""

    title = "长期记忆"

    def __init__(self, cfg: dict, llm, **_):
        self.llm = llm
        self.top_k = cfg.get("top_k", 3)
        self.min_score = cfg.get("min_score", 0.35)
        self.store = VectorStore(cfg.get("db_path", "data/memory.db"), "memories")

    def add(self, text: str) -> None:
        stamped = f"[{datetime.now():%Y-%m-%d %H:%M}] {text}"
        self.store.add(stamped, self.llm.embed([text])[0], source="memory")

    def build(self, query: str) -> str:
        if not query or self.store.count() == 0:
            return ""
        qvec = self.llm.embed([query])[0]
        hits = [t for s, t in self.store.search(qvec, self.top_k) if s >= self.min_score]
        return "\n".join(hits)
