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
        return self.build_for_route(query, None)

    def build_for_route(self, query: str, route: dict | None) -> str:
        if route is not None and not route.get("need_memory", False):
            return ""
        if not query or self.store.count() == 0:
            return ""
        tracing = getattr(self.llm, "tracing", None)
        scope = tracing.span("memory.search", attributes={"query_chars": len(query), "top_k": self.top_k}) if tracing else _NullScope()
        with scope as span:
            qvec = self.llm.embed([query])[0]
            scored = self.store.search(qvec, self.top_k)
            hits = [t for s, t in scored if s >= self.min_score]
            if span:
                span.set_attribute("retrieval.candidates", len(scored))
                span.set_attribute("retrieval.hits", len(hits))
        return "\n".join(hits)


class _NullScope:
    def __enter__(self):
        return None

    def __exit__(self, *_):
        return False
