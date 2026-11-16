import hashlib
from pathlib import Path

from core.base import ContextProvider
from core.registry import register
from core.vectorstore import VectorStore

_SUFFIXES = {".md", ".txt"}


def _chunk(text: str, max_chars: int) -> list[str]:
    chunks, buf = [], ""
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        while len(para) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(para[:max_chars])
            para = para[max_chars:]
        if buf and len(buf) + len(para) + 2 > max_chars:
            chunks.append(buf)
            buf = ""
        buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        chunks.append(buf)
    return chunks


def _files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in _SUFFIXES)


@register("context", "files")
class FileKnowledge(ContextProvider):
    """目录式知识库。
    always_dir：世界观/设定，每次全文注入（保持精简）。
    docs_dir：资料库，切块向量化后按问题检索，文件变动时启动自动重建索引。
    """

    title = "世界观与知识"

    def __init__(self, cfg: dict, llm, **_):
        self.llm = llm
        self.always_dir = Path(cfg.get("always_dir", "knowledge/world"))
        self.docs_dir = Path(cfg.get("docs_dir", "knowledge/docs"))
        self.top_k = cfg.get("top_k", 3)
        self.min_score = cfg.get("min_score", 0.35)
        self.chunk_chars = cfg.get("chunk_chars", 300)
        self.store = VectorStore(cfg.get("db_path", "data/knowledge.db"), "knowledge")
        self._synced = False
        try:
            self._sync()
        except Exception as e:
            print(f"[knowledge] 初始化索引失败，将在检索时重试: {e}", flush=True)

    def _sync(self) -> None:
        current = set()
        updates = []
        for path in _files(self.docs_dir):
            source = str(path)
            current.add(source)
            text = path.read_text(encoding="utf-8")
            digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
            if self.store.source_digest(source) == digest:
                continue
            chunks = _chunk(text, self.chunk_chars)
            if not chunks:
                updates.append((source, digest, []))
                continue
            vectors = self.llm.embed(chunks)
            if len(vectors) != len(chunks):
                raise RuntimeError(f"embedding 返回数量不匹配: {source}")
            updates.append((source, digest, list(zip(chunks, vectors))))

        for source, digest, items in updates:
            self.store.delete_source(source)
            for chunk, vec in items:
                self.store.add(chunk, vec, source=source, digest=digest)
        for stale in self.store.sources() - current:
            self.store.delete_source(stale)
        self._synced = True

    def _always(self) -> str:
        parts = [p.read_text(encoding="utf-8").strip() for p in _files(self.always_dir)]
        return "\n\n".join(p for p in parts if p)

    def build(self, query: str) -> str:
        if not self._synced:
            self._sync()
        parts = []
        always = self._always()
        if always:
            parts.append(always)
        if query and self.store.count() > 0:
            qvec = self.llm.embed([query])[0]
            hits = [t for s, t in self.store.search(qvec, self.top_k) if s >= self.min_score]
            if hits:
                parts.append("相关资料：\n" + "\n---\n".join(hits))
        return "\n\n".join(parts)
