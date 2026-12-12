"""OpenTelemetry tracing with a local SQLite exporter for the desktop monitor."""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Status, StatusCode

_SECRET_PATTERNS = (
    re.compile(r"(?i)(api[_-]?key|token|secret|password|authorization)\s*[:=]\s*[^\s,;]+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~-]+", re.IGNORECASE),
    re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9.-])"),
    re.compile(r"\b\d{17}[\dXx]\b"),
)


def _clean_text(value: str, limit: int = 400) -> str:
    value = value.replace("\x00", " ")
    for pattern in _SECRET_PATTERNS:
        replacement = "[PII]" if pattern.pattern.startswith("(?<!\\d)") or "@" in pattern.pattern or "17" in pattern.pattern else "[REDACTED]"
        value = pattern.sub(replacement, value)
    return value[:limit]


def _json_safe(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return _clean_text(value) if isinstance(value, str) else value
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value[:100]]
    if isinstance(value, dict):
        return {str(k)[:80]: _json_safe(v) for k, v in list(value.items())[:100]}
    return _clean_text(str(value))


class SQLiteSpanExporter(SpanExporter):
    """Persist completed spans locally. Export errors never escape into app code."""

    def __init__(self, db_path: str, retention_days: int = 14):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.db_path, check_same_thread=False, timeout=5)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS traces (
                trace_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT '',
                started_at_ns INTEGER NOT NULL,
                ended_at_ns INTEGER,
                status TEXT NOT NULL DEFAULT 'running',
                attributes_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS spans (
                span_id TEXT PRIMARY KEY,
                trace_id TEXT NOT NULL,
                parent_span_id TEXT,
                name TEXT NOT NULL,
                started_at_ns INTEGER NOT NULL,
                ended_at_ns INTEGER NOT NULL,
                duration_ms REAL NOT NULL,
                status TEXT NOT NULL,
                attributes_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY(trace_id) REFERENCES traces(trace_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_traces_started ON traces(started_at_ns DESC);
            CREATE INDEX IF NOT EXISTS idx_spans_trace_started ON spans(trace_id, started_at_ns);
            """
        )
        self._db.commit()
        self._prune(retention_days)

    def _prune(self, retention_days: int) -> None:
        cutoff = time.time_ns() - max(1, int(retention_days)) * 86_400_000_000_000
        with self._lock:
            self._db.execute("DELETE FROM traces WHERE started_at_ns < ?", (cutoff,))
            self._db.commit()

    def export(self, spans) -> SpanExportResult:
        try:
            with self._lock:
                for span in spans:
                    ctx = span.context
                    trace_id = f"{ctx.trace_id:032x}"
                    span_id = f"{ctx.span_id:016x}"
                    parent_id = f"{span.parent.span_id:016x}" if span.parent else None
                    attrs = _json_safe(dict(span.attributes or {}))
                    source = str(attrs.get("source", "")) if parent_id is None else ""
                    status = "error" if span.status.status_code is StatusCode.ERROR else "ok"
                    self._db.execute(
                        "INSERT OR IGNORE INTO traces(trace_id,name,source,started_at_ns,status,attributes_json) "
                        "VALUES(?,?,?,?,?,?)",
                        (trace_id, span.name, source, span.start_time, "running", "{}"),
                    )
                    self._db.execute(
                        "INSERT OR REPLACE INTO spans(span_id,trace_id,parent_span_id,name,started_at_ns,ended_at_ns,"
                        "duration_ms,status,attributes_json) VALUES(?,?,?,?,?,?,?,?,?)",
                        (span_id, trace_id, parent_id, span.name, span.start_time, span.end_time,
                         max(0.0, (span.end_time - span.start_time) / 1_000_000), status,
                         json.dumps(attrs, ensure_ascii=False)),
                    )
                    if parent_id is None:
                        self._db.execute(
                            "UPDATE traces SET name=?,source=?,started_at_ns=?,ended_at_ns=?,status=?,attributes_json=? "
                            "WHERE trace_id=?",
                            (span.name, source, span.start_time, span.end_time, status,
                             json.dumps(attrs, ensure_ascii=False), trace_id),
                        )
                self._db.commit()
            return SpanExportResult.SUCCESS
        except Exception as exc:
            print(f"[trace] SQLite 导出失败: {type(exc).__name__}: {exc}", flush=True)
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        with self._lock:
            try:
                self._db.commit()
                self._db.close()
            except Exception:
                pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        with self._lock:
            try:
                self._db.commit()
                return True
            except Exception:
                return False

    def recent(self, limit: int = 50) -> list[dict]:
        limit = max(1, min(int(limit), 200))
        with self._lock:
            rows = self._db.execute(
                "SELECT trace_id,name,source,started_at_ns,ended_at_ns,status,attributes_json "
                "FROM traces ORDER BY started_at_ns DESC LIMIT ?", (limit,)
            ).fetchall()
            results = []
            for row in rows:
                count = self._db.execute("SELECT COUNT(*) FROM spans WHERE trace_id=?", (row["trace_id"],)).fetchone()[0]
                attrs = json.loads(row["attributes_json"] or "{}")
                usage = self._token_usage(row["trace_id"])
                intent = attrs.get("route.intent", attrs.get("intent", ""))
                if not intent:
                    routed = self._db.execute(
                        "SELECT attributes_json FROM spans WHERE trace_id=? ORDER BY started_at_ns LIMIT 20",
                        (row["trace_id"],),
                    ).fetchall()
                    for routed_span in routed:
                        candidate = json.loads(routed_span["attributes_json"] or "{}").get("route.intent")
                        if candidate:
                            intent = candidate
                            break
                results.append({
                    "trace_id": row["trace_id"], "name": row["name"], "source": row["source"],
                    "started_at": datetime.fromtimestamp(row["started_at_ns"] / 1e9).astimezone().isoformat(timespec="seconds"),
                    "duration_ms": round(max(0, (row["ended_at_ns"] or row["started_at_ns"]) - row["started_at_ns"]) / 1e6, 1),
                    "status": row["status"], "span_count": count,
                    "intent": intent,
                    "token_usage": usage,
                })
        return results

    def _token_usage(self, trace_id: str) -> dict:
        rows = self._db.execute(
            "SELECT name,attributes_json FROM spans WHERE trace_id=?", (trace_id,)
        ).fetchall()
        prompt = completion = total = calls = 0
        usage_calls = missing_calls = 0
        by_model: dict[str, dict[str, int]] = {}
        for row in rows:
            attrs = json.loads(row["attributes_json"] or "{}")
            if row["name"] not in {"llm.complete", "llm.embed"}:
                continue
            calls += 1
            if attrs.get("llm.usage_available") is False or (
                "llm.total_tokens" not in attrs and "llm.prompt_tokens" not in attrs
            ):
                missing_calls += 1
                continue
            usage_calls += 1
            in_tokens = int(attrs.get("llm.prompt_tokens", 0) or 0)
            out_tokens = int(attrs.get("llm.completion_tokens", 0) or 0)
            all_tokens = int(attrs.get("llm.total_tokens", in_tokens + out_tokens) or 0)
            prompt += in_tokens
            completion += out_tokens
            total += all_tokens
            model = str(attrs.get("model", "unknown"))
            item = by_model.setdefault(model, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0})
            item["prompt_tokens"] += in_tokens
            item["completion_tokens"] += out_tokens
            item["total_tokens"] += all_tokens
            item["calls"] += 1
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
            "calls": calls,
            "usage_calls": usage_calls,
            "missing_calls": missing_calls,
            "available": calls > 0 and missing_calls == 0,
            "by_model": by_model,
        }

    def get_trace(self, trace_id: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM traces WHERE trace_id=?", (trace_id,)).fetchone()
            if not row:
                return None
            spans = self._db.execute(
                "SELECT * FROM spans WHERE trace_id=? ORDER BY started_at_ns, span_id", (trace_id,)
            ).fetchall()
            token_usage = self._token_usage(trace_id)
        return {
            "trace_id": row["trace_id"], "name": row["name"], "source": row["source"],
            "status": row["status"], "attributes": json.loads(row["attributes_json"] or "{}"),
            "duration_ms": round(max(0, (row["ended_at_ns"] or row["started_at_ns"]) - row["started_at_ns"]) / 1e6, 1),
            "token_usage": token_usage,
            "spans": [{
                "span_id": s["span_id"], "parent_span_id": s["parent_span_id"],
                "name": s["name"], "status": s["status"], "duration_ms": round(s["duration_ms"], 1),
                "attributes": json.loads(s["attributes_json"] or "{}"),
                "started_at_ns": s["started_at_ns"],
            } for s in spans],
        }


class Tracing:
    def __init__(self, config: dict | None = None):
        cfg = config or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.capture_content = bool(cfg.get("capture_content", False))
        self.exporter: SQLiteSpanExporter | None = None
        self.provider: TracerProvider | None = None
        if self.enabled:
            try:
                self.exporter = SQLiteSpanExporter(cfg.get("db_path", "data/traces.db"), cfg.get("retention_days", 14))
                self.provider = TracerProvider(resource=Resource.create({"service.name": "pet-agent"}))
                self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
                self.tracer = self.provider.get_tracer("pet-agent")
            except Exception as exc:
                self.enabled = False
                self.tracer = trace.get_tracer("pet-agent-noop")
                print(f"[trace] 初始化失败，监控已停用: {type(exc).__name__}: {exc}", flush=True)
        else:
            self.tracer = trace.get_tracer("pet-agent-noop")

    def attributes(self, *, text: str | None = None, **attrs) -> dict:
        """Build safe span attributes; raw text is only kept when explicitly enabled."""
        if text is not None:
            attrs["input_summary"] = _clean_text(text) if self.capture_content else f"text chars={len(text)}"
        return {str(key): _json_safe(value) for key, value in attrs.items() if value is not None}

    @contextmanager
    def span(self, name: str, *, attributes: dict | None = None) -> Iterator:
        if not self.enabled:
            yield None
            return
        try:
            with self.tracer.start_as_current_span(name, attributes=attributes or {}) as span:
                try:
                    yield span
                except Exception as exc:
                    span.set_attribute("error.type", type(exc).__name__)
                    if self.capture_content:
                        span.set_attribute("error.message", _clean_text(str(exc), 240))
                    span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                    raise
        except Exception:
            raise

    def recent(self, limit: int = 50) -> list[dict]:
        return self.exporter.recent(limit) if self.exporter else []

    def get_trace(self, trace_id: str) -> dict | None:
        return self.exporter.get_trace(trace_id) if self.exporter else None

    def close(self) -> None:
        if self.provider:
            self.provider.force_flush()
            self.provider.shutdown()


def span_attribute(key: str, value) -> None:
    current = trace.get_current_span()
    if current and current.is_recording() and value is not None:
        current.set_attribute(key, _json_safe(value))
