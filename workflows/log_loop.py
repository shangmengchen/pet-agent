import threading
from datetime import datetime

from core.app import Pet
from core.observability import span_attribute


def run(pet: Pet, stop: threading.Event, once: bool = False) -> None:
    interval = pet.config["log"]["interval_seconds"]
    while not stop.is_set():
        if pet.conversation_active.is_set() and not once:
            stop.wait(2)
            continue
        try:
            tracing = getattr(pet, "tracing", None)
            root = tracing.span("background.log", attributes={"source": "scheduled_log"}) if tracing else _NullScope()
            with root:
                capture = tracing.span("camera.capture", attributes={"purpose": "scheduled_log"}) if tracing else _NullScope()
                with capture:
                    frame = pet.camera.read()
                    shape = getattr(frame, "shape", None)
                    if shape and len(shape) >= 2:
                        span_attribute("camera.width", int(shape[1]))
                        span_attribute("camera.height", int(shape[0]))
                recent = " ".join(t for _, t in pet.logs.recent(2))
                text = pet.write_log(frame, hint=recent)
                span_attribute("output.chars", len(text))
            print(f"[{datetime.now():%H:%M:%S}] {text}", flush=True)
        except Exception as e:
            print(f"[{datetime.now():%H:%M:%S}] 日志失败: {e}", flush=True)
            if once:
                raise
        if once:
            return
        stop.wait(interval)


class _NullScope:
    def __enter__(self):
        return None

    def __exit__(self, *_):
        return False
