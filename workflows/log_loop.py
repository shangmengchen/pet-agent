import threading
from datetime import datetime

from core.app import Pet


def run(pet: Pet, stop: threading.Event, once: bool = False) -> None:
    interval = pet.config["log"]["interval_seconds"]
    while not stop.is_set():
        if pet.conversation_active.is_set() and not once:
            stop.wait(2)
            continue
        try:
            recent = " ".join(t for _, t in pet.logs.recent(2))
            text = pet.write_log(pet.camera.read(), hint=recent)
            print(f"[{datetime.now():%H:%M:%S}] {text}", flush=True)
        except Exception as e:
            print(f"[{datetime.now():%H:%M:%S}] 日志失败: {e}", flush=True)
            if once:
                raise
        if once:
            return
        stop.wait(interval)
