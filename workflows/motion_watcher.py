import random
import threading
import time
from datetime import datetime

from core.app import Pet
from core.vision import encode_jpeg


def _now() -> str:
    return f"{datetime.now():%H:%M:%S}"


def _judge(pet: Pet, frame, question: str) -> bool:
    """用不带人设和记忆的单轮提问让视觉模型回答是/否。"""
    answer = pet.llm.chat_vision(
        encode_jpeg(frame, pet.camera.quality),
        [{"role": "user", "content": question}],
    )
    print(f"[{_now()}] 判断: {answer}", flush=True)
    return answer.strip().startswith("是")


def run(pet: Pet, stop: threading.Event) -> None:
    cfg = pet.config.get("watcher", {})
    triggers = cfg.get("triggers", [])
    period = 1.0 / cfg.get("fps", 2)
    last_fired: dict[str, float] = {}
    last_checked: dict[str, float] = {}
    judged_yes: dict[str, bool] = {}

    while not stop.is_set():
        started = time.time()
        try:
            frame = pet.camera.read()
            detections = pet.detector.detect(frame)
            for t in triggers:
                name = t["name"]
                hits = [
                    d for d in detections
                    if d.label in t["labels"] and d.confidence >= t.get("min_conf", 0.5)
                ]
                if not hits:
                    judged_yes[name] = False
                    continue
                question = t.get("judge")
                if question:
                    if started - last_checked.get(name, 0) < t.get("check_interval_seconds", 10):
                        continue
                    last_checked[name] = started
                    yes = _judge(pet, frame, question)
                    entered = yes and not judged_yes.get(name, False)
                    judged_yes[name] = yes
                    if not entered:
                        continue
                if started - last_fired.get(name, 0) < t.get("cooldown_seconds", 300):
                    continue
                last_fired[name] = started
                if t.get("say"):
                    pet.announce(random.choice(t["say"]))
                snapshot = pet.save_snapshot(frame, name)
                labels = "、".join(sorted({d.label for d in hits}))
                prompt = t.get("prompt", "你注意到画面里有{labels}，请记录你看到了什么。").format(labels=labels)
                text = pet.write_log(frame, prompt=prompt, hint=labels)
                print(f"[{_now()}] ({name}) {text} [{snapshot}]", flush=True)
        except Exception as e:
            print(f"[{_now()}] 监视失败: {e}", flush=True)
        stop.wait(max(0.0, period - (time.time() - started)))
