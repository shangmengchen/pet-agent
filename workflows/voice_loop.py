import random
import threading
import time
from datetime import datetime

from core.app import Pet
from core.audio import Microphone
from core.registry import create
from core.vad import Segmenter
from core.vision import encode_jpeg


def _summarize(pet: Pet) -> None:
    history = list(pet.agent.history)
    pet.agent.history.clear()
    if not history or not pet.memory:
        return
    dialog = "\n".join(
        f"{'主人' if m['role'] == 'user' else pet.config['persona']['name']}: {m['content']}"
        for m in history
    )
    prompt = f"下面是刚结束的一段对话。请用一到两句话总结要记住的事，只写事实，不要加评价。\n\n{dialog}"
    try:
        summary = pet.llm.chat([{"role": "user", "content": prompt}])
        if summary:
            pet.memory.add(f"对话摘要：{summary}")
            print(f"[voice] 已记入长期记忆: {summary}", flush=True)
    except Exception as e:
        print(f"[voice] 对话摘要失败: {e}", flush=True)


def run(pet: Pet, stop: threading.Event) -> None:
    if not pet.speaker:
        raise RuntimeError("语音对话需要 voice.tts，用来播放回复")
    cfg = pet.config["voice"]
    timeout = cfg.get("session_timeout_seconds", 20)
    wake_reply = cfg.get("wake_reply", [])
    speaker = pet.speaker

    mic = Microphone(cfg.get("mic_device"))
    stt = create("stt", cfg["stt"])
    wake = create("wakeword", cfg.get("wakeword", {"type": "always"}))
    vad = Segmenter(cfg["vad"])
    name = pet.config["persona"]["name"]

    in_session = False
    last_active = 0.0
    print("[voice] 开始监听", flush=True)
    try:
        while not stop.is_set():
            chunk = mic.read()
            if chunk is None or speaker.speaking.is_set():
                continue

            requested = pet.wake_requested.is_set()
            if requested:
                pet.wake_requested.clear()
            if not in_session:
                if not requested and not wake.detect(chunk):
                    continue
                in_session = True
                pet.conversation_active.set()
                vad.reset()
                print(f"[voice] 唤醒，开始对话", flush=True)
                if wake_reply:
                    speaker.say(random.choice(wake_reply), urgent=True)
                    mic.flush()
                last_active = time.monotonic()
                continue

            for segment in vad.feed(chunk):
                text = stt.transcribe(segment)
                if not text:
                    continue
                print(f"[{datetime.now():%H:%M:%S}] 你> {text}", flush=True)
                try:
                    camera = pet.camera
                    frame = camera.read()
                    image = encode_jpeg(frame, camera.quality)
                    print(
                        f"[voice] 当前摄像头画面已附加 ({frame.shape[1]}x{frame.shape[0]}, {len(image)} bytes)",
                        flush=True,
                    )
                except Exception as e:
                    print(f"[voice] 摄像头读取失败: {e}", flush=True)
                    reply = "我现在没能读取摄像头画面，请检查摄像头。"
                else:
                    try:
                        reply = pet.agent.chat(text, image=image)
                    except Exception as e:
                        print(f"[voice] 对话失败: {e}", flush=True)
                        continue
                print(f"[{datetime.now():%H:%M:%S}] {name}> {reply}", flush=True)
                speaker.say(reply, urgent=True)
                mic.flush()
                vad.reset()
                last_active = time.monotonic()
                break

            if time.monotonic() - last_active > timeout:
                print("[voice] 对话超时，回到待唤醒", flush=True)
                in_session = False
                wake.reset()
                _summarize(pet)
                pet.conversation_active.clear()
    finally:
        pet.conversation_active.clear()
        mic.close()
