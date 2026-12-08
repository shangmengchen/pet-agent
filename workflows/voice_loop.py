import random
import threading
import time
from datetime import datetime

from core.app import Pet
from core.audio import Microphone
from core.registry import create
from core.observability import span_attribute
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
        tracing = getattr(pet, "tracing", None)
        root = tracing.span("voice.session_summary", attributes={"source": "voice"}) if tracing else _NullScope()
        with root:
            summary = pet.llm.chat([{"role": "user", "content": prompt}])
            if summary:
                persist = tracing.span("memory.persist", attributes={"text_chars": len(summary), "reason": "voice_session_summary"}) if tracing else _NullScope()
                with persist:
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
                tracing = getattr(pet, "tracing", None)
                root = tracing.span("voice.turn", attributes={"source": "voice"}) if tracing else _NullScope()
                with root:
                    stt_scope = tracing.span("stt.transcribe", attributes={"audio_samples": len(segment)}) if tracing else _NullScope()
                    with stt_scope:
                        text = stt.transcribe(segment)
                        span_attribute("transcript.chars", len(text or ""))
                    if not text:
                        continue
                    print(f"[{datetime.now():%H:%M:%S}] 你> {text}", flush=True)
                    try:
                        if hasattr(pet, "respond"):
                            reply = pet.respond(text, source="voice", speak=True)
                        else:
                            camera = pet.camera
                            frame = camera.read()
                            image = encode_jpeg(frame, camera.quality)
                            reply = pet.agent.chat(text, image=image)
                            speaker.say(reply, urgent=True)
                    except Exception as e:
                        print(f"[voice] 对话失败: {e}", flush=True)
                        continue
                    print(f"[{datetime.now():%H:%M:%S}] {name}> {reply}", flush=True)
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


class _NullScope:
    def __enter__(self):
        return None

    def __exit__(self, *_):
        return False
