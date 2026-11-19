import queue
import threading
import time
from collections.abc import Callable
from datetime import datetime, time as dtime

from core.base import TTS


def _parse_hours(spec: str | None) -> tuple[dtime, dtime] | None:
    if not spec:
        return None
    start, end = spec.split("-")
    return dtime.fromisoformat(start.strip()), dtime.fromisoformat(end.strip())


class Speaker:
    """统一出声入口。普通播报排队，对话中不播；对话回复用 urgent 直接播。"""

    def __init__(
        self,
        tts: TTS,
        quiet_hours: str | None = None,
        conversation_active: threading.Event | None = None,
    ):
        self.tts = tts
        self.quiet = _parse_hours(quiet_hours)
        self.conversation_active = conversation_active or threading.Event()
        self.speaking = threading.Event()
        # 回调签名 (event, text, duration)；event 为 start / audio / end，duration 仅 audio 事件有意义
        self.listeners: list[Callable[[str, str, float], None]] = []
        self._play_lock = threading.Lock()
        self._queue: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def in_quiet_hours(self) -> bool:
        if not self.quiet:
            return False
        start, end = self.quiet
        now = datetime.now().time()
        return start <= now < end if start <= end else (now >= start or now < end)

    def say(self, text: str, urgent: bool = False) -> None:
        if urgent:
            self._play(text)
        elif self.in_quiet_hours():
            print(f"[speaker] 免打扰时段，跳过播报: {text}", flush=True)
        else:
            self._queue.put(text)

    def _emit(self, event: str, text: str, duration: float = 0.0) -> None:
        for listener in self.listeners:
            try:
                listener(event, text, duration)
            except Exception as e:
                print(f"[speaker] 监听回调失败: {e}", flush=True)

    def _play(self, text: str) -> None:
        with self._play_lock:
            self.speaking.set()
            self.tts.on_audio_start = lambda duration: self._emit("audio", text, duration)
            self._emit("start", text)
            try:
                self.tts.speak(text)
            except Exception as e:
                print(f"[speaker] 播放失败: {e}", flush=True)
            finally:
                self.speaking.clear()
                self._emit("end", text)

    def _worker(self) -> None:
        while True:
            text = self._queue.get()
            try:
                while self.conversation_active.is_set():
                    time.sleep(0.5)
                self._play(text)
            finally:
                self._queue.task_done()
