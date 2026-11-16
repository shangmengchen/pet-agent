import queue

import numpy as np


class Microphone:
    """16 kHz 单声道麦克风。后台回调把音频块放进队列，read 取出。"""

    def __init__(self, device=None, sample_rate: int = 16000, block_ms: int = 100):
        import sounddevice as sd

        self.sample_rate = sample_rate
        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self._stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=int(sample_rate * block_ms / 1000),
            device=device,
            callback=self._on_audio,
        )
        self._stream.start()

    def _on_audio(self, indata, frames, time_info, status) -> None:
        try:
            self._q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass

    def read(self, timeout: float = 0.5) -> np.ndarray | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def flush(self) -> None:
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()
