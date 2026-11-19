import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

from core.base import TTS
from core.registry import register


@register("tts", "print")
class PrintTTS(TTS):
    """不发声，只打印，用于调试。"""

    def __init__(self, cfg: dict):
        pass

    def speak(self, text: str) -> None:
        print(f"[tts] {text}", flush=True)


@register("tts", "piper")
class PiperTTS(TTS):
    """调用 piper 命令行合成 wav，再用 sounddevice 播放。model 为 .onnx 声音模型路径。"""

    def __init__(self, cfg: dict):
        self.model = cfg["model"]
        if not Path(self.model).exists():
            raise FileNotFoundError(f"找不到 piper 声音模型: {self.model}")
        self.device = cfg.get("device")

    def speak(self, text: str) -> None:
        import sounddevice as sd

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out = tmp_path / "out.wav"
            text_file = tmp_path / "input.txt"
            text_file.write_text(text, encoding="utf-8")
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "piper",
                    "--model",
                    self.model,
                    "--input_file",
                    str(text_file),
                    "--output_file",
                    str(out),
                ],
                check=True,
                capture_output=True,
            )
            with wave.open(str(out), "rb") as w:
                rate = w.getframerate()
                pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        if self.on_audio_start:
            self.on_audio_start(len(pcm) / rate)
        sd.play(pcm, rate, device=self.device)
        sd.wait()
