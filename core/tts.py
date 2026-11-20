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

    def __init__(self, cfg: dict, **_):
        pass

    def speak(self, text: str) -> None:
        print(f"[tts] {text}", flush=True)


@register("tts", "piper")
class PiperTTS(TTS):
    """调用 piper 命令行合成 wav，再用 sounddevice 播放。model 为 .onnx 声音模型路径。"""

    def __init__(self, cfg: dict, **_):
        self.model = cfg["model"]
        if not Path(self.model).exists():
            raise FileNotFoundError(f"找不到 piper 声音模型: {self.model}")
        self.device = cfg.get("device")
        # 语速：0.5-2.0，默认 1.0；降低让停顿更自然
        self.length_scale = cfg.get("length_scale", 1.05)
        # 语调变化量：0.0 完全平坦，越大越有起伏，默认 0.667
        self.noise_scale = cfg.get("noise_scale", 0.667)
        # 音素时长随机性：越大节奏越自然，默认 0.8
        self.noise_w = cfg.get("noise_w", 0.8)
        # 句末停顿（秒）：模拟说完一句话的气口
        self.sentence_pause = cfg.get("sentence_pause", 0.12)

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
                    "--length_scale", str(self.length_scale),
                    "--noise_scale", str(self.noise_scale),
                    "--noise_w", str(self.noise_w),
                    "--sentence_silence", str(self.sentence_pause),
                ],
                check=True,
                capture_output=True,
            )
            with wave.open(str(out), "rb") as w:
                rate = w.getframerate()
                pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        if self.on_audio_start:
            self.on_audio_start(len(pcm) / rate)


@register("tts", "cosyvoice")
class CosyVoiceTTS(TTS):
    """CosyVoice2 本地 TTS，韵律自然度远超 Piper。
    需要先安装并启动 CosyVoice2 HTTP 服务：
        git clone https://github.com/FunAudioLLM/CosyVoice
        cd CosyVoice && pip install -r requirements.txt
        python runtime/python/fastapi/server.py --port 50000

    配置示例：
        tts:
          type: cosyvoice
          base_url: http://localhost:50000   # CosyVoice 服务地址
          voice: 中文女      # 预置音色：中文女 / 中文男 / 日语男 / 粤语女 / 英文女 / 英文男 / 韩语女
          speed: 1.0         # 语速，0.5-2.0
          # 零样本音色克隆（可选）：提供参考音频和对应文本，风格会向参考靠拢
          # ref_audio: path/to/ref.wav
          # ref_text: 参考音频对应的文字
    """

    def __init__(self, cfg: dict, **_):
        self.base_url = cfg.get("base_url", "http://localhost:50000").rstrip("/")
        self.voice = cfg.get("voice", "中文女")
        self.speed = cfg.get("speed", 1.0)
        self.ref_audio = cfg.get("ref_audio")
        self.ref_text = cfg.get("ref_text", "")
        self.device = cfg.get("device")

    def speak(self, text: str) -> None:
        import io
        import wave

        import requests
        import sounddevice as sd

        if self.ref_audio:
            # 零样本克隆：用参考音频的风格合成
            with open(self.ref_audio, "rb") as f:
                resp = requests.post(
                    f"{self.base_url}/inference_zero_shot",
                    data={"tts_text": text, "prompt_text": self.ref_text, "speed": self.speed},
                    files={"prompt_wav": f},
                    timeout=60,
                )
        else:
            # 预置音色
            resp = requests.post(
                f"{self.base_url}/inference_sft",
                json={"tts_text": text, "spk_id": self.voice, "speed": self.speed},
                timeout=60,
            )
        resp.raise_for_status()

        # 解析返回的 wav 字节流并播放
        with wave.open(io.BytesIO(resp.content), "rb") as w:
            rate = w.getframerate()
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        sd.play(pcm, rate, device=self.device)
        sd.wait()
