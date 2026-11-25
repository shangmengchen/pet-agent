import queue
import re
import subprocess
import sys
import tempfile
import threading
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
        sd.play(pcm, rate, device=self.device)
        sd.wait()


def split_sentences(text: str, min_chars: int = 8) -> list[str]:
    """按句末标点拆句；过短的片段并入后一句，避免一次请求只合成两三个字。"""
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?；;\n])", text) if p.strip()]
    merged: list[str] = []
    carry = ""
    for part in parts:
        carry += part
        if len(carry) >= min_chars:
            merged.append(carry)
            carry = ""
    if carry:
        if merged:
            merged[-1] += carry
        else:
            merged.append(carry)
    return merged


@register("tts", "cosyvoice")
class CosyVoiceTTS(TTS):
    """CosyVoice2 本地 TTS。需要先启动官方 fastapi 服务：
        cd CosyVoice && python runtime/python/fastapi/server.py --port 50000 --model_dir <模型目录>

    三种模式，按配置自动选择：
      1. 指令模式（设置 instruct）：/inference_instruct2，用指令控制方言/情绪，必须同时给 ref_audio。
      2. 零样本克隆（只设置 ref_audio + ref_text）：/inference_zero_shot。
      3. 预置音色（都不设置）：/inference_sft，用 voice 指定。

    配置示例：
        tts:
          type: cosyvoice
          base_url: http://localhost:50000
          ref_audio: models/tts/ref.wav       # 指令模式和克隆模式都需要
          instruct: 用河南话说这句话          # <|endofprompt|> 会自动补上
          sample_rate: 24000                  # CosyVoice2 输出采样率，服务端不返回，需自行配置
    长文本按句拆开，边播放边合成下一句，降低首字延迟。
    """

    def __init__(self, cfg: dict, **_):
        self.base_url = cfg.get("base_url", "http://localhost:50000").rstrip("/")
        self.voice = cfg.get("voice", "中文女")
        self.instruct = cfg.get("instruct")
        self.ref_text = cfg.get("ref_text", "")
        self.sample_rate = cfg.get("sample_rate", 24000)
        self.timeout = cfg.get("timeout", 120)
        self.min_chars = cfg.get("min_sentence_chars", 8)
        self.device = cfg.get("device")
        self.ref_audio_path = cfg.get("ref_audio")
        self._ref_bytes: bytes | None = None
        if self.ref_audio_path:
            if not Path(self.ref_audio_path).exists():
                raise FileNotFoundError(f"找不到参考音频: {self.ref_audio_path}")
            self._ref_bytes = Path(self.ref_audio_path).read_bytes()
        if self.instruct and not self._ref_bytes:
            raise ValueError("cosyvoice 指令模式必须配置 ref_audio")
        if self._ref_bytes and not self.instruct and not self.ref_text:
            raise ValueError("cosyvoice 零样本克隆必须同时配置 ref_text")

    def _synthesize(self, text: str) -> np.ndarray:
        """请求服务端合成一句话，返回 int16 PCM（服务端返回不带头的原始 PCM 流）。"""
        import requests

        if self.instruct:
            instruct = self.instruct
            if not instruct.endswith("<|endofprompt|>"):
                instruct += "<|endofprompt|>"
            resp = requests.post(
                f"{self.base_url}/inference_instruct2",
                data={"tts_text": text, "instruct_text": instruct},
                files={"prompt_wav": ("ref.wav", self._ref_bytes, "audio/wav")},
                timeout=self.timeout,
            )
        elif self._ref_bytes:
            resp = requests.post(
                f"{self.base_url}/inference_zero_shot",
                data={"tts_text": text, "prompt_text": self.ref_text},
                files={"prompt_wav": ("ref.wav", self._ref_bytes, "audio/wav")},
                timeout=self.timeout,
            )
        else:
            resp = requests.post(
                f"{self.base_url}/inference_sft",
                data={"tts_text": text, "spk_id": self.voice},
                timeout=self.timeout,
            )
        resp.raise_for_status()
        content = resp.content
        return np.frombuffer(content[: len(content) // 2 * 2], dtype=np.int16)

    def speak(self, text: str) -> None:
        import sounddevice as sd

        sentences = split_sentences(text, self.min_chars)
        if not sentences:
            return
        results: queue.Queue = queue.Queue()
        cancel = threading.Event()

        def produce() -> None:
            try:
                for sentence in sentences:
                    if cancel.is_set():
                        return
                    results.put(self._synthesize(sentence))
            except Exception as e:
                results.put(e)
            finally:
                results.put(None)

        threading.Thread(target=produce, daemon=True).start()
        total_chars = sum(len(s) for s in sentences)
        stream = None
        try:
            while True:
                item = results.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                if len(item) == 0:
                    continue
                if stream is None:
                    if self.on_audio_start:
                        # 总时长在首句播放时还未知，按首句的字均时长估算，供 UI 对齐文字
                        first = len(item) / self.sample_rate
                        self.on_audio_start(first * total_chars / len(sentences[0]))
                    stream = sd.OutputStream(
                        samplerate=self.sample_rate, channels=1, dtype="int16", device=self.device
                    )
                    stream.start()
                stream.write(item.reshape(-1, 1))
        finally:
            cancel.set()
            if stream is not None:
                stream.stop()  # 等缓冲区播完再关闭
                stream.close()
