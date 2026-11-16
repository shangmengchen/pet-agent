from pathlib import Path

import numpy as np


class Segmenter:
    """sherpa-onnx 自带的 silero-vad：喂音频块，吐出切好的整句。"""

    def __init__(self, cfg: dict):
        import sherpa_onnx

        model = Path(cfg["model"])
        if not model.exists():
            raise FileNotFoundError(f"找不到 VAD 模型: {model}")
        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = str(model)
        vad_cfg.silero_vad.min_silence_duration = cfg.get("min_silence_seconds", 0.6)
        vad_cfg.silero_vad.min_speech_duration = cfg.get("min_speech_seconds", 0.25)
        vad_cfg.sample_rate = 16000
        self._vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=30)

    def feed(self, samples: np.ndarray) -> list[np.ndarray]:
        self._vad.accept_waveform(samples)
        segments = []
        while not self._vad.empty():
            segments.append(np.asarray(self._vad.front.samples, dtype=np.float32))
            self._vad.pop()
        return segments

    def reset(self) -> None:
        self._vad.reset()
