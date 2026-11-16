from pathlib import Path

import numpy as np

from core.base import STT
from core.registry import register


@register("stt", "sherpa_sensevoice")
class SherpaSenseVoice(STT):
    """sherpa-onnx 的 SenseVoice 离线识别，中文效果好，ARM 上也有现成包。"""

    def __init__(self, cfg: dict, **_):
        import sherpa_onnx

        model, tokens = Path(cfg["model"]), Path(cfg["tokens"])
        for p in (model, tokens):
            if not p.exists():
                raise FileNotFoundError(f"找不到 STT 模型文件: {p}")
        self._rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model),
            tokens=str(tokens),
            num_threads=cfg.get("num_threads", 2),
            use_itn=True,
            language=cfg.get("language", "auto"),
        )

    def transcribe(self, samples: np.ndarray) -> str:
        stream = self._rec.create_stream()
        stream.accept_waveform(16000, samples)
        self._rec.decode_stream(stream)
        return stream.result.text.strip()
