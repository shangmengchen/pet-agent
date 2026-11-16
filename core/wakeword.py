from pathlib import Path

import numpy as np

from core.base import WakeWord
from core.registry import register


@register("wakeword", "always")
class AlwaysWake(WakeWord):
    """不需要唤醒词，任何声音都开始会话。只用于调试语音识别。"""

    def __init__(self, cfg: dict | None = None, **_):
        pass

    def detect(self, samples: np.ndarray) -> bool:
        return True


@register("wakeword", "sherpa_kws")
class SherpaKWS(WakeWord):
    """sherpa-onnx 的 KeywordSpotter。keywords_file 里每行一个唤醒词（需先转成拼音 token）。"""

    def __init__(self, cfg: dict, **_):
        import sherpa_onnx

        files = {k: Path(cfg[k]) for k in ("tokens", "encoder", "decoder", "joiner", "keywords_file")}
        for p in files.values():
            if not p.exists():
                raise FileNotFoundError(f"找不到唤醒词文件: {p}")
        self._kws = sherpa_onnx.KeywordSpotter(
            tokens=str(files["tokens"]),
            encoder=str(files["encoder"]),
            decoder=str(files["decoder"]),
            joiner=str(files["joiner"]),
            keywords_file=str(files["keywords_file"]),
            num_threads=cfg.get("num_threads", 1),
            keywords_score=cfg.get("keywords_score", 1.0),
            keywords_threshold=cfg.get("keywords_threshold", 0.25),
        )
        self._stream = self._kws.create_stream()

    def detect(self, samples: np.ndarray) -> bool:
        self._stream.accept_waveform(16000, samples)
        hit = False
        while self._kws.is_ready(self._stream):
            self._kws.decode_stream(self._stream)
            if self._kws.get_result(self._stream):
                hit = True
                self._kws.reset_stream(self._stream)
        return hit

    def reset(self) -> None:
        self._stream = self._kws.create_stream()
