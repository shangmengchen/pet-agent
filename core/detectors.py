import threading

import numpy as np

from core.base import Detection, Detector
from core.registry import register


@register("detector", "none")
class NullDetector(Detector):
    def __init__(self, cfg: dict, **_):
        pass

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return []


@register("detector", "yolo")
class YoloDetector(Detector):
    """Ultralytics YOLO。weights 可指向自己训练的 .pt / .engine 权重，类别名取自权重本身。"""

    def __init__(self, cfg: dict, **_):
        from ultralytics import YOLO

        self.model = YOLO(cfg["weights"])
        self.conf = cfg.get("conf", 0.4)
        self.imgsz = cfg.get("imgsz", 640)
        self.device = cfg.get("device")
        self.classes = set(cfg["classes"]) if cfg.get("classes") else None
        # 预览窗口和 watcher 会在不同线程里共用同一个模型，推理需要串行
        self._lock = threading.Lock()

    def detect_all(self, frame: np.ndarray) -> list[Detection]:
        """不按 classes 过滤，返回画面里所有检测到的目标（用于预览显示）。"""
        with self._lock:
            res = self.model.predict(
                frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False
            )[0]
        out = []
        for b in res.boxes:
            label = res.names[int(b.cls[0])]
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            out.append(Detection(label, float(b.conf[0]), (x1, y1, x2, y2)))
        return out

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """只返回 classes 里关心的目标；没配 classes 时等同于 detect_all。"""
        detections = self.detect_all(frame)
        if not self.classes:
            return detections
        return [d for d in detections if d.label in self.classes]
