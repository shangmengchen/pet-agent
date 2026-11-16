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

    def detect(self, frame: np.ndarray) -> list[Detection]:
        res = self.model.predict(
            frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]
        out = []
        for b in res.boxes:
            label = res.names[int(b.cls[0])]
            if self.classes and label not in self.classes:
                continue
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            out.append(Detection(label, float(b.conf[0]), (x1, y1, x2, y2)))
        return out
