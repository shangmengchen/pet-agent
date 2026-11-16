import threading
import sys

import cv2
import numpy as np


def encode_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return buf.tobytes()


class Camera:
    def __init__(self, config: dict):
        cfg = config["camera"]
        self.quality = cfg.get("jpeg_quality", 85)
        self._lock = threading.Lock()
        # DSHOW speeds up camera startup on Windows; other platforms use OpenCV's default backend.
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(cfg.get("index", 0), backend)
        if not self._cap.isOpened():
            raise RuntimeError(f"无法打开摄像头 index={cfg.get('index', 0)}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.get("width", 640))
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.get("height", 480))

    def read(self) -> np.ndarray:
        with self._lock:
            # 丢弃缓冲里的旧帧，避免拿到几秒前的画面
            for _ in range(2):
                self._cap.grab()
            ok, frame = self._cap.read()
        if not ok:
            raise RuntimeError("摄像头读帧失败")
        return frame

    def close(self) -> None:
        self._cap.release()
