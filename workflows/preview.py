import threading
import time

import cv2

from core.base import Detection
from core.vision import encode_jpeg

FOCUS_COLOR = (0, 200, 0)      # 关心的目标（猫）：绿色粗框
OTHER_COLOR = (180, 180, 180)  # 其它目标：灰色细框


def draw_detections(frame, detections: list[Detection], focus: set[str] | None = None):
    """在 BGR 图像上画检测框和标签，原地修改并返回 frame。focus 里的类别高亮，其余用灰色。"""
    for d in detections:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        is_focus = not focus or d.label in focus
        color = FOCUS_COLOR if is_focus else OTHER_COLOR
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_focus else 1)
        cv2.putText(
            frame,
            f"{d.label} {d.confidence:.2f}",
            (x1, max(y1 - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return frame


def detect_for_display(detector, frame) -> list[Detection]:
    """优先用不过滤类别的 detect_all，让画面显示所有目标；没有该方法的检测器退回 detect。"""
    detect_all = getattr(detector, "detect_all", None)
    return (detect_all or detector.detect)(frame)


def focus_labels(pet) -> set[str]:
    """宠物关心的类别：detector.classes，没配置时默认只关心猫。"""
    classes = getattr(pet.detector, "classes", None)
    return set(classes) if classes else {"cat"}


class CameraStream:
    """后台线程持续取帧、检测、画框并编码成 JPEG，供 UI 取最新一帧。"""

    def __init__(self, pet, fps: float = 5.0, quality: int = 70):
        self._pet = pet
        self._interval = 1.0 / fps
        self._quality = quality
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def wait_frame(self, last_seq: int, timeout: float = 5.0) -> tuple[int, bytes | None]:
        """阻塞到出现比 last_seq 更新的一帧，超时返回当前帧。"""
        with self._cond:
            self._cond.wait_for(
                lambda: (self._jpeg is not None and self._seq != last_seq) or self._stop.is_set(),
                timeout,
            )
            return self._seq, self._jpeg

    def _loop(self) -> None:
        focus = focus_labels(self._pet)
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                frame = self._pet.camera.read()
                draw_detections(frame, detect_for_display(self._pet.detector, frame), focus)
                jpeg = encode_jpeg(frame, self._quality)
            except Exception as e:
                print(f"[preview] 取帧失败: {e}", flush=True)
                self._stop.wait(2)
                continue
            with self._cond:
                self._jpeg = jpeg
                self._seq += 1
                self._cond.notify_all()
            self._stop.wait(max(0.0, self._interval - (time.monotonic() - started)))
        with self._cond:
            self._cond.notify_all()


def run(pet, stop: threading.Event, window: str = "pet camera") -> None:
    """独立 OpenCV 窗口实时显示摄像头画面并叠加检测结果。按 q 或 Esc 退出。"""
    focus = focus_labels(pet)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while not stop.is_set():
            frame = pet.camera.read()
            draw_detections(frame, detect_for_display(pet.detector, frame), focus)
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        stop.set()
        cv2.destroyWindow(window)
