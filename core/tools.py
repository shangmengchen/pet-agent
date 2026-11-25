from datetime import datetime

from core.base import Tool
from core.registry import register


@register("tool", "get_time")
class GetTime(Tool):
    name = "get_time"
    description = "获取当前日期和时间"

    def __init__(self, cfg: dict, **_):
        pass

    def run(self, **kwargs) -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@register("tool", "look")
class Look(Tool):
    """让大模型主动查看摄像头画面，可附带一个想确认的问题。

    可在配置里给一个独立的 detector，让每次看都跑 YOLO（或别的检测器），
    不受全局 detector 设置影响；没配就用 Pet 的全局检测器。
    """

    name = "look"
    description = "用摄像头看一眼当前画面，先用 YOLO 检测画面里的目标，再用视觉大模型回答问题"
    parameters = {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": '想从画面里确认什么，例如"桌上有没有东西"，可以不填',
            }
        },
    }

    def __init__(self, cfg: dict, pet=None, **_):
        # pet 在 Pet.__init__ 完成后才有 agent，但 run() 只在对话中调用，届时已就位
        self._pet = pet
        self._detector_cfg = cfg.get("detector")  # 本工具专属检测器配置
        self._detector = None  # 懒加载：第一次 run 时才创建，避免注册即加载

    @property
    def detector(self):
        """返回本工具自己的检测器；没配就用 Pet 的全局检测器。"""
        if self._detector is None and self._detector_cfg is not None:
            from core.registry import create
            self._detector = create("detector", self._detector_cfg)
        if self._detector is not None:
            return self._detector
        return self._pet.detector if self._pet is not None else None

    def run(self, question: str = "", **_) -> str:
        if self._pet is None:
            return "摄像头不可用（未传入 Pet 实例）"
        try:
            from core.vision import encode_jpeg

            pet = self._pet
            frame = pet.camera.read()
            detector = self.detector
            # 每次看都跑检测器；配成 yolo 即 YOLO 推理
            detections = detector.detect(frame) if detector is not None else []

            if detections:
                labels = "、".join(sorted({d.label for d in detections}))
                detected_msg = f"画面里检测到：{labels}。"
            else:
                labels = ""
                detected_msg = "画面里没有检测到特定目标。"

            if question:
                # 把检测结果一并交给 VLM，让它结合画面和检测结果回答
                prompt = f"{detected_msg}{question}"
                answer = pet.agent.observe(
                    encode_jpeg(frame, pet.camera.quality),
                    prompt,
                    hint=labels or question,
                )
                return f"{detected_msg}{answer}"

            return detected_msg
        except Exception as e:
            return f"看摄像头失败：{e}"
