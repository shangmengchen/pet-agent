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
    """让大模型主动查看摄像头画面，可附带一个想确认的问题。"""

    name = "look"
    description = "用摄像头看一眼当前画面，可以附带一个想确认的问题"
    parameters = {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "想从画面里确认什么，例如"桌上有没有东西"，可以不填",
            }
        },
    }

    def __init__(self, cfg: dict, pet=None, **_):
        # pet 在 Pet.__init__ 完成后才有 agent，但 run() 只在对话中调用，届时已就位
        self._pet = pet

    def run(self, question: str = "", **_) -> str:
        if self._pet is None:
            return "摄像头不可用（未传入 Pet 实例）"
        try:
            from core.vision import encode_jpeg

            pet = self._pet
            frame = pet.camera.read()
            detections = pet.detector.detect(frame)

            if detections:
                labels = "、".join(sorted({d.label for d in detections}))
                detected_msg = f"画面里检测到：{labels}。"
            else:
                labels = ""
                detected_msg = "画面里没有检测到特定目标。"

            if question:
                answer = pet.agent.observe(
                    encode_jpeg(frame, pet.camera.quality),
                    question,
                    hint=labels or question,
                )
                return f"{detected_msg}{answer}"

            return detected_msg
        except Exception as e:
            return f"看摄像头失败：{e}"
