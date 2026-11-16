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
