from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2（像素）


class Detector(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """frame 为 BGR 图像。"""


class ContextProvider(ABC):
    """往 system prompt 里注入一段上下文（世界观、知识、记忆等）。"""

    title: str = "上下文"

    @abstractmethod
    def build(self, query: str) -> str:
        """返回要注入的文本；没有内容时返回空字符串。"""


class Memory(ContextProvider):
    @abstractmethod
    def add(self, text: str) -> None: ...


class TTS(ABC):
    # 实现方在音频开始播放的瞬间调用，参数是音频时长（秒），供 UI 对齐文字
    on_audio_start: Callable[[float], None] | None = None

    @abstractmethod
    def speak(self, text: str) -> None:
        """阻塞到播放结束。"""


class STT(ABC):
    @abstractmethod
    def transcribe(self, samples: np.ndarray) -> str:
        """samples 为 16 kHz 单声道 float32，返回识别出的文字。"""


class WakeWord(ABC):
    @abstractmethod
    def detect(self, samples: np.ndarray) -> bool:
        """喂入一块 16 kHz 单声道 float32 音频，听到唤醒词返回 True。"""

    def reset(self) -> None:
        pass


class Tool(ABC):
    name: str
    description: str
    parameters: dict = {"type": "object", "properties": {}}

    @abstractmethod
    def run(self, **kwargs) -> str: ...

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
