"""Small, multi-label intent router for the pet's chat entry points."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class RouteDecision:
    intent: str
    need_camera: bool = False
    need_memory: bool = False
    need_knowledge: bool = False
    tool_name: str = ""
    confidence: float = 0.0
    reason: str = ""
    fallback: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class IntentRouter:
    """Rule-first router with a cached local-embedding fallback."""

    _CAMERA = re.compile(
        r"摄像头|画面|看一下|看看|你看到|看见|看到了|眼前|现在.*(?:猫|狗|它|他|她|人|东西|桌子|门)|"
        r"(?:猫|狗|它|他|她|人|东西|桌子|门).*(?:在哪|在做什么|有没有|是什么颜色|还在不在|还在|桌上|地上|沙发上)", re.I
    )
    _MEMORY = re.compile(r"记得|之前|上次|昨天|刚才|前几天|以前|我告诉过|你说过|聊过|发生过|记录过")
    _KNOWLEDGE = re.compile(r"说明书|文档|配置|怎么使用|如何使用|项目.*(?:功能|架构|实现)|功能是什么|规则是什么")
    _TIME = re.compile(r"几点|什么时间|现在几号|今天几号|今天星期几|日期")
    _AMBIGUOUS = re.compile(r"这|这个|那个|它|上面|那里|继续|刚刚|你刚才")

    _EXAMPLES = {
        "camera": [
            "看看现在摄像头里的猫在干什么", "你能看到桌子上有什么吗", "眼前的人穿什么颜色的衣服",
            "帮我看一下现在的画面", "猫现在在哪里，有没有在桌上",
        ],
        "memory": [
            "你还记得我之前告诉你的事吗", "上次我们聊到哪里了", "昨天家里发生了什么",
            "我以前跟你说过猫的名字吗", "刚才你观察到了什么",
        ],
        "knowledge": [
            "这个项目的配置怎么修改", "设备使用说明是什么", "帮我查一下文档里的功能",
            "这个功能是怎么实现的", "规则和设定是什么",
        ],
    }

    def __init__(self, llm=None, config: dict | None = None, available_tools: set[str] | None = None):
        self.llm = llm
        self.config = config or {}
        self.available_tools = available_tools or set()
        self.semantic_enabled = bool(self.config.get("semantic_fallback", True))
        self.threshold = float(self.config.get("threshold", 0.58))
        self.margin = float(self.config.get("margin", 0.08))
        self._centroids: dict[str, np.ndarray] | None = None

    def classify(self, text: str) -> RouteDecision:
        value = (text or "").strip()
        camera = bool(self._CAMERA.search(value))
        memory = bool(self._MEMORY.search(value))
        knowledge = bool(self._KNOWLEDGE.search(value))
        tool_name = "get_time" if "get_time" in self.available_tools and self._TIME.search(value) else ""

        if camera or memory or knowledge or tool_name:
            return self._decision(camera, memory, knowledge, tool_name, 0.92, "explicit_rule")

        if self.semantic_enabled and self.llm is not None and self._AMBIGUOUS.search(value):
            try:
                scores = self._semantic_scores(value)
                ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
                best_label, best_score = ranked[0] if ranked else ("", 0.0)
                second_score = ranked[1][1] if len(ranked) > 1 else 0.0
                if best_score >= self.threshold and best_score - second_score >= self.margin:
                    return self._decision(
                        best_label == "camera", best_label == "memory", best_label == "knowledge",
                        "", best_score, "local_embedding",
                    )
                reason = "semantic_no_match" if best_score < self.threshold else "semantic_low_margin"
                return RouteDecision("conversation", confidence=best_score, reason=reason, fallback=True)
            except Exception as exc:
                return RouteDecision("conversation", confidence=0.0, reason=f"semantic_unavailable:{type(exc).__name__}", fallback=True)

        return RouteDecision("conversation", confidence=0.5, reason="default_conversation")

    @staticmethod
    def _decision(camera: bool, memory: bool, knowledge: bool, tool_name: str,
                  confidence: float, reason: str) -> RouteDecision:
        active = sum((camera, memory, knowledge, bool(tool_name)))
        if active > 1:
            intent = "mixed"
        elif camera:
            intent = "visual"
        elif memory:
            intent = "memory"
        elif knowledge:
            intent = "knowledge"
        elif tool_name:
            intent = "tool"
        else:
            intent = "conversation"
        return RouteDecision(intent, camera, memory, knowledge, tool_name,
                             round(float(confidence), 3), reason)

    def _semantic_scores(self, text: str) -> dict[str, float]:
        if self._centroids is None:
            labels, examples = [], []
            for label, phrases in self._EXAMPLES.items():
                labels.extend([label] * len(phrases))
                examples.extend(phrases)
            vectors = self.llm.embed(examples)
            groups: dict[str, list[np.ndarray]] = {}
            for label, vector in zip(labels, vectors):
                arr = np.asarray(vector, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                groups.setdefault(label, []).append(arr / norm if norm else arr)
            self._centroids = {}
            for label, group in groups.items():
                centroid = np.mean(group, axis=0)
                norm = float(np.linalg.norm(centroid))
                self._centroids[label] = centroid / norm if norm else centroid
        query = np.asarray(self.llm.embed([text])[0], dtype=np.float32)
        norm = float(np.linalg.norm(query))
        query = query / norm if norm else query
        return {label: float(np.dot(query, centroid)) for label, centroid in self._centroids.items()}
