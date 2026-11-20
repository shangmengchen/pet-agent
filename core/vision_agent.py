"""视觉子 Agent。

主 Agent 通过 VisionAgentTool 调用它，对主 Agent 完全透明。
VisionAgent 有独立的系统提示（专注视觉分析），有自己的 Reactor 循环，
可以拍多张、对比、追踪，最终返回结构化文本结果给主 Agent。

用法（config/dev.yaml）：
  agent:
    tools:
      - type: vision_agent
        detector:
          type: yolo
          weights: yolov8n.pt
          conf: 0.4
        max_rounds: 4         # 子 agent 内部最多几轮推理
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from core.base import Tool
from core.registry import register

if TYPE_CHECKING:
    from core.app import Pet


_VISION_SYSTEM = """你是一个专注于视觉分析的子系统。你的唯一职责是分析摄像头画面。

规则：
- 只描述你真实观察到的内容，不推测画面外的事。
- 如果需要多看几次才能确认，可以调用工具多次。
- 最终回复要简洁，只给出对主系统有用的事实，不加废话。
- 不用宠物语气，用客观描述。
"""


class VisionAgent:
    """独立的视觉推理 agent，有自己的 Reactor 循环。"""

    def __init__(self, llm, detector, camera_getter, max_rounds: int = 4):
        self._llm = llm
        self._detector = detector
        self._camera_getter = camera_getter  # callable -> Camera，延迟创建
        self._max_rounds = max_rounds

    # ── 工具定义 ─────────────────────────────────────────────────────────────

    def _schema_snapshot(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "snapshot",
                "description": "拍一张摄像头画面，返回 YOLO 检测结果和画面描述",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "想从这张画面里确认什么",
                        }
                    },
                },
            },
        }

    def _do_snapshot(self, question: str = "") -> str:
        from core.vision import encode_jpeg

        camera = self._camera_getter()
        frame = camera.read()
        detections = self._detector.detect(frame)
        jpeg = encode_jpeg(frame, camera.quality)

        if detections:
            labels = "、".join(sorted({d.label for d in detections}))
            det_text = f"YOLO 检测到：{labels}。"
        else:
            det_text = "YOLO 未检测到目标。"

        if question:
            # 单次 VLM 调用：不带人设，只分析图像
            msgs = [
                {"role": "system", "content": "你是一个图像分析助手，简洁客观地回答问题。"},
                {"role": "user", "content": f"{det_text}{question}"},
            ]
            from core.llm_client import attach_image
            answer = self._llm.chat(attach_image(msgs, jpeg))
            return f"{det_text}{answer}"
        return det_text

    # ── Reactor 循环 ──────────────────────────────────────────────────────────

    def run(self, task: str) -> str:
        """给定一个视觉任务描述，自主推理后返回结果文本。"""
        schemas = [self._schema_snapshot()]
        messages = [
            {"role": "system", "content": _VISION_SYSTEM},
            {"role": "user", "content": task},
        ]

        for _ in range(self._max_rounds):
            msg = self._llm.complete(messages, schemas)
            if not msg.tool_calls:
                return (msg.content or "视觉分析完成，无额外信息。").strip()

            # 追加 assistant 的 tool_calls 消息
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.function.name, "arguments": c.function.arguments},
                    }
                    for c in msg.tool_calls
                ],
            })

            # 执行每个 tool call
            for c in msg.tool_calls:
                try:
                    args = json.loads(c.function.arguments or "{}")
                    if c.function.name == "snapshot":
                        result = self._do_snapshot(**args)
                    else:
                        result = f"未知工具: {c.function.name}"
                except Exception as e:
                    result = f"工具执行出错: {e}"
                messages.append({"role": "tool", "tool_call_id": c.id, "content": result})

        # 超出轮次，让模型收尾
        return self._llm.chat(messages)


# ── VisionAgentTool：主 Agent 调用的工具入口 ──────────────────────────────────

@register("tool", "vision_agent")
class VisionAgentTool(Tool):
    """把 VisionAgent 包装成一个标准 Tool，主 Agent 通过 tool calling 调用。"""

    name = "vision_agent"
    description = (
        "调用视觉子系统执行视觉任务。子系统会自主决定拍几次、怎么分析，"
        "最终返回结果。适合需要多步推理的视觉任务，如追踪、对比、判断。"
    )
    parameters = {
        "type": "object",
        "required": ["task"],
        "properties": {
            "task": {
                "type": "string",
                "description": "视觉任务描述，例如：判断桌上有没有猫，或者描述当前房间里的情况",
            }
        },
    }

    def __init__(self, cfg: dict, pet=None, **_):
        self._pet = pet
        self._max_rounds = cfg.get("max_rounds", 4)
        self._detector_cfg = cfg.get("detector")
        self._detector = None
        self._agent: VisionAgent | None = None

    def _get_detector(self):
        if self._detector is None:
            if self._detector_cfg:
                from core.registry import create
                self._detector = create("detector", self._detector_cfg)
            elif self._pet is not None:
                self._detector = self._pet.detector
            else:
                from core.detectors import NullDetector
                self._detector = NullDetector({})
        return self._detector

    def _get_agent(self) -> VisionAgent:
        if self._agent is None:
            if self._pet is None:
                raise RuntimeError("vision_agent 工具需要 pet 实例（通过 app.py 传入）")
            self._agent = VisionAgent(
                llm=self._pet.llm,
                detector=self._get_detector(),
                camera_getter=lambda: self._pet.camera,
                max_rounds=self._max_rounds,
            )
        return self._agent

    def run(self, task: str = "", **_) -> str:
        if not task:
            return "请提供视觉任务描述"
        try:
            return self._get_agent().run(task)
        except Exception as e:
            return f"视觉子系统出错: {e}"
