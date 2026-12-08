import json
import time
from collections import deque
from dataclasses import dataclass, field

from core.base import ContextProvider, Memory, Tool
from core.llm_client import LLMClient, attach_image


# ── 情绪系统 ────────────────────────────────────────────────────────────────

MOODS: dict[str, dict] = {
    "开心": {"desc": "心情很好，活蹦乱跳的",     "energy": 0.8},
    "兴奋": {"desc": "超级兴奋，停不下来",        "energy": 1.0},
    "好奇": {"desc": "对什么都很好奇，想探索",    "energy": 0.6},
    "平静": {"desc": "心情平和，安静地待着",      "energy": 0.4},
    "无聊": {"desc": "有点无聊，希望有人陪",      "energy": 0.3},
    "撒娇": {"desc": "想要主人的关注和抚摸",      "energy": 0.5},
    "困":   {"desc": "犯困，昏昏欲睡",           "energy": 0.1},
}

# 聊天后情绪自然过渡（向活跃方向）
_AFTER_CHAT: dict[str, str] = {
    "困":   "平静",
    "无聊": "开心",
    "平静": "好奇",
    "撒娇": "开心",
    "开心": "好奇",
    "好奇": "兴奋",
    "兴奋": "平静",
}

# 长时间没有互动，情绪向低能量方向漂移
_IDLE_DRIFT: dict[str, str] = {
    "兴奋": "开心",
    "开心": "平静",
    "好奇": "平静",
    "撒娇": "无聊",
    "平静": "无聊",
    "无聊": "困",
    "困":   "困",
}

_IDLE_STEP_SECONDS = 1800  # 每 30 分钟无互动漂移一档


@dataclass
class MoodState:
    mood: str = "平静"
    interaction_count: int = 0
    last_active: float = field(default_factory=time.time)
    drifted_steps: int = 0

    def after_interaction(self) -> None:
        self.interaction_count += 1
        self.last_active = time.time()
        self.drifted_steps = 0
        self.mood = _AFTER_CHAT.get(self.mood, self.mood)

    def idle_drift(self) -> None:
        """根据空闲时长，让情绪自然下滑，最多漂移 3 档。"""
        elapsed = time.time() - self.last_active
        target_steps = min(int(elapsed // _IDLE_STEP_SECONDS), 3)
        new_steps = max(0, target_steps - self.drifted_steps)
        for _ in range(new_steps):
            self.mood = _IDLE_DRIFT.get(self.mood, self.mood)
        self.drifted_steps = max(self.drifted_steps, target_steps)

    def set(self, mood: str) -> bool:
        if mood in MOODS:
            self.mood = mood
            self.last_active = time.time()
            self.drifted_steps = 0
            return True
        return False

    @property
    def description(self) -> str:
        return MOODS.get(self.mood, {}).get("desc", "")


# ── 性格配置 ────────────────────────────────────────────────────────────────

class PersonaConfig:
    """从 config['persona'] 解析性格参数，拼出运行时 system prompt 的前缀。"""

    def __init__(self, cfg: dict):
        self.name: str = cfg.get("name", "小团子")
        self.base_prompt: str = cfg.get("system_prompt", "").strip()
        self.log_prompt: str = cfg.get("log_prompt", "请用一到两句话记录你现在看到的画面。")
        # 新增字段，均有默认值，不改原有配置文件也能用
        self.traits: list[str] = cfg.get("traits", [])           # 性格词，如 ["活泼", "好奇", "有点腹黑"]
        self.speaking_style: str = cfg.get("speaking_style", "") # 语气描述，如 "喜欢用省略号，偶尔撒娇"
        self.relationship_title: str = cfg.get("relationship_title", "主人")  # 称呼主人的词

    def render(self, mood: MoodState) -> str:
        """把基础 prompt + 性格 + 当前情绪拼成完整 system prompt。"""
        parts = [self.base_prompt]

        if self.traits:
            parts.append(f"你的性格特点：{', '.join(self.traits)}。")
        if self.speaking_style:
            parts.append(f"说话风格：{self.speaking_style}。")
        if self.relationship_title != "主人":
            parts.append(f'称呼主人为"{self.relationship_title}"。')

        # 注入当前情绪
        mood.idle_drift()
        mood_desc = mood.description
        if mood_desc:
            parts.append(f"你现在的状态：{mood_desc}，请让这种情绪自然地体现在你的回复里，但不要刻意提起。")

        return "\n".join(parts)


# ── 对话摘要写入长期记忆 ────────────────────────────────────────────────────

_SUMMARY_PROMPT = (
    "请以{name}的第一人称，用两到三句话总结刚才这段对话里值得记住的事情，"
    "比如{title}说了什么、发生了什么有趣的事、{name}学到了什么。"
    '语气和{name}平时一样，不要写"总结"二字。'
)


# ── Agent ──────────────────────────────────────────────────────────────────

class Agent:
    def __init__(
        self,
        llm: LLMClient,
        system_prompt: str,
        providers: list[ContextProvider],
        tools: list[Tool],
        max_tool_rounds: int = 3,
        short_term_turns: int = 6,
        persona_cfg: dict | None = None,
        memory: Memory | None = None,
        summarize_every: int = 10,
        max_reactor_rounds: int = 8,
        on_speak: "callable[[str, str], None] | None" = None,
        tracing=None,
    ):
        self.llm = llm
        self.tracing = tracing
        self.providers = providers
        self.max_tool_rounds = max_tool_rounds  # 保留兼容，实际由 max_reactor_rounds 控制
        self.max_reactor_rounds = max_reactor_rounds
        self.history: deque[dict] = deque(maxlen=short_term_turns * 2)
        self.memory = memory
        self.summarize_every = summarize_every
        self._turns_since_summary = 0

        # 展开 MCPServer（一个 server 可暴露多个工具）
        flat_tools: list[Tool] = []
        for t in tools:
            try:
                from core.mcp import MCPServer
                if isinstance(t, MCPServer):
                    flat_tools.extend(t.tools)
                    continue
            except ImportError:
                pass
            flat_tools.append(t)
        self.tools = {t.name: t for t in flat_tools}

        # on_speak 回调：(text: str, mood: str) -> None，Agent 有输出时触发
        self._on_speak = on_speak

        # 性格 & 情绪
        if persona_cfg is not None:
            self.persona = PersonaConfig(persona_cfg)
        else:
            # 兼容旧调用：直接传 system_prompt 字符串
            self.persona = PersonaConfig({"system_prompt": system_prompt})
        self.mood = MoodState()

    # ── system prompt ──────────────────────────────────────────────────────

    @property
    def system_prompt(self) -> str:
        """只读，供外部（如 app.py）取原始基础 prompt。"""
        return self.persona.base_prompt

    def build_system(self, query: str, route: dict | None = None) -> str:
        sections = [self.persona.render(self.mood)]
        for p in self.providers:
            attrs = {"provider": p.title, "query_chars": len(query)}
            scope = self.tracing.span("context.build", attributes=attrs) if self.tracing else _NullScope()
            try:
                with scope as span:
                    builder = getattr(p, "build_for_route", None)
                    text = builder(query, route) if builder and route is not None else p.build(query)
                    if span:
                        span.set_attribute("output.chars", len(text or ""))
                        span.set_attribute("context.included", bool(text))
            except Exception as e:
                print(f"[agent] 上下文 {p.title} 获取失败: {e}", flush=True)
                continue
            if text:
                sections.append(f"## {p.title}\n{text}")
        return "\n\n".join(sections)

    # ── 对外接口 ───────────────────────────────────────────────────────────

    def observe(self, jpeg: bytes, prompt: str, hint: str = "") -> str:
        """看一帧图并回复。hint 用来检索知识/记忆（图像本身无法检索）。"""
        scope = self.tracing.span("agent.observe", attributes={"image_bytes": len(jpeg), "prompt_chars": len(prompt)}) if self.tracing else _NullScope()
        with scope:
            messages = [
                {"role": "system", "content": self.build_system(hint or prompt)},
                {"role": "user", "content": prompt},
            ]
            reply = self._run(attach_image(messages, jpeg))
            if self._on_speak:
                try:
                    self._on_speak(reply, self.mood.mood)
                except Exception:
                    pass
            return reply

    def chat(self, user_text: str, image: bytes | None = None, route: dict | None = None) -> str:
        attrs = {"image_attached": image is not None, "input_chars": len(user_text)}
        if route:
            attrs.update({f"route.{k}": v for k, v in route.items() if v is not None and isinstance(v, (str, int, float, bool))})
        scope = self.tracing.span("agent.chat", attributes=attrs) if self.tracing else _NullScope()
        with scope:
            return self._chat(user_text, image, route)

    def _chat(self, user_text: str, image: bytes | None, route: dict | None) -> str:
        system = self.build_system(user_text, route)
        if image is not None:
            system += (
                "\n\n本轮提问附有刚拍摄的摄像头画面。回答关于眼前场景的问题时，以画面为准，"
                "每个事实都必须能从当前画面直接确认，不能根据常识补全。人物动作、头发长度、"
                "衣物或物体颜色等细节，只有在主体清晰且画面足够近时才回答；否则明确说看不清。"
                "旧记忆和以前助手的回答都不是视觉证据；如果画面与它们冲突，以当前画面为准。"
                "用户质疑或纠正时，先承认可能看错并重新检查画面，不能重复未经画面确认的旧答案。"
            )
        history = self.history
        if image is not None:
            history = [m for m in self.history if m["role"] == "user"]
        messages = [
            {"role": "system", "content": system},
            *history,
            {"role": "user", "content": user_text},
        ]
        if image is not None:
            messages = attach_image(messages, image)
        allowed_tools = {route["tool_name"]} if route and route.get("tool_name") else None
        reply = self._run(messages, allowed_tools=allowed_tools)
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": reply})
        self.mood.after_interaction()

        if self._on_speak:
            try:
                self._on_speak(reply, self.mood.mood)
            except Exception:
                pass

        self._turns_since_summary += 1
        if self.summarize_every > 0 and self._turns_since_summary >= self.summarize_every:
            self._summarize_to_memory()

        return reply

    def set_mood(self, mood: str) -> bool:
        """外部直接设置情绪，返回是否有效。"""
        return self.mood.set(mood)

    # ── 内部 ───────────────────────────────────────────────────────────────

    def _run(self, messages: list[dict], allowed_tools: set[str] | None = None) -> str:
        """Reactor 多轮推理循环。

        每轮：LLM 决定是否调用工具；有工具调用则执行并继续；
        无工具调用则视为最终回复返回。最多 max_reactor_rounds 轮。
        """
        schemas = [
            t.schema() for t in self.tools.values()
            if allowed_tools is None or t.name in allowed_tools
        ]
        if not schemas:
            return self.llm.chat(messages)

        for round_idx in range(self.max_reactor_rounds):
            msg = self.llm.complete(messages, schemas)

            # 无工具调用 → 最终回复
            if not msg.tool_calls:
                return (msg.content or "").strip()

            # 追加 assistant 的 tool_calls 消息
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.function.name,
                            "arguments": c.function.arguments,
                        },
                    }
                    for c in msg.tool_calls
                ],
            })

            # 执行本轮全部工具调用
            for c in msg.tool_calls:
                result = self._call_tool(c, allowed_tools=allowed_tools)
                messages.append({
                    "role": "tool",
                    "tool_call_id": c.id,
                    "content": result,
                })
                print(
                    f"[reactor] round={round_idx+1} tool={c.function.name} -> {result[:80]}",
                    flush=True,
                )

        # 超出轮次，让模型基于已有上下文收尾
        return self.llm.chat(messages)

    def _call_tool(self, call, allowed_tools: set[str] | None = None) -> str:
        tool = self.tools.get(call.function.name)
        if tool is None or (allowed_tools is not None and call.function.name not in allowed_tools):
            return f"未知工具: {call.function.name}"
        try:
            scope = self.tracing.span("tool.execute", attributes={"tool.name": tool.name}) if self.tracing else _NullScope()
            with scope as span:
                result = str(tool.run(**json.loads(call.function.arguments or "{}")))
                if span:
                    span.set_attribute("output.chars", len(result))
                return result
        except Exception as e:
            return f"工具执行出错: {e}"

    def _summarize_to_memory(self) -> None:
        """把最近的对话历史压缩成一条记忆写入长期记忆。"""
        if self.memory is None or len(self.history) < 2:
            return
        self._turns_since_summary = 0

        history_text = "\n".join(
            f"{'主人' if m['role'] == 'user' else self.persona.name}: {m['content']}"
            for m in self.history
            if isinstance(m.get("content"), str)
        )
        summary_prompt = _SUMMARY_PROMPT.format(
            name=self.persona.name,
            title=self.persona.relationship_title,
        )
        messages = [
            {"role": "system", "content": summary_prompt},
            {"role": "user", "content": history_text},
        ]
        try:
            summary = self.llm.chat(messages)
            if summary:
                scope = self.tracing.span("memory.persist", attributes={"text_chars": len(summary), "reason": "conversation_summary"}) if self.tracing else _NullScope()
                with scope:
                    self.memory.add(summary)
        except Exception as e:
            print(f"[agent] 对话摘要写入记忆失败: {e}", flush=True)


class _NullScope:
    def __enter__(self):
        return None

    def __exit__(self, *_):
        return False
