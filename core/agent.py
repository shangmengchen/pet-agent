import json
from collections import deque

from core.base import ContextProvider, Tool
from core.llm_client import LLMClient, attach_image


class Agent:
    def __init__(
        self,
        llm: LLMClient,
        system_prompt: str,
        providers: list[ContextProvider],
        tools: list[Tool],
        max_tool_rounds: int = 3,
        short_term_turns: int = 6,
    ):
        self.llm = llm
        self.system_prompt = system_prompt
        self.providers = providers
        self.tools = {t.name: t for t in tools}
        self.max_tool_rounds = max_tool_rounds
        self.history: deque[dict] = deque(maxlen=short_term_turns * 2)

    def build_system(self, query: str) -> str:
        sections = [self.system_prompt.strip()]
        for p in self.providers:
            try:
                text = p.build(query)
            except Exception as e:
                print(f"[agent] 上下文 {p.title} 获取失败: {e}", flush=True)
                continue
            if text:
                sections.append(f"## {p.title}\n{text}")
        return "\n\n".join(sections)

    def observe(self, jpeg: bytes, prompt: str, hint: str = "") -> str:
        """看一帧图并回复。hint 用来检索知识/记忆（图像本身无法检索）。"""
        messages = [
            {"role": "system", "content": self.build_system(hint or prompt)},
            {"role": "user", "content": prompt},
        ]
        return self._run(attach_image(messages, jpeg))

    def chat(self, user_text: str) -> str:
        messages = [
            {"role": "system", "content": self.build_system(user_text)},
            *self.history,
            {"role": "user", "content": user_text},
        ]
        reply = self._run(messages)
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def _run(self, messages: list[dict]) -> str:
        schemas = [t.schema() for t in self.tools.values()]
        for _ in range(self.max_tool_rounds if schemas else 0):
            msg = self.llm.complete(messages, schemas)
            if not msg.tool_calls:
                return (msg.content or "").strip()
            messages.append(
                {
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
                }
            )
            for c in msg.tool_calls:
                messages.append(
                    {"role": "tool", "tool_call_id": c.id, "content": self._call_tool(c)}
                )
        return self.llm.chat(messages)

    def _call_tool(self, call) -> str:
        tool = self.tools.get(call.function.name)
        if tool is None:
            return f"未知工具: {call.function.name}"
        try:
            return str(tool.run(**json.loads(call.function.arguments or "{}")))
        except Exception as e:
            return f"工具执行出错: {e}"
