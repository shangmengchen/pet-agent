import base64

import numpy as np
from openai import OpenAI

from core.observability import span_attribute


def attach_image(messages: list[dict], jpeg: bytes) -> list[dict]:
    """返回新消息列表，JPEG 附加到最后一条 user 消息上。"""
    data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
    msgs = [dict(m) for m in messages]
    last = msgs[-1]
    if last["role"] != "user":
        raise ValueError("最后一条消息必须是 user")
    last["content"] = [
        {"type": "text", "text": last["content"]},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]
    return msgs


class LLMClient:
    """OpenAI 兼容后端封装。Ollama / vLLM / RKLLM-server 对业务代码无差别。"""

    def __init__(self, config: dict, tracing=None):
        self.tracing = tracing
        cfg = config["llm"]
        provider = cfg["providers"][cfg["provider"]]
        self.model = provider["model"]
        self.embedding_model = provider.get("embedding_model")
        self.max_tokens = cfg.get("max_tokens", 200)
        timeout = cfg.get("timeout", 120)
        api_key = provider.get("api_key") or "none"
        self._client = OpenAI(base_url=provider["base_url"], api_key=api_key, timeout=timeout)
        self._embed_client = OpenAI(
            base_url=provider.get("embedding_base_url", provider["base_url"]),
            api_key=provider.get("embedding_api_key", api_key),
            timeout=timeout,
        )

    def complete(self, messages: list[dict], tools: list[dict] | None = None):
        kwargs = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        if tools:
            kwargs["tools"] = tools
        attrs = {
            "model": self.model,
            "message_count": len(messages),
            "tool_count": len(tools or []),
            "image_attached": any(
                isinstance(m.get("content"), list)
                and any(part.get("type") == "image_url" for part in m["content"] if isinstance(part, dict))
                for m in messages
            ),
        }
        scope = self.tracing.span("llm.complete", attributes=attrs) if self.tracing else _null_scope()
        with scope as span:
            response = self._client.chat.completions.create(**kwargs)
            usage = getattr(response, "usage", None)
            if usage is not None:
                span_attribute("llm.prompt_tokens", getattr(usage, "prompt_tokens", 0) or 0)
                span_attribute("llm.completion_tokens", getattr(usage, "completion_tokens", 0) or 0)
                span_attribute("llm.total_tokens", getattr(usage, "total_tokens", 0) or 0)
                span_attribute("llm.usage_available", True)
            else:
                span_attribute("llm.usage_available", False)
            msg = response.choices[0].message
            span_attribute("output.chars", len(msg.content or ""))
            span_attribute("tool_calls", len(msg.tool_calls or []))
            return msg

    def chat(self, messages: list[dict]) -> str:
        return (self.complete(messages).content or "").strip()

    def chat_vision(self, jpeg: bytes, messages: list[dict]) -> str:
        return self.chat(attach_image(messages, jpeg))

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        if not self.embedding_model:
            raise RuntimeError("配置里缺少 llm.embedding_model，无法做向量检索")
        scope = self.tracing.span(
            "llm.embed", attributes={"model": self.embedding_model, "input_count": len(texts)}
        ) if self.tracing else _null_scope()
        with scope as span:
            resp = self._embed_client.embeddings.create(model=self.embedding_model, input=texts)
            usage = getattr(resp, "usage", None)
            if usage is not None:
                prompt_tokens = getattr(usage, "prompt_tokens", None)
                if prompt_tokens is None:
                    prompt_tokens = getattr(usage, "total_tokens", 0)
                span_attribute("llm.prompt_tokens", prompt_tokens or 0)
                span_attribute("llm.completion_tokens", 0)
                span_attribute("llm.total_tokens", getattr(usage, "total_tokens", prompt_tokens or 0) or 0)
            else:
                span_attribute("llm.usage_available", False)
            return [np.asarray(d.embedding, dtype=np.float32) for d in resp.data]


class _null_scope:
    def __enter__(self):
        return None

    def __exit__(self, *_):
        return False
