import base64

import numpy as np
from openai import OpenAI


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

    def __init__(self, config: dict):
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
        return self._client.chat.completions.create(**kwargs).choices[0].message

    def chat(self, messages: list[dict]) -> str:
        return (self.complete(messages).content or "").strip()

    def chat_vision(self, jpeg: bytes, messages: list[dict]) -> str:
        return self.chat(attach_image(messages, jpeg))

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        if not self.embedding_model:
            raise RuntimeError("配置里缺少 llm.embedding_model，无法做向量检索")
        resp = self._embed_client.embeddings.create(model=self.embedding_model, input=texts)
        return [np.asarray(d.embedding, dtype=np.float32) for d in resp.data]
