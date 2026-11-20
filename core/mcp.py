"""MCP (Model Context Protocol) 工具支持。

支持两种传输模式：
  - stdio: 启动子进程，通过 stdin/stdout 做 JSON-RPC
  - sse:   连接 HTTP SSE 端点（需要 httpx 和 httpx-sse）

用法（config/dev.yaml）：
  agent:
    tools:
      - type: mcp_server
        name: filesystem
        command: ["npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
      - type: mcp_server
        name: brave_search
        url: http://localhost:3001/sse
        headers:
          Authorization: Bearer <token>
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from typing import Any

from core.base import Tool
from core.registry import register


# ── JSON-RPC helpers ──────────────────────────────────────────────────────

def _rpc(method: str, params: dict | None = None, id_: int = 1) -> dict:
    return {"jsonrpc": "2.0", "id": id_, "method": method, "params": params or {}}


def _ok(resp: dict) -> Any:
    if "error" in resp:
        raise RuntimeError(f"MCP error {resp['error'].get('code')}: {resp['error'].get('message')}")
    return resp.get("result")


# ── Stdio transport ───────────────────────────────────────────────────────

class _StdioTransport:
    """启动子进程，逐行读写 JSON-RPC。"""

    def __init__(self, command: list[str], env: dict | None = None):
        import os
        self._proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, **(env or {})},
        )
        self._lock = threading.Lock()
        self._id = 0

    def call(self, method: str, params: dict | None = None) -> Any:
        with self._lock:
            self._id += 1
            req = _rpc(method, params, self._id)
            line = json.dumps(req).encode() + b"\n"
            self._proc.stdin.write(line)
            self._proc.stdin.flush()
            raw = self._proc.stdout.readline()
            if not raw:
                raise RuntimeError("MCP server closed stdout")
            return _ok(json.loads(raw))

    def close(self) -> None:
        try:
            self._proc.stdin.close()
            self._proc.wait(timeout=5)
        except Exception:
            self._proc.kill()


# ── SSE transport ─────────────────────────────────────────────────────────

class _SSETransport:
    """通过 HTTP POST + SSE 流调用远端 MCP server。"""

    def __init__(self, url: str, headers: dict | None = None):
        try:
            import httpx
        except ImportError as e:
            raise ImportError("SSE 模式需要安装 httpx: pip install httpx") from e
        base = url.rstrip("/")
        # 兼容 /sse 结尾的端点：消息发到 /messages
        self._rpc_url = base.replace("/sse", "") + "/messages" if base.endswith("/sse") else base
        self._headers = headers or {}
        self._client = httpx.Client(headers=self._headers, timeout=60)
        self._id = 0
        self._lock = threading.Lock()

    def call(self, method: str, params: dict | None = None) -> Any:
        with self._lock:
            self._id += 1
            req = _rpc(method, params, self._id)
            resp = self._client.post(self._rpc_url, json=req)
            resp.raise_for_status()
            return _ok(resp.json())

    def close(self) -> None:
        self._client.close()


# ── 单个 MCP 工具包装 ─────────────────────────────────────────────────────

class _MCPToolWrapper(Tool):
    """把一个 MCP server 暴露的工具包装成 Tool 接口。"""

    def __init__(self, transport, tool_def: dict):
        self.name: str = tool_def["name"]
        self.description: str = tool_def.get("description", "")
        schema = tool_def.get("inputSchema", {})
        self.parameters: dict = schema if schema else {"type": "object", "properties": {}}
        self._transport = transport

    def run(self, **kwargs) -> str:
        result = self._transport.call("tools/call", {"name": self.name, "arguments": kwargs})
        # MCP tools/call 返回 {content: [{type, text}]}
        if isinstance(result, dict):
            content = result.get("content", [])
            parts = [c.get("text", "") for c in content if c.get("type") == "text"]
            return "\n".join(parts) if parts else json.dumps(result)
        return str(result)

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ── MCPServer：一个 server 可能暴露多个工具 ───────────────────────────────

@register("tool", "mcp_server")
class MCPServer:
    """
    不是单个 Tool，而是一组工具的工厂。
    app.py 在 create("tool", cfg, ...) 时会得到这个对象；
    Agent.__init__ 需要识别它并展开成多个 Tool。
    """

    def __init__(self, cfg: dict, **_):
        self.server_name: str = cfg.get("name", "mcp")
        transport_timeout = cfg.get("timeout", 30)

        if "command" in cfg:
            command = cfg["command"]
            if isinstance(command, str):
                import shlex
                command = shlex.split(command)
            env = cfg.get("env")
            self._transport = _StdioTransport(command, env)
        elif "url" in cfg:
            self._transport = _SSETransport(cfg["url"], cfg.get("headers"))
        else:
            raise ValueError(f"mcp_server 配置缺少 command 或 url: {cfg}")

        # 握手 + 获取工具列表
        self._tools: list[_MCPToolWrapper] = []
        self._init(transport_timeout)

    def _init(self, timeout: int) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                self._transport.call("initialize", {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "pet-agent", "version": "0.1"},
                })
                result = self._transport.call("tools/list")
                for t in result.get("tools", []):
                    self._tools.append(_MCPToolWrapper(self._transport, t))
                print(f"[mcp] {self.server_name}: {len(self._tools)} 个工具已加载", flush=True)
                return
            except Exception as e:
                print(f"[mcp] {self.server_name} 初始化中: {e}", flush=True)
                time.sleep(1)
        raise RuntimeError(f"MCP server '{self.server_name}' 初始化超时")

    @property
    def tools(self) -> list[_MCPToolWrapper]:
        return self._tools

    def close(self) -> None:
        self._transport.close()
