from core import detectors, knowledge, memory, stt, tools, tts, wakeword  # noqa: F401  导入即注册内置组件
from core import mcp, vision_agent  # noqa: F401  注册 mcp_server 和 vision_agent 工具
import re
import threading
from datetime import datetime
from pathlib import Path

from core.agent import Agent
from core.base import Memory
from core.llm_client import LLMClient
from core.memory import LogStore
from core.registry import create, load_plugins
from core.speaker import Speaker
from core.vision import Camera, encode_jpeg


class Pet:
    """按配置装配所有组件。摄像头延迟创建，纯文本对话不需要它。"""

    def __init__(self, config: dict):
        self.config = config
        load_plugins(config.get("plugins", []))

        self.llm = LLMClient(config)
        self.detector = create("detector", config.get("detector", {"type": "none"}))
        self.logs = LogStore(config["log"]["db_path"])

        providers = [create("context", c, llm=self.llm) for c in config.get("context", [])]
        self.memory: Memory | None = next((p for p in providers if isinstance(p, Memory)), None)

        agent_cfg = config.get("agent", {})
        # 传入 pet=self，让 look 等需要访问摄像头/检测器的工具能拿到 Pet 实例
        agent_tools = [create("tool", c, pet=self) for c in agent_cfg.get("tools", [])]
        self.agent = Agent(
            self.llm,
            config["persona"]["system_prompt"],
            providers,
            agent_tools,
            max_tool_rounds=agent_cfg.get("max_tool_rounds", 3),
            short_term_turns=agent_cfg.get("short_term_turns", 6),
            persona_cfg=config.get("persona", {}),
            memory=self.memory,
            summarize_every=agent_cfg.get("summarize_every", 10),
            max_reactor_rounds=agent_cfg.get("max_reactor_rounds", 8),
            on_speak=self._on_speak_cb,
        )
        self._speak_callbacks: list = []
        self._camera: Camera | None = None
        self._camera_lock = threading.Lock()

        voice_cfg = config.get("voice", {})
        self.conversation_active = threading.Event()
        self.wake_requested = threading.Event()
        self.speaker: Speaker | None = None
        if voice_cfg.get("tts"):
            self.speaker = Speaker(
                create("tts", voice_cfg["tts"]),
                voice_cfg.get("quiet_hours"),
                self.conversation_active,
            )

    def register_speak_callback(self, cb) -> None:
        """注册 Agent 说话时的回调，cb(text: str, mood: str)。"""
        self._speak_callbacks.append(cb)

    def _on_speak_cb(self, text: str, mood: str) -> None:
        for cb in self._speak_callbacks:
            try:
                cb(text, mood)
            except Exception as e:
                print(f"[app] speak callback 出错: {e}", flush=True)

    def announce(self, text: str) -> None:
        if self.speaker:
            self.speaker.say(text)

    @property
    def camera(self) -> Camera:
        if self._camera is None:
            with self._camera_lock:
                if self._camera is None:
                    self._camera = Camera(self.config)
        return self._camera

    def save_snapshot(self, frame, tag: str) -> Path:
        directory = Path(self.config["log"].get("snapshot_dir", "data/snapshots"))
        directory.mkdir(parents=True, exist_ok=True)
        safe_tag = re.sub(r'[\\/:*?"<>|\s]+', "_", tag)
        path = directory / f"{datetime.now():%Y%m%d_%H%M%S}_{safe_tag}.jpg"
        path.write_bytes(encode_jpeg(frame, self.camera.quality))
        return path

    def write_log(self, frame, prompt: str | None = None, hint: str = "") -> str:
        prompt = prompt or self.config["persona"]["log_prompt"]
        text = self.agent.observe(encode_jpeg(frame, self.camera.quality), prompt, hint)
        self.logs.add(text)
        if self.memory:
            try:
                self.memory.add(text)
            except Exception as e:
                print(f"[memory] 写入长期记忆失败: {e}", flush=True)
        return text

    def close(self) -> None:
        if self._camera:
            self._camera.close()
        self.logs.close()
        for provider in self.agent.providers:
            store = getattr(provider, "store", None)
            if store:
                store.close()
