import argparse
import threading
import http.server
import functools
from pathlib import Path

from core.app import Pet
from core.config import load_config
from core.registry import create
from core.speaker import Speaker
from workflows import log_loop, motion_watcher, voice_loop


def chat_console(pet: Pet) -> None:
    print("文字对话模式，Ctrl+C 或输入 exit 退出。")
    while True:
        try:
            text = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text in ("exit", "quit"):
            break
        if text:
            print(f"{pet.config['persona']['name']}> {pet.agent.chat(text)}")


def start_ui_server(ui_dir: Path, port: int = 0) -> int:
    """托管 ui/ 目录，port=0 让 OS 分配空闲端口，返回实际端口。"""
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler,
        directory=str(ui_dir),
    )
    server = http.server.HTTPServer(("127.0.0.1", port), handler)
    actual_port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return actual_port


class PetBridge:
    """暴露给 PyWebView JS 端调用的 Python API。"""

    def __init__(self, pet: Pet, window_ref: list):
        self._pet = pet
        self._window_ref = window_ref  # 用 list 包一层，让回调里可以拿到 window

    def chat(self, text: str) -> str:
        """前端发消息给宠物，返回回复文字（同时触发 on_speak 回调）。"""
        return self._pet.agent.chat(text)


def launch_ui(pet: Pet) -> None:
    """在主线程启动 PyWebView 窗口（PyWebView 要求在主线程运行）。"""
    try:
        import webview
    except ImportError:
        print("[ui] 需要安装 pywebview: pip install pywebview", flush=True)
        return

    ui_dir = Path(__file__).parent / "ui"
    port = start_ui_server(ui_dir)
    url = f"http://127.0.0.1:{port}/cat.html"
    print(f"[ui] 前端服务: {url}", flush=True)

    window_ref: list = []

    def on_speak(text: str, mood: str) -> None:
        """Agent 有输出时推送到前端。"""
        if window_ref:
            try:
                window_ref[0].evaluate_js(
                    f"window.agentSpeak({repr(text)}, {repr(mood)})"
                )
            except Exception as e:
                print(f"[ui] JS 推送失败: {e}", flush=True)

    pet.register_speak_callback(on_speak)
    bridge = PetBridge(pet, window_ref)

    win = webview.create_window(
        title=pet.config["persona"].get("name", "小团子"),
        url=url,
        js_api=bridge,
        width=460,
        height=700,
        resizable=True,
        frameless=False,
    )
    window_ref.append(win)
    webview.start()  # 阻塞直到窗口关闭


def main() -> None:
    parser = argparse.ArgumentParser(description="边缘宠物 Agent")
    parser.add_argument("--config", default="config/dev.yaml")
    parser.add_argument("--once", action="store_true", help="只生成一条日志后退出")
    parser.add_argument("--chat", action="store_true", help="控制台文字对话（不开摄像头）")
    parser.add_argument("--say", metavar="文本", help="用 TTS 播报一句话后退出")
    parser.add_argument("--ui", action="store_true", help="打开宠物窗口，并启动常驻任务")
    args = parser.parse_args()

    pet = Pet(load_config(args.config))
    if args.ui and not pet.speaker:
        pet.speaker = Speaker(create("tts", {"type": "print"}), None, pet.conversation_active)
    stop = threading.Event()
    threads: list[threading.Thread] = []

    try:
        # ── 单次/交互模式 ────────────────────────────────────────────────
        if args.say:
            if not pet.speaker:
                print("配置里没有 voice.tts，无法播报。")
                return
            pet.speaker.say(args.say, urgent=True)
            return

        if args.chat:
            chat_console(pet)
            return

        if args.once:
            log_loop.run(pet, stop, once=True)
            return

        # ── 常驻后台线程 ─────────────────────────────────────────────────
        threads = [threading.Thread(target=log_loop.run, args=(pet, stop), daemon=True)]
        if pet.config.get("watcher", {}).get("triggers"):
            threads.append(threading.Thread(target=motion_watcher.run, args=(pet, stop), daemon=True))
        if pet.config.get("voice", {}).get("enabled"):
            threads.append(threading.Thread(target=voice_loop.run, args=(pet, stop), daemon=True))
        for t in threads:
            t.start()
        # ── 前端窗口（阻塞主线程直到关窗） ───────────────────────────────
        if args.ui:
            launch_ui(pet)   # PyWebView 要求在主线程调用，关窗后返回
        else:
            while not stop.wait(1):
                pass
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for t in threads:
            t.join()
        pet.close()


if __name__ == "__main__":
    main()
