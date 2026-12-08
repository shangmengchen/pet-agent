import argparse
import threading
import http.server
import functools
from pathlib import Path

from core.app import Pet
from core.config import load_config
from core.registry import create
from core.speaker import Speaker
from workflows import log_loop, motion_watcher, preview, voice_loop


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
            print(f"{pet.config['persona']['name']}> {pet.respond(text, source='console')}")


class UIHandler(http.server.SimpleHTTPRequestHandler):
    stream: preview.CameraStream | None = None

    def do_GET(self):
        if self.path.split("?")[0] == "/camera.mjpg":
            self._serve_camera()
        else:
            super().do_GET()

    def _serve_camera(self) -> None:
        if self.stream is None:
            self.send_error(404, "camera stream disabled")
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seq = -1
        try:
            while True:
                new_seq, jpeg = self.stream.wait_frame(seq)
                if jpeg is None or new_seq == seq:
                    if self.stream.stopped:
                        break
                    continue
                seq = new_seq
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode()
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def log_message(self, *args):
        pass


def start_ui_server(
    ui_dir: Path, port: int = 0, stream: "preview.CameraStream | None" = None
) -> int:
    """托管 ui/ 目录并提供 /camera.mjpg，port=0 让 OS 分配空闲端口，返回实际端口。"""
    handler_cls = type("BoundUIHandler", (UIHandler,), {"stream": stream})
    handler = functools.partial(handler_cls, directory=str(ui_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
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
        """前端发消息给宠物，返回回复文字并触发语音播报。"""
        return self._pet.respond(text, source="ui", speak=True)

    def recent_traces(self, limit: int = 50) -> list[dict]:
        return self._pet.tracing.recent(limit)

    def get_trace(self, trace_id: str) -> dict | None:
        return self._pet.tracing.get_trace(trace_id)

    def wake(self) -> None:
        """与语音唤醒词等效，让语音循环进入对话。"""
        self._pet.wake_requested.set()

    def speak(self, text: str) -> None:
        """在后台播报前端的交互文案，避免阻塞网页响应。"""
        if self._pet.speaker:
            threading.Thread(
                target=self._pet.speaker.say,
                args=(text,),
                kwargs={"urgent": True},
                daemon=True,
            ).start()


def launch_ui(pet: Pet) -> None:
    """在主线程启动 PyWebView 窗口（PyWebView 要求在主线程运行）。"""
    try:
        import webview
    except ImportError as e:
        raise RuntimeError(
            "猫咪网页 UI 需要 PyWebView，请先运行 .venv\\Scripts\\python.exe -m pip install -r requirements-ui.txt"
        ) from e

    ui_dir = Path(__file__).parent / "ui"
    stream = preview.CameraStream(pet, fps=pet.config.get("ui", {}).get("camera_fps", 5))
    stream.start()
    port = start_ui_server(ui_dir, stream=stream)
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
        height=940,
        resizable=True,
        frameless=False,
    )
    window_ref.append(win)
    try:
        webview.start()  # 阻塞直到窗口关闭
    finally:
        stream.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="边缘宠物 Agent")
    parser.add_argument("--config", default="config/dev.yaml")
    parser.add_argument("--once", action="store_true", help="只生成一条日志后退出")
    parser.add_argument("--chat", action="store_true", help="控制台文字对话（不开摄像头）")
    parser.add_argument("--say", metavar="文本", help="用 TTS 播报一句话后退出")
    parser.add_argument("--ui", action="store_true", help="打开宠物窗口，并启动常驻任务")
    parser.add_argument("--preview", action="store_true", help="实时显示摄像头画面和检测框，按 q 退出")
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

        if args.preview:
            preview.run(pet, stop)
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
