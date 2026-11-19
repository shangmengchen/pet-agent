import math
import queue
import random
import time
import tkinter as tk
from collections.abc import Callable
from tkinter import font as tkfont

from core.app import Pet

FONT_CANDIDATES = ["Microsoft YaHei UI", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "PingFang SC", "sans-serif"]
BASE_W, BASE_H = 360, 520
LINGER_SECONDS = 2.5
UNKNOWN_DURATION_PER_CHAR = 0.15

BODY_COLORS = {
    "开心": "#ffd27a", "兴奋": "#ffb347", "好奇": "#bde0a8", "平静": "#cfe3f5",
    "无聊": "#d6d6d6", "撒娇": "#ffc4d6", "困": "#c9c3e6",
}
HAPPY_EYES = {"开心", "兴奋"}


class PetWindow:
    """宠物窗口：画宠物，说话时气泡文字与音频同步。必须在主线程创建和运行。"""

    def __init__(self, pet: Pet, on_close: Callable[[], None], ui_cfg: dict | None = None):
        ui_cfg = ui_cfg or {}
        self.pet = pet
        self.on_close = on_close
        self.events: queue.Queue[tuple[str, str, float]] = queue.Queue()
        pet.speaker.listeners.append(lambda *args: self.events.put(args))

        self.root = tk.Tk()
        self.root.title(pet.config["persona"]["name"])
        self.root.geometry(f"{ui_cfg.get('width', BASE_W)}x{ui_cfg.get('height', BASE_H)}")
        self.root.minsize(240, 340)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        if ui_cfg.get("fullscreen"):
            self.root.attributes("-fullscreen", True)
            self.root.bind("<Escape>", lambda _e: self.close())
        self.canvas = tk.Canvas(self.root, bg="#fdf6ec", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        families = set(tkfont.families(self.root))
        self.font_family = next((f for f in FONT_CANDIDATES if f in families), "TkDefaultFont")

        self.start = time.monotonic()
        self.next_blink = self.start + random.uniform(2, 4)
        self.blink_until = 0.0
        self.mood = "平静"
        self.mood_checked = 0.0
        self.preparing = False
        self.text = ""
        self.text_shown_at = 0.0
        self.text_duration = 0.0
        self.got_audio = False
        self.speaking_until = 0.0
        self.hide_at = 0.0
        self.closed = False

    def run(self) -> None:
        self._tick()
        self.root.mainloop()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.on_close()
        self.root.destroy()

    def _handle(self, event: str, text: str, duration: float) -> None:
        now = time.monotonic()
        if event == "start":
            self.preparing, self.text, self.got_audio = True, "", False
            self.hide_at = 0.0
        elif event == "audio":
            self.preparing, self.got_audio = False, True
            self.text, self.text_shown_at, self.text_duration = text, now, max(duration, 0.1)
            self.speaking_until = now + duration
            self.hide_at = 0.0
        elif event == "end":
            self.preparing = False
            if not self.got_audio:
                self.text, self.text_shown_at = text, now
                self.text_duration = 0.0
                self.speaking_until = now + len(text) * UNKNOWN_DURATION_PER_CHAR
                self.hide_at = self.speaking_until + LINGER_SECONDS
            else:
                self.hide_at = max(now, self.speaking_until) + LINGER_SECONDS

    def _tick(self) -> None:
        if self.closed:
            return
        now = time.monotonic()
        try:
            while True:
                self._handle(*self.events.get_nowait())
        except queue.Empty:
            pass
        if self.hide_at and now > self.hide_at:
            self.text, self.hide_at = "", 0.0
        if now - self.mood_checked > 1:
            self.mood, self.mood_checked = self.pet.agent.mood.mood, now
        self._draw(now)
        self.root.after(33, self._tick)

    def _revealed(self, now: float) -> str:
        if not self.text or self.text_duration <= 0:
            return self.text
        ratio = min((now - self.text_shown_at) / self.text_duration, 1.0)
        return self.text[: math.ceil(len(self.text) * ratio)]

    def _draw(self, now: float) -> None:
        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        s = min(w / BASE_W, h / BASE_H)
        t = now - self.start
        speaking = now < self.speaking_until
        mood = self.mood

        cx = w / 2
        bob = math.sin(t * (3.0 if speaking else 1.5)) * 6 * s
        cy = h * 0.68 + bob
        rx, ry = 100 * s, 90 * s
        body = BODY_COLORS.get(mood, "#cfe3f5")
        line = "#5a4a42"

        c.create_oval(cx - rx * 0.8, h * 0.68 + ry + 6 * s, cx + rx * 0.8, h * 0.68 + ry + 22 * s, fill="#ecdfcf", outline="")
        for sign in (-1, 1):
            ex = cx + sign * rx * 0.62
            c.create_polygon(
                ex - 28 * s, cy - ry * 0.55, ex + 28 * s, cy - ry * 0.55, ex + sign * 8 * s, cy - ry * 1.3,
                fill=body, outline=line, width=max(1, 2 * s),
            )
        c.create_oval(cx - rx, cy - ry, cx + rx, cy + ry, fill=body, outline=line, width=max(1, 2 * s))

        if now >= self.next_blink:
            self.blink_until = now + 0.15
            self.next_blink = now + random.uniform(2, 5)
        blinking = now < self.blink_until
        for sign in (-1, 1):
            ex, ey, er = cx + sign * rx * 0.42, cy - ry * 0.1, 11 * s
            lw = max(2, 3 * s)
            if mood == "困":
                c.create_line(ex - er, ey, ex + er, ey, fill=line, width=lw, capstyle="round")
            elif blinking:
                c.create_line(ex - er, ey, ex + er, ey, fill=line, width=lw, capstyle="round")
            elif mood in HAPPY_EYES:
                c.create_arc(ex - er, ey - er, ex + er, ey + er, start=0, extent=180, style="arc", outline=line, width=lw)
            else:
                r = er * (1.25 if mood == "好奇" else 1.0)
                c.create_oval(ex - r, ey - r, ex + r, ey + r, fill=line, outline="")
                c.create_oval(ex - r * 0.4, ey - r * 0.6, ex + r * 0.1, ey - r * 0.1, fill="white", outline="")
            c.create_oval(ex - 18 * s, ey + 18 * s, ex + 18 * s, ey + 32 * s, fill="#ffb3b3", outline="", stipple="gray50")

        my = cy + ry * 0.35
        if speaking:
            open_h = (4 + 12 * abs(math.sin(t * 12))) * s
            c.create_oval(cx - 14 * s, my - open_h / 2, cx + 14 * s, my + open_h / 2, fill="#a8524a", outline=line, width=max(1, 2 * s))
        elif mood == "无聊":
            c.create_line(cx - 10 * s, my, cx + 10 * s, my, fill=line, width=max(2, 3 * s), capstyle="round")
        else:
            c.create_arc(cx - 14 * s, my - 10 * s, cx + 14 * s, my + 8 * s, start=200, extent=140, style="arc", outline=line, width=max(2, 3 * s))

        if mood == "困":
            for i in range(3):
                phase = (t * 0.6 + i / 3) % 1
                c.create_text(cx + rx * 0.9 + phase * 20 * s, cy - ry * 0.9 - phase * 60 * s, text="z",
                              fill="#8a80b8", font=(self.font_family, int((10 + 8 * phase) * s), "bold"))

        self._draw_bubble(now, w, h, s)

    def _draw_bubble(self, now: float, w: float, h: float, s: float) -> None:
        c = self.canvas
        shown = "…" if self.preparing else self._revealed(now)
        if not shown:
            return
        size = max(10, int(15 * s))
        pad = 14 * s
        text_id = c.create_text(
            w / 2, 24 * s + pad, text=shown, anchor="n", width=w - 2 * (30 * s + pad),
            font=(self.font_family, size), fill="#3b3330", justify="left",
        )
        x1, y1, x2, y2 = c.bbox(text_id)
        left, top, right, bottom = x1 - pad, y1 - pad, x2 + pad, y2 + pad
        r = 16 * s
        points = [
            left + r, top, right - r, top, right, top, right, top + r, right, bottom - r, right, bottom,
            right - r, bottom, w / 2 + 14 * s, bottom, w / 2, bottom + 16 * s, w / 2 - 6 * s, bottom,
            left + r, bottom, left, bottom, left, bottom - r, left, top + r, left, top,
        ]
        bubble = c.create_polygon(points, smooth=True, fill="white", outline="#d9c9b5", width=max(1, 2 * s))
        c.tag_lower(bubble, text_id)
