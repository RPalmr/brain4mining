#!/usr/bin/env python3
"""Wide live decoding overlay for simulated or recorded EEG Minecraft controls."""

import argparse
import ctypes
import ctypes.util
import json
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import redis

from common import ACTIONS, ACTION_STREAM, FEATURE_STREAM


DEBUG_STREAM = "minecraft_decode_debug"
EEG_CHANNELS = ("FC3", "FC4", "C3", "C4", "Cz", "CP3", "CP4")
STREAMS = (FEATURE_STREAM, DEBUG_STREAM, ACTION_STREAM, "minecraft_telemetry",
           "eeg_samples", "eeg_predictions")
COLORS = ("#6DE4C2", "#6DE4C2", "#78C9EA", "#78C9EA",
          "#D1A4FF", "#FFAD82", "#EED787")
BACKGROUND = "#151C24"
PANEL = "#202A34"
TEXT = "#EAF1F4"
MUTED = "#9BAAB5"
WIDTH = 850
HEIGHT = 182


def configure_tk_paths():
    """Point bundled uv Python at the Tcl/Tk scripts shipped with it."""
    library = Path(sys.base_prefix) / "lib"
    for key, dirname, marker in (("TCL_LIBRARY", "tcl9.0", "init.tcl"),
                                 ("TK_LIBRARY", "tk9.0", "tk.tcl")):
        candidate = library / dirname
        if key not in os.environ and (candidate / marker).is_file():
            os.environ[key] = str(candidate)


def show_on_all_spaces(root):
    """Keep the HUD over the game when the user switches macOS Spaces."""
    root.update()
    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
    send_object = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(address)
    send_count = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(address)
    send_index = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_void_p, ctypes.c_ulong)(address)
    send_flags = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(address)
    set_flags = ctypes.CFUNCTYPE(None, ctypes.c_void_p,
                                 ctypes.c_void_p, ctypes.c_ulong)(address)
    selector = lambda name: objc.sel_registerName(name.encode("ascii"))
    app = send_object(objc.objc_getClass(b"NSApplication"), selector("sharedApplication"))
    windows = send_object(app, selector("windows"))
    count = send_count(windows, selector("count"))
    for index in range(count):
        window = send_index(windows, selector("objectAtIndex:"), index)
        flags = send_flags(window, selector("collectionBehavior"))
        set_flags(window, selector("setCollectionBehavior:"), flags | (1 << 0) | (1 << 8))
    return count


def stream_reader(outbox, stopping, host, port):
    while not stopping.is_set():
        try:
            client = redis.Redis(host=host, port=port, decode_responses=True,
                                 socket_connect_timeout=1, socket_timeout=1)
            client.ping()
            cursors = {}
            for name in STREAMS:
                latest = client.xrevrange(name, count=1)
                cursors[name] = latest[0][0] if latest else "0-0"
                if latest:
                    outbox.put((name, latest[0][1]))
            outbox.put(("connection", True))
            while not stopping.is_set():
                for stream_name, messages in client.xread(cursors, count=100, block=200):
                    for stream_id, fields in messages:
                        cursors[stream_name] = stream_id
                        outbox.put((stream_name, fields))
        except redis.RedisError as exc:
            outbox.put(("connection", False))
            outbox.put(("error", str(exc)))
            stopping.wait(1)
        finally:
            try:
                client.close()
            except (NameError, redis.RedisError):
                pass


class DecodingOverlay:
    def __init__(self, root, inbox, stopping, canvas_type):
        self.root = root
        self.inbox = inbox
        self.stopping = stopping
        self.raw = [0.0] * len(ACTIONS)
        self.filtered = [0.0] * len(ACTIONS)
        self.model_values = [0.0] * len(ACTIONS)
        self.raw_traces = [deque([0.0] * 40, maxlen=40) for _ in ACTIONS]
        self.filtered_traces = [deque([0.0] * 40, maxlen=40) for _ in ACTIONS]
        self.model_traces = [deque([0.0] * 40, maxlen=40) for _ in ACTIONS]
        self.eeg_traces = [deque([0.0] * 40, maxlen=40) for _ in EEG_CHANNELS]
        self.source = "synthetic"
        self.eeg_context = ""
        self.actions = set()
        self.position = None
        self.yaw = None
        self.sample_times = deque(maxlen=40)
        self.last_feature = 0.0
        self.last_debug = 0.0
        self.last_action = 0.0
        self.last_eeg = 0.0
        self.last_prediction = 0.0
        self.connected = False
        self.drag_origin = None

        root.title("BRAND • Live neural decoding")
        root.configure(bg=BACKGROUND)
        root.overrideredirect(True)
        root.resizable(False, False)
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.90)
        x = max(10, (root.winfo_screenwidth() - WIDTH) // 2)
        root.geometry(f"{WIDTH}x{HEIGHT}+{x}+38")
        self.canvas = canvas_type(root, width=WIDTH, height=HEIGHT,
                                  bg=BACKGROUND, highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        root.bind("<Escape>", lambda _event: self.close())
        self.render()

    def close(self):
        self.stopping.set()
        self.root.destroy()

    def press(self, event):
        if event.x > WIDTH - 29 and event.y < 31:
            self.close()
            return
        if event.y < 34:
            self.drag_origin = (event.x_root - self.root.winfo_x(),
                                event.y_root - self.root.winfo_y())

    def drag(self, event):
        if self.drag_origin:
            self.root.geometry(f"+{event.x_root - self.drag_origin[0]}"
                               f"+{event.y_root - self.drag_origin[1]}")

    def consume(self):
        for _ in range(300):
            try:
                name, fields = self.inbox.get_nowait()
            except queue.Empty:
                break
            if name == "connection":
                self.connected = fields
            elif name == FEATURE_STREAM:
                self.source = fields.get("source", "synthetic")
                self.read_features(fields, "features", self.raw, self.raw_traces, "raw")
            elif name == DEBUG_STREAM:
                self.read_features(fields, "smoothed", self.filtered,
                                   self.filtered_traces, "debug")
            elif name == ACTION_STREAM:
                try:
                    actions = json.loads(fields["actions"])
                    if isinstance(actions, list):
                        self.actions = set(actions) & set(ACTIONS)
                        self.last_action = time.monotonic()
                except (KeyError, ValueError, TypeError):
                    pass
            elif name == "minecraft_telemetry" and fields.get("source") == "smooth":
                try:
                    self.position = json.loads(fields["position"])
                    self.yaw = json.loads(fields["rotation"])["yaw"]
                except (KeyError, ValueError, TypeError):
                    pass
            elif name == "eeg_samples":
                try:
                    samples = json.loads(fields["samples_uv"])
                    if len(samples) == len(EEG_CHANNELS):
                        for trace, channel in zip(self.eeg_traces, samples):
                            trace.extend(float(value) for value in channel)
                        self.eeg_context = "S{} R{}".format(
                            str(fields.get("subject", "?")).zfill(3),
                            str(fields.get("run", "?")).zfill(2))
                        self.last_eeg = time.monotonic()
                except (KeyError, ValueError, TypeError):
                    pass
            elif name == "eeg_predictions":
                try:
                    probabilities = json.loads(fields["probabilities"])
                    for index, action in enumerate(ACTIONS):
                        value = float(probabilities.get(action, 0.0))
                        self.model_values[index] = value
                        self.model_traces[index].append(value)
                    self.last_prediction = time.monotonic()
                except (KeyError, ValueError, TypeError):
                    pass

    def read_features(self, fields, key, values, traces, kind):
        try:
            incoming = json.loads(fields[key])
            if not isinstance(incoming, list) or len(incoming) != len(ACTIONS):
                return
            if any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) for value in incoming):
                return
            for index, value in enumerate(incoming):
                values[index] = max(0.0, min(1.0, value))
                traces[index].append(values[index])
            now = time.monotonic()
            if kind == "raw":
                self.last_feature = now
                self.sample_times.append(now)
            else:
                self.last_debug = now
        except (KeyError, ValueError, TypeError):
            pass

    def label(self, x, y, message, color=TEXT, size=9, weight="normal", anchor="w"):
        self.canvas.create_text(x, y, text=message, fill=color,
                                font=("Helvetica Neue", size, weight), anchor=anchor)

    def trace(self, history, x0, x1, y, color):
        points = []
        span = max(1, len(history) - 1)
        for index, value in enumerate(history):
            points.extend((x0 + (x1 - x0) * index / span, y + 4 - 9 * value))
        if len(points) >= 4:
            self.canvas.create_line(*points, fill=color, width=1.2)

    def eeg_trace(self, history, x0, x1, y, color):
        points = []
        span = max(1, len(history) - 1)
        scale = max(5.0, max(abs(value) for value in history))
        for index, value in enumerate(history):
            points.extend((x0 + (x1 - x0) * index / span,
                           y - 5.0 * value / scale))
        if len(points) >= 4:
            self.canvas.create_line(*points, fill=color, width=1.2)

    def control_button(self, x, y, label, action, active):
        color = COLORS[ACTIONS.index(action)] if action in active else "#3A4652"
        self.canvas.create_oval(x - 12, y - 12, x + 12, y + 12,
                                fill=color, outline="#77858F")
        self.label(x, y, label, BACKGROUND if action in active else MUTED,
                   size=7, weight="bold", anchor="center")

    def render(self):
        self.consume()
        now = time.monotonic()
        fresh = self.connected and now - self.last_feature < 1.2
        decoded = fresh and now - self.last_debug < 1.2
        recorded_eeg = self.source == "physionet_recorded_eeg"
        eeg_fresh = recorded_eeg and now - self.last_eeg < 1.2
        active = self.actions if decoded and now - self.last_action < 1.2 else set()
        canvas = self.canvas
        canvas.delete("all")
        canvas.create_rectangle(0, 0, WIDTH, HEIGHT, fill=BACKGROUND, outline="#75818A")
        canvas.create_rectangle(2, 2, WIDTH - 2, HEIGHT - 2, fill=PANEL, outline="#66747D")
        self.label(15, 17, "LIVE NEURAL DECODING", size=12, weight="bold")
        source_label = ("RECORDED EEG • PUBLIC DATA" if recorded_eeg
                        else "SIMULATED • NO IMPLANT")
        self.label(445, 17, source_label, "#F4C98D", size=8, weight="bold")
        if decoded:
            recent = [stamp for stamp in self.sample_times if now - stamp < 3]
            rate = ((len(recent) - 1) / (recent[-1] - recent[0])
                    if len(recent) > 1 else 0.0)
            status = f"DECODE {rate:.1f} Hz" if recorded_eeg else f"LIVE {rate:.1f} Hz"
            status_color = "#71E5AC"
        else:
            status = "WAITING FOR DECODER" if fresh else "WAITING FOR SIGNAL"
            status_color = "#F4C98D"
        canvas.create_oval(704, 12, 712, 20, fill=status_color, outline="")
        self.label(720, 17, status, status_color, size=8, weight="bold")
        self.label(835, 17, "×", MUTED, size=15, anchor="center")
        canvas.create_line(15, 32, 835, 32, fill="#66747D")

        headings = ((16, "EEG µV  /  7 CH" if recorded_eeg else "FEATURES  /  7 CH"),
                    (177, "CLASSIFIER" if recorded_eeg else "EMA FILTER"),
                    (313, "ACCUMULATED EVIDENCE"),
                    (559, "KEYS"),
                    (665, "MINECRAFT INPUT"))
        for x, heading in headings:
            self.label(x, 46, heading, MUTED, size=8, weight="bold")
        for x in (166, 303, 549, 655):
            canvas.create_line(x, 37, x, 161, fill="#53616D")
        canvas.create_line(14, 56, 835, 56, fill="#53616D")

        short = EEG_CHANNELS if recorded_eeg else ("F", "B", "L", "R", "J", "A", "U")
        keycaps = ("W", "S", "TURN L", "TURN R", "SPACE", "LMB", "RMB")
        names = ("FWD", "BACK", "LEFT", "RIGHT", "JUMP", "MINE", "USE")
        for index, action in enumerate(ACTIONS):
            y = 69 + index * 14
            color = COLORS[index] if action in active else "#A9B8C1"
            self.label(16, y, short[index], color, size=8, weight="bold")
            if recorded_eeg:
                self.eeg_trace(self.eeg_traces[index], 53, 155, y,
                               COLORS[index] if eeg_fresh else "#5D6B76")
                self.trace(self.model_traces[index], 179, 291, y,
                           COLORS[index] if now - self.last_prediction < 1.2 else "#5D6B76")
            else:
                self.trace(self.raw_traces[index], 36, 155, y,
                           COLORS[index] if fresh else "#5D6B76")
                self.trace(self.filtered_traces[index], 179, 291, y,
                           COLORS[index] if decoded else "#5D6B76")
            self.label(315, y, names[index], color, size=8)
            x0, bar_width = 367, 143
            canvas.create_rectangle(x0, y - 4, x0 + bar_width, y + 4,
                                    fill="#36434D", outline="")
            value = self.filtered[index] if decoded else 0
            if value:
                canvas.create_rectangle(x0, y - 4, x0 + bar_width * value, y + 4,
                                        fill=COLORS[index], outline="")
            for threshold in (0.45, 0.70):
                x = x0 + bar_width * threshold
                canvas.create_line(x, y - 5, x, y + 5, fill="#EAF1F4")
            self.label(520, y, f"{value:.1f}", color, size=7)
            canvas.create_rectangle(560, y - 6, 630, y + 6,
                                    fill=COLORS[index] if action in active else "#374550",
                                    outline="#72808A")
            self.label(595, y, keycaps[index],
                       BACKGROUND if action in active else TEXT,
                       size=7, weight="bold", anchor="center")

        canvas.create_rectangle(670, 63, 833, 157, fill="#2B3640", outline="#788692")
        canvas.create_oval(678, 67, 745, 152, fill="#202A34", outline="#65747F")
        self.control_button(711, 83, "W", "forward", active)
        self.control_button(711, 132, "S", "back", active)
        self.control_button(685, 108, "L", "left", active)
        self.control_button(737, 108, "R", "right", active)
        self.control_button(792, 82, "J", "jump", active)
        self.control_button(813, 108, "M", "attack", active)
        self.control_button(789, 134, "U", "use", active)
        canvas.create_line(15, 164, 835, 164, fill="#66747D")
        footer = (f"RECORDED EEG {self.eeg_context}  →  MODEL  →  BRAND  →  MINECRAFT"
                  if recorded_eeg else
                  "SIMULATED INPUT  →  BRAND FILTER  →  MINECRAFT")
        self.label(15, 174, footer, MUTED, size=8, weight="bold")
        if self.position is not None and self.yaw is not None:
            p = self.position
            location = (f"X {p['x']:.1f}  Y {p['y']:.1f}  Z {p['z']:.1f}"
                        f"  •  YAW {self.yaw % 360:.0f}°")
            self.label(835, 174, location, MUTED, size=8, anchor="e")
        self.root.after(100, self.render)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis-host", default="127.0.0.1")
    parser.add_argument("--redis-port", type=int, default=6379)
    args = parser.parse_args()
    configure_tk_paths()
    import tkinter as tk

    root = tk.Tk()
    inbox = queue.Queue()
    stopping = threading.Event()
    reader = threading.Thread(target=stream_reader,
                              args=(inbox, stopping, args.redis_host, args.redis_port),
                              daemon=True)
    reader.start()
    DecodingOverlay(root, inbox, stopping, tk.Canvas)
    native_windows = show_on_all_spaces(root)
    x = max(10, (root.winfo_screenwidth() - WIDTH) // 2)
    root.geometry(f"+{x}+38")
    root.update()
    print(f"Live decoding overlay opened ({native_windows} native windows); "
          f"screen={root.winfo_screenwidth()}x{root.winfo_screenheight()} "
          f"geometry={root.winfo_geometry()}", flush=True)
    root.mainloop()


if __name__ == "__main__":
    main()
