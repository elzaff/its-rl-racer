"""Tk race display. All positions in the scan view are relative to the car."""
import math
import tkinter as tk
from tkinter import ttk

from its_racer.settings import FIELDS, PACE_OPTIONS, validate

BG, CARD, LINE = "#0c131c", "#15212f", "#293a4c"
INK, DIM, MINT, GOLD, RED = "#f0f6fb", "#a6b9cc", "#5ae6bd", "#ffbd61", "#ff857e"
SANS, MONO = "DejaVu Sans", "DejaVu Sans Mono"


def label(parent, text="", size=13, color=INK, bold=False, mono=False):
    return tk.Label(parent, text=text, bg=parent["bg"], fg=color, anchor="w",
                    font=(MONO if mono else SANS, -size, "bold" if bold else "normal"),
                    padx=0, pady=0)


def stamp(seconds):
    ticks = round(seconds * 100)
    return f"{ticks // 6000:02}:{ticks // 100 % 60:02}.{ticks % 100:02}"


def direction(value, unit):
    if value is None:
        return "—"
    if abs(value) < 0.005:
        return "Straight" if unit == "°" else "Centered"
    return f"{'L' if value > 0 else 'R'}  {abs(value):.2f}{unit}"


class Dashboard:
    def __init__(self, root):
        self.root = root
        self.last_controls = None
        root.title("ITS Circuit  /  Race Control")
        root.configure(bg=BG, padx=16, pady=12)
        root.minsize(516, 660)
        top = tk.Frame(root, bg=BG)
        top.pack(fill="x")
        label(top, "ITS  /  RACE CONTROL", 18, INK, True).pack(side="left")
        label(top, "V1.5   •   RULE BASED", 12, MINT, True).pack(side="right")

        self.fields = {}
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TCombobox", padding=3, arrowsize=14, arrowcolor=INK,
                        bordercolor=LINE, lightcolor=LINE, darkcolor=LINE)
        style.map("TCombobox", fieldbackground=[("readonly", CARD), ("disabled", LINE)],
                  foreground=[("readonly", INK), ("disabled", DIM)], background=[("!active", LINE)])
        for keys in (("seed", "boxes", "pace"), ("max_speed", "corner_speed", "pass_speed", "detection")):
            row = tk.Frame(root, bg=BG)
            row.pack(fill="x", pady=(8, 0))
            for col, key in enumerate(keys):
                row.columnconfigure(col, weight=1, uniform="field")
                names = {"max_speed":"Max · m/s", "corner_speed":"Corner · m/s",
                         "pass_speed":"Pass · m/s", "detection":"Detect · m"}
                label(row, names.get(key, FIELDS[key][0]), 12, DIM).grid(row=0, column=col, sticky="w")
                if key == "pace":
                    field = ttk.Combobox(row, values=PACE_OPTIONS, width=5, state="readonly",
                                         font=(MONO, -14))
                else:
                    field = tk.Entry(row, width=5, font=(MONO, -14), relief="flat",
                                     fg=INK, bg=CARD, insertbackground=MINT, disabledforeground=DIM,
                                     disabledbackground=LINE, highlightthickness=1,
                                     highlightbackground=LINE, highlightcolor=MINT)
                field.grid(row=1, column=col, sticky="nsew", padx=(0, 5), pady=(3, 0))
                self.fields[key] = field
        self.defaults()

        buttons = tk.Frame(root, bg=BG)
        buttons.pack(fill="x", pady=(12, 8))
        self.buttons = {}
        for i, (key, caption) in enumerate([("start","Open Gazebo"),("play","Play"),
                                             ("stop","Stop"),("reset","Reset")]):
            buttons.columnconfigure(i, weight=1, uniform="button")
            btn = tk.Button(buttons, text=caption, font=(SANS, -13, "bold"), bd=0, width=8,
                            relief="flat", pady=7, cursor="hand2", disabledforeground="#708296",
                            activebackground=INK, activeforeground=BG, highlightthickness=0)
            btn.grid(row=0, column=i, sticky="ew", padx=(0, 5))
            self.buttons[key] = btn

        self.status = label(root, size=12, color=DIM, bold=True)
        self.status.pack(fill="x", pady=(0, 7))
        metrics = tk.Frame(root, bg=CARD, padx=12, pady=9)
        metrics.pack(fill="x")
        self.metrics = {}
        for i, (name, title) in enumerate([("speed","SPEED   m/s"),("target","TARGET   m/s"),
                                           ("time","LAP TIME"),("pace","ACTUAL PACE")]):
            metrics.columnconfigure(i, weight=1)
            label(metrics, title, 11, DIM, True).grid(row=0, column=i, sticky="w")
            number = label(metrics, size=22, color=MINT if not i else INK, bold=True, mono=True)
            number.grid(row=1, column=i, sticky="w", pady=(3,0))
            self.metrics[name] = number

        info = tk.Frame(root, bg=CARD, padx=12, pady=9)
        info.pack(fill="x", pady=(6,0))
        self.mode = label(info, size=19, color=MINT, bold=True)
        self.mode.pack(fill="x")
        self.reason = label(info, size=13, color=INK)
        self.reason.pack(fill="x", pady=(3,6))
        self.detail = label(info, size=12, color=DIM, mono=True)
        self.detail.pack(fill="x")

        lower = tk.Frame(root, bg=CARD, padx=10, pady=8)
        lower.pack(fill="x", pady=6)
        self.map = tk.Canvas(lower, width=195, height=164, bg=BG, highlightthickness=0)
        self.map.pack(side="left", padx=(0,14))
        stack = tk.Frame(lower, bg=CARD)
        stack.pack(side="left", fill="both", expand=True)
        label(stack, "LiDAR   /   360°", 12, MINT, True).pack(fill="x")
        self.readings = {}
        for name in ("Left", "Front", "Right", "Tracked box", "Scan age", "Checkpoints"):
            row = tk.Frame(stack, bg=CARD)
            row.pack(fill="both", expand=True)
            label(row, name, 13, DIM).pack(side="left")
            value = label(row, size=14, mono=True, bold=True)
            value.pack(side="right")
            self.readings[name] = value
        label(root, "RACE EVENTS", 11, DIM, True).pack(fill="x", pady=(2,4))
        self.events = tk.Listbox(root, height=4, font=(MONO,-12), fg=INK, bg=CARD,
                                 relief="flat", bd=5, highlightthickness=0, selectbackground=LINE)
        self.events.pack(fill="both", expand=True)
        self.reset_data()

    def defaults(self):
        for key, field in self.fields.items():
            value = str(FIELDS[key][1])
            if key == "pace":
                field.set(value)
            else:
                field.delete(0, "end")
                field.insert(0, value)

    def values(self):
        settings = {}
        for key, field in self.fields.items():
            name, default = FIELDS[key]
            try:
                settings[key] = type(default)(field.get())
            except ValueError:
                raise ValueError(f"Invalid value for {name}.") from None
        validate(settings)
        return settings

    def controls(self, active=False, playable=False, paused=True, stopping=False):
        state = (active, playable, paused, stopping)
        if state == self.last_controls:
            return
        self.last_controls = state
        for key, field in self.fields.items():
            field.configure(state="disabled" if active else "readonly" if key=="pace" else "normal")
        self.buttons["play"].configure(text="Play" if paused else "Pause")
        for key, enabled in dict(start=not active, play=playable, stop=active, reset=not active).items():
            bright = enabled and not stopping and key in ("start", "play")
            self.buttons[key].configure(state="normal" if enabled and not stopping else "disabled",
                                        bg=MINT if bright else LINE,
                                        fg=BG if bright else RED if key=="stop" else INK)

    def event(self, message):
        self.events.insert("end", message)
        self.events.see("end")

    def reset_data(self):
        self.status.config(text="READY    /    ITS Circuit    •    One timed lap", fg=DIM)
        self.mode.config(text="Awaiting start", fg=MINT)
        self.reason.config(text="Open Gazebo, then press Play when the scene is ready.")
        self.detail.config(text="Steering  —          Aim  —")
        for item in [*self.metrics.values(), *self.readings.values()]:
            item.config(text="—")
        self.metrics["time"].config(text=stamp(0))
        self.readings["Checkpoints"].config(text="0 / 3")
        self.readings["Scan age"].config(fg=INK)
        self.events.delete(0, "end")
        self.draw_scan(None, 0)

    def draw_scan(self, scan, angle):
        canvas = self.map
        canvas.delete("all")
        x, y, scale = 97, 85, 5
        for radius in (20,40,60,80):
            canvas.create_oval(x-radius,y-radius,x+radius,y+radius,outline=LINE)
        canvas.create_line(0,y,195,y,fill=LINE)
        canvas.create_line(x,0,x,164,fill=LINE)
        canvas.create_text(5,5,text="16 m",fill=DIM,font=(MONO,-10),anchor="nw")
        if scan is not None:
            sectors = {"Left": [], "Front": [], "Right": []}
            for i, r in enumerate(scan.ranges):
                if not math.isfinite(r) or not scan.range_min <= r <= scan.range_max:
                    continue
                a = scan.angle_min + i * scan.angle_increment
                degrees = math.degrees(a)
                if abs(degrees) <= 5:
                    sectors["Front"].append(r)
                elif abs(abs(degrees) - 90) <= 5:
                    sectors["Left" if degrees > 0 else "Right"].append(r)
                if i % 3 == 0:
                    u, v = x - scale*r*math.sin(a), y - scale*r*math.cos(a)
                    canvas.create_rectangle(u-1,v-1,u+1,v+1,outline="",fill=GOLD if r<2 else MINT)
            for name, rays in sectors.items():
                self.readings[name].config(text=f"{min(rays):.2f} m" if rays else "No return")
        canvas.create_line(x,y,x-32*math.sin(angle),y-32*math.cos(angle),fill=GOLD,width=2,arrow="last")
        canvas.create_polygon(x,y-7,x+5,y+6,x-5,y+6,fill=INK)

    def display(self, data):
        mode = data["mode"]
        for key in ("speed", "target"):
            self.metrics[key].config(text=f"{data[key]:.2f}")
        self.metrics["time"].config(text=stamp(data["elapsed"]))
        self.readings["Checkpoints"].config(text=f"{data['gate']} / 3")
        self.readings["Scan age"].config(text=f"{data['age']*1000:.0f} ms",
                                         fg=RED if data["age"] > 0.4 else INK)
        box = data["box"]
        self.readings["Tracked box"].config(fg=GOLD if box is not None else INK, text="—" if box is None else
            f"{box:.2f} m ahead" if box>0 else f"{-box:.2f} m behind")
        reasons = {"center":"Follow the midpoint between the walls.",
                   "corner":"Hold the corner speed cap until steering straightens.",
                   "recenter":"Box clear. Return to the middle of the track.",
                   "blocked":"No safe passage. Command a stop.",
                   "missing walls":"Cannot locate both walls. Command a stop.",
                   "missing passing wall":"Lost the passing wall. Command a stop.",
                   "stale sensor data":"Sensor data too old. Command a stop."}
        reason = reasons.get(mode, "Hold the chosen side until the rear clears.")
        if data["gaps"]:
            left, right = data["gaps"]
            reason = f"Initial gaps    L {left:.2f} m    R {right:.2f} m    •    Hold the wider side."
        color = RED if not data["target"] else MINT if mode=="center" else GOLD
        self.mode.config(text=mode.upper(), fg=color)
        self.reason.config(text=reason)
        steering = direction(data["steering"], "°")
        aim = direction(data["aim"], " m")
        self.detail.config(text=f"Steering  {steering:<15}Aim  {aim}")
