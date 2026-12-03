"""
Control de Need for Speed por voz  -  versión con interfaz gráfica

  Pestaña 1 · Calibración : graba tus vocales (aaa eee iii ooo uuu) y tus silbidos (grave / agudo).
  Pestaña 2 · Mando       : mando dibujado en vivo (como las webs que prueban mandos).
                            Se ilumina el botón al decir la vocal. Activa "Enviar al mando virtual"
                            cuando quieras jugar.

  Silbido grave -> izquierda | silbido agudo -> derecha  (stick izquierdo)
  aaa -> A (Acelerar) | eee -> X/Cuadrado (Freno) | ooo -> B/Círculo (Ralentizar)
  iii -> Y/Triángulo (Nitro) | uuu -> RB (extra)

Requisitos:  pip install numpy sounddevice vgamepad     (tkinter ya viene con Python)
"""
import json
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import sounddevice as sd

try:
    import vgamepad as vg
except Exception:  # solo hace falta para "Enviar al mando virtual"
    vg = None

# ==========================================================
DEVICE_ID = 33          # micrófono por defecto al abrir (puedes cambiarlo en la ventana)
BLOCK_SIZE = 2048
NFFT = 4096
PROFILE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "perfil_voz_gui.json")
CAL_SECONDS = 2.5
# ==========================================================

SILENCE_RMS = 0.0006
WHISTLE_MIN_RMS = 0.0008
WHISTLE_FMIN, WHISTLE_FMAX = 550.0, 3500.0
WHISTLE_LOW_DEFAULT, WHISTLE_HIGH_DEFAULT = 800.0, 2000.0
WHISTLE_ON_FRAMES = 2
STEER_DEADZONE = 0.12
STEER_SMOOTH = 0.6
STEER_HOLD_S = 0.30

F0_MIN, F0_MAX = 70.0, 420.0
VOICED_MIN_CONF = 0.35
N_MEL, N_CEPS = 26, 10
MEL_FMIN, MEL_FMAX = 150.0, 4000.0
MARGIN = 1.2
SIGMA_SCALE = 1.5
VOWEL_ON_FRAMES = 3
VOWEL_OFF_FRAMES = 3

# vocal -> (botón vgamepad, nombre Xbox, símbolo PlayStation, acción)
VOWELS = {
    "a": ("XUSB_GAMEPAD_A", "A", "✕", "Acelerar"),
    "e": ("XUSB_GAMEPAD_X", "X", "□", "Freno"),
    "i": ("XUSB_GAMEPAD_Y", "Y", "△", "Nitro"),
    "o": ("XUSB_GAMEPAD_B", "B", "○", "Ralentizar"),
    "u": ("XUSB_GAMEPAD_RIGHT_SHOULDER", "RB", "R1", "Extra"),
}
STEPS = [("a", "Vocal «aaa»"), ("e", "Vocal «eee»"), ("i", "Vocal «iii»"),
         ("o", "Vocal «ooo»"), ("u", "Vocal «uuu»"),
         ("low", "Silbido GRAVE"), ("high", "Silbido AGUDO")]
INSTR = {
    "a": "Di «aaaaa» sostenida", "e": "Di «eeeee» sostenida", "i": "Di «iiiii» sostenida",
    "o": "Di «ooooo» sostenida", "u": "Di «uuuuu» sostenida",
    "low": "Silba GRAVE\n(el más grave que puedas)", "high": "Silba AGUDO\n(el más agudo cómodo)",
}

# ---- Colores ----
BG, PANEL, PANEL2 = "#12141a", "#1b1e27", "#252936"
FG, DIM, ACCENT, GREEN, RED = "#e9ebf2", "#6b7285", "#4f8cff", "#3ddc84", "#ff5a5f"
BTN_COLORS = {"a": "#3ddc84", "e": "#4aa3ff", "o": "#ff5a5f", "i": "#ffd23f", "u": "#b388ff"}


def shade(hexcolor, f):
    """Mezcla un color con el fondo del panel (f=1 color puro, f=0 fondo)."""
    r, g, b = (int(hexcolor[i:i + 2], 16) for i in (1, 3, 5))
    br, bg_, bb = 0x1b, 0x1e, 0x27
    return "#%02x%02x%02x" % (int(r * f + br * (1 - f)), int(g * f + bg_ * (1 - f)),
                              int(b * f + bb * (1 - f)))


# ==========================================================
# DSP
# ==========================================================
def _mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _imel(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


class Dsp:
    def __init__(self, sr, cfg):
        self.sr, self.cfg = sr, cfg
        self.window = np.hanning(BLOCK_SIZE)
        self.w0 = int(WHISTLE_FMIN * NFFT / sr)
        self.w1 = int(WHISTLE_FMAX * NFFT / sr)
        self.t0 = int(80 * NFFT / sr)
        self.t1 = int(6000 * NFFT / sr)
        self.min_lag = max(1, int(sr / F0_MAX))
        self.max_lag = min(BLOCK_SIZE - 1, int(sr / F0_MIN))
        self.fb = self._filterbank()
        n = np.arange(N_MEL)
        self.dct = np.array([np.cos(np.pi * k * (n + 0.5) / N_MEL) for k in range(1, N_CEPS + 1)])

    def _filterbank(self):
        hz = _imel(np.linspace(_mel(MEL_FMIN), _mel(MEL_FMAX), N_MEL + 2))
        bins = np.floor(hz * NFFT / self.sr).astype(int)
        fb = np.zeros((N_MEL, NFFT // 2 + 1))
        for i in range(N_MEL):
            l, c, r = bins[i], bins[i + 1], bins[i + 2]
            c = max(c, l + 1)
            r = max(r, c + 1)
            for k in range(l, c):
                fb[i, k] = (k - l) / (c - l)
            for k in range(c, r):
                fb[i, k] = (r - k) / (r - c)
        return fb

    def analyze(self, signal):
        res = {"rms": 0.0, "whistle": False, "wf": None, "wratio": 0.0,
               "voiced": False, "f0": None, "conf": 0.0, "feats": None}
        sig = np.asarray(signal, dtype=np.float64).flatten()
        if len(sig) != BLOCK_SIZE:
            return res
        sig = sig - sig.mean()
        rms = float(np.sqrt(np.mean(sig * sig)))
        res["rms"] = rms
        if rms < SILENCE_RMS:
            return res

        spec = np.abs(np.fft.rfft(sig * self.window, NFFT)) ** 2

        # Silbido: un único pico muy dominante en 550-3500 Hz
        k = self.w0 + int(np.argmax(spec[self.w0:self.w1]))
        peak_e = spec[max(1, k - 3):k + 4].sum()
        total = spec[self.t0:self.t1].sum() + 1e-20
        ratio = float(peak_e / total)
        res["wratio"] = ratio
        if ratio >= self.cfg["whistle_ratio"] and rms >= WHISTLE_MIN_RMS and 0 < k < len(spec) - 1:
            a, b, c = np.log(spec[k - 1:k + 2] + 1e-20)
            den = a - 2 * b + c
            d = 0.5 * (a - c) / den if den != 0 else 0.0
            res["whistle"] = True
            res["wf"] = float((k + d) * self.sr / NFFT)
            return res

        # Voz con altura (vocal)
        n = len(sig)
        ac = np.fft.irfft(np.abs(np.fft.rfft(sig, 2 * n)) ** 2)[:n]
        if ac[0] <= 1e-12 or self.min_lag >= self.max_lag:
            return res
        seg = ac[self.min_lag:self.max_lag + 1]
        peak = self.min_lag + int(np.argmax(seg))
        conf = float(ac[peak] / ac[0])
        res["conf"] = conf
        if conf < VOICED_MIN_CONF or rms < self.cfg["vowel_rms"]:
            return res
        res["voiced"] = True
        res["f0"] = float(self.sr / peak)

        # Timbre (cepstrum mel): casi independiente del volumen y del tono
        res["feats"] = self.dct @ np.log(self.fb @ spec + 1e-10)
        return res


def classify(feats, profile, max_dist):
    mu, sigma = profile["mu"], profile["sigma"]
    dists = sorted((float(np.sqrt(np.mean(((feats - mu[v]) / sigma) ** 2))), v) for v in mu)
    best_d, best_v = dists[0]
    second_d = dists[1][0] if len(dists) > 1 else 1e9
    if best_d <= max_dist and second_d >= best_d * MARGIN:
        return best_v, best_d
    return None, best_d


def build_profile(cal):
    vs = cal.get("vowels", {})
    if set(vs) != set(VOWELS):
        return None
    mu = {v: np.array(d["mu"]) for v, d in vs.items()}
    var = np.mean([np.array(d["var"]) for d in vs.values()], axis=0)
    sigma = (np.sqrt(var) + 1e-6) * SIGMA_SCALE
    wl = cal.get("wlow", WHISTLE_LOW_DEFAULT)
    wh = cal.get("whigh", WHISTLE_HIGH_DEFAULT)
    if wh < wl * 1.3:
        wl, wh = WHISTLE_LOW_DEFAULT, WHISTLE_HIGH_DEFAULT
    return {"mu": mu, "sigma": sigma, "wlow": wl, "whigh": wh}


def load_cal():
    try:
        with open(PROFILE_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data.get("vowels"), dict):
            return data
    except Exception:
        pass
    return {"vowels": {}}


def save_cal(cal):
    try:
        with open(PROFILE_FILE, "w", encoding="utf-8") as fh:
            json.dump(cal, fh)
    except Exception as e:
        print("No se pudo guardar el perfil:", e)


# ==========================================================
# Motor de audio + lógica del mando
# ==========================================================
class Engine:
    def __init__(self):
        self.cfg = {"whistle_ratio": 0.50, "vowel_rms": 0.0010, "max_dist": 2.5,
                    "accel_latch": True}
        self.profile = None
        self.stream = None
        self.dsp = None
        self.sr = 0.0
        self.recorder = None
        self.pad = None
        self.error = None
        self.state = self._blank_state()
        self.reset_logic()

    @staticmethod
    def _blank_state():
        return {"rms": 0.0, "wf": None, "wratio": 0.0, "f0": None, "label": None, "dist": 0.0,
                "active": None, "lx": 0.0, "pressed": set()}

    def reset_logic(self):
        self.active, self.cand, self.cand_n, self.miss_n = None, None, 0, 0
        self.prev_active, self.accel_on = None, False
        self.whistle_n, self.last_whistle_t = 0, -10.0
        self.target_x, self.lx = 0.0, 0.0

    # --- audio ---
    def open(self, device_id):
        self.close()
        info = sd.query_devices(device_id, "input")
        self.sr = float(info["default_samplerate"]) or 44100.0
        self.dsp = Dsp(self.sr, self.cfg)
        self.reset_logic()
        self.error = None
        self.stream = sd.InputStream(device=device_id, channels=1, samplerate=self.sr,
                                     blocksize=BLOCK_SIZE, dtype="float32",
                                     callback=self._callback)
        self.stream.start()
        return info["name"]

    def close(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def set_profile(self, profile):
        self.profile = profile
        self.reset_logic()

    # --- mando virtual ---
    def set_output(self, enabled):
        if enabled:
            if vg is None:
                return False, "No está instalado vgamepad.\n\nEjecuta:  pip install vgamepad"
            try:
                self.pad = vg.VX360Gamepad()
            except Exception as e:
                return False, f"No se pudo crear el mando virtual:\n{e}\n\n¿Está instalado ViGEmBus?"
            return True, ""
        pad, self.pad = self.pad, None
        if pad is not None:
            try:
                pad.reset()
                pad.update()
            except Exception:
                pass
        return True, ""

    # --- procesamiento ---
    def _wh_to_x(self, f):
        wl = self.profile["wlow"] if self.profile else WHISTLE_LOW_DEFAULT
        wh = self.profile["whigh"] if self.profile else WHISTLE_HIGH_DEFAULT
        log_c = np.log(np.sqrt(wl * wh))
        span = np.log(wh) - log_c
        pos = float(np.clip((np.log(f) - log_c) / span, -1.0, 1.0))
        if abs(pos) < STEER_DEADZONE:
            return 0.0
        return float(np.sign(pos) * (abs(pos) - STEER_DEADZONE) / (1.0 - STEER_DEADZONE))

    def _track(self, label):
        if label is not None and label == self.cand:
            self.cand_n += 1
        else:
            self.cand, self.cand_n = label, (1 if label else 0)
        if self.active is None:
            if label and self.cand_n >= VOWEL_ON_FRAMES:
                self.active, self.miss_n = label, 0
        elif label == self.active:
            self.miss_n = 0
        else:
            self.miss_n += 1
            if self.miss_n >= VOWEL_OFF_FRAMES:
                self.active, self.miss_n = None, 0

    def _callback(self, indata, frames, time_info, status):
        try:
            self._process(indata)
        except Exception as e:  # nunca romper el stream de audio
            self.error = repr(e)

    def _process(self, indata):
        now = time.monotonic()
        r = self.dsp.analyze(indata)
        pad = self.pad

        # Durante la calibración solo se miden niveles; no se pulsa nada
        if self.recorder is not None:
            self.recorder.append(r)
            st = self._blank_state()
            st.update(rms=r["rms"], wf=r["wf"], wratio=r["wratio"], f0=r["f0"])
            self.state = st
            if pad is not None:
                pad.reset()
                pad.update()
            return

        # Dirección por silbido
        self.whistle_n = self.whistle_n + 1 if r["whistle"] else 0
        if self.whistle_n >= WHISTLE_ON_FRAMES:
            self.target_x = self._wh_to_x(r["wf"])
            self.last_whistle_t = now
        elif now - self.last_whistle_t > STEER_HOLD_S:
            self.target_x = 0.0
        self.lx += (self.target_x - self.lx) * STEER_SMOOTH

        # Vocales
        label, dist = None, 0.0
        if self.profile is not None and not r["whistle"] and r["feats"] is not None:
            label, dist = classify(r["feats"], self.profile, self.cfg["max_dist"])
        self._track(label)

        latch = self.cfg["accel_latch"]
        if latch and self.active == "a" and self.prev_active != "a":
            self.accel_on = not self.accel_on
        if self.active == "e":
            self.accel_on = False
        self.prev_active = self.active

        pressed = set()
        for v in VOWELS:
            on = self.accel_on if (v == "a" and latch) else (self.active == v)
            if on:
                pressed.add(v)

        if pad is not None:
            pad.left_joystick_float(x_value_float=float(self.lx), y_value_float=0.0)
            for v, spec in VOWELS.items():
                btn = getattr(vg.XUSB_BUTTON, spec[0])
                if v in pressed:
                    pad.press_button(button=btn)
                else:
                    pad.release_button(button=btn)
            pad.update()

        self.state = {"rms": r["rms"], "wf": r["wf"], "wratio": r["wratio"], "f0": r["f0"],
                      "label": label, "dist": dist, "active": self.active,
                      "lx": self.lx, "pressed": pressed}


# ==========================================================
# Widgets simples
# ==========================================================
class Bar(tk.Canvas):
    def __init__(self, master, w=320, h=16, color=ACCENT):
        super().__init__(master, width=w, height=h, bg=PANEL2, highlightthickness=0)
        self.w, self.h = w, h
        self.rect = self.create_rectangle(0, 0, 0, h, fill=color, width=0)

    def set(self, v):
        v = min(1.0, max(0.0, v))
        self.coords(self.rect, 0, 0, self.w * v, self.h)


class WhistleBar(tk.Canvas):
    """Muestra dónde cae tu silbido entre el grave (izq) y el agudo (der)."""
    LO, HI = 500.0, 3500.0

    def __init__(self, master, w=320, h=38):
        super().__init__(master, width=w, height=h, bg=PANEL2, highlightthickness=0)
        self.w, self.h = w, h
        self.t_low = self.create_line(0, 0, 0, h, fill=DIM, width=2)
        self.t_high = self.create_line(0, 0, 0, h, fill=DIM, width=2)
        self.t_mid = self.create_line(w / 2, 6, w / 2, h - 6, fill="#3a3f4d")
        self.mark = self.create_rectangle(0, 4, 0, h - 4, fill=ACCENT, width=0, state="hidden")
        self.create_text(6, h - 2, text="grave", anchor="sw", fill=DIM, font=("Segoe UI", 7))
        self.create_text(w - 6, h - 2, text="agudo", anchor="se", fill=DIM, font=("Segoe UI", 7))

    def _x(self, f):
        p = (np.log(f) - np.log(self.LO)) / (np.log(self.HI) - np.log(self.LO))
        return float(min(1.0, max(0.0, p)) * self.w)

    def set(self, f, wlow, whigh):
        for item, val in ((self.t_low, wlow), (self.t_high, whigh)):
            x = self._x(val)
            self.coords(item, x, 0, x, self.h)
        if f:
            x = self._x(f)
            self.coords(self.mark, x - 4, 4, x + 4, self.h - 4)
            self.itemconfig(self.mark, state="normal")
        else:
            self.itemconfig(self.mark, state="hidden")


# ==========================================================
# Aplicación
# ==========================================================
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Control de NFS por voz")
        self.configure(bg=BG)
        self.geometry("1040x720")
        self.minsize(1000, 700)

        self.engine = Engine()
        self.ui_q = queue.Queue()
        self.cal = load_cal()
        self.cal_running = False
        self.cancel = False
        self.dev_map = {}

        prof = build_profile(self.cal)
        if prof:
            self.engine.set_profile(prof)

        self._style()
        self._build_top()
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=12, pady=(4, 0))
        self._build_cal_tab()
        self._build_pad_tab()
        self.status = tk.Label(self, text="", anchor="w", bg=BG, fg=DIM, font=("Segoe UI", 9))
        self.status.pack(fill="x", padx=14, pady=6)

        self.nb.select(self.pad_tab if prof else self.cal_tab)
        self.refresh_steps()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(100, self._init_audio)
        self.after(40, self._tick)

    # ---------- estilo ----------
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=PANEL, foreground=FG, fieldbackground=PANEL2,
                    font=("Segoe UI", 10))
        s.configure("TFrame", background=PANEL)
        s.configure("TLabel", background=PANEL, foreground=FG)
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", background=PANEL2, foreground=DIM, padding=(18, 8),
                    font=("Segoe UI", 10, "bold"))
        s.map("TNotebook.Tab", background=[("selected", PANEL)], foreground=[("selected", FG)])
        s.configure("TButton", background=PANEL2, foreground=FG, padding=(12, 6), borderwidth=0)
        s.map("TButton", background=[("active", "#323850"), ("disabled", PANEL)],
              foreground=[("disabled", DIM)])
        s.configure("Accent.TButton", background=ACCENT, foreground="#fff",
                    font=("Segoe UI", 10, "bold"))
        s.map("Accent.TButton", background=[("active", "#6aa0ff"), ("disabled", PANEL2)])
        s.configure("TCheckbutton", background=PANEL, foreground=FG)
        s.map("TCheckbutton", background=[("active", PANEL)])
        s.configure("TRadiobutton", background=PANEL, foreground=FG)
        s.map("TRadiobutton", background=[("active", PANEL)])
        s.configure("TLabelframe", background=PANEL, bordercolor=PANEL2)
        s.configure("TLabelframe.Label", background=PANEL, foreground=DIM)
        s.configure("Horizontal.TScale", background=PANEL)
        s.configure("TCombobox", arrowcolor=FG)

    # ---------- barra superior ----------
    def _build_top(self):
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", padx=14, pady=(12, 6))
        tk.Label(top, text="🎙  Micrófono:", bg=BG, fg=FG, font=("Segoe UI", 10, "bold")).pack(side="left")
        self.dev_var = tk.StringVar()
        self.dev_combo = ttk.Combobox(top, textvariable=self.dev_var, state="readonly", width=62)
        self.dev_combo.pack(side="left", padx=8)
        self.dev_combo.bind("<<ComboboxSelected>>", lambda e: self.open_device())
        ttk.Button(top, text="⟳ Actualizar", command=self.refresh_devices).pack(side="left")

    def refresh_devices(self):
        self.dev_map = {}
        labels = []
        try:
            apis = sd.query_hostapis()
            for idx, d in enumerate(sd.query_devices()):
                if d["max_input_channels"] > 0:
                    label = f"{idx}: {d['name']}  [{apis[d['hostapi']]['name']}]"
                    self.dev_map[label] = idx
                    labels.append(label)
        except Exception as e:
            self.set_status(f"No se pudieron listar los micrófonos: {e}", RED)
        self.dev_combo["values"] = labels
        current = None
        for label, idx in self.dev_map.items():
            if idx == DEVICE_ID:
                current = label
        if current is None and labels:
            try:
                default_idx = sd.default.device[0]
                current = next((l for l, i in self.dev_map.items() if i == default_idx), labels[0])
            except Exception:
                current = labels[0]
        if not self.dev_var.get() and current:
            self.dev_var.set(current)

    def _init_audio(self):
        self.refresh_devices()
        self.open_device()

    def open_device(self):
        if self.cal_running:
            return
        idx = self.dev_map.get(self.dev_var.get())
        if idx is None:
            return
        try:
            name = self.engine.open(idx)
            msg, color = f"Escuchando: {name}  ({self.engine.sr:.0f} Hz)", DIM
            sr_saved = self.cal.get("sr")
            if self.engine.profile and sr_saved and abs(sr_saved - self.engine.sr) > 1:
                msg += "  ⚠ el perfil se calibró con otra frecuencia/micrófono: conviene recalibrar"
                color = "#ffb020"
            self.set_status(msg, color)
        except Exception as e:
            self.set_status(f"No se pudo abrir ese micrófono: {e}   → prueba otro de la lista "
                            f"(por ejemplo uno [MME] o [Windows WASAPI])", RED)

    def set_status(self, text, color=DIM):
        self.status.config(text=text, fg=color)

    # ---------- pestaña calibración ----------
    def _build_cal_tab(self):
        f = self.cal_tab = ttk.Frame(self.nb, padding=18)
        self.nb.add(f, text="  1 · Calibración  ")

        self.inst = tk.Label(f, text="Pulsa «Calibrar todo» y sigue las instrucciones.\n"
                                     "Mantén cada sonido ~2.5 s a volumen cómodo y constante.",
                             font=("Segoe UI", 17, "bold"), bg=PANEL2, fg=FG, height=4,
                             wraplength=900, justify="center")
        self.inst.pack(fill="x")

        row = ttk.Frame(f)
        row.pack(fill="x", pady=(12, 2))
        ttk.Label(row, text="Grabando", width=10).pack(side="left")
        self.prog = Bar(row, w=420, h=14, color=GREEN)
        self.prog.pack(side="left")
        ttk.Label(row, text="   Nivel de micrófono", width=20).pack(side="left")
        self.cal_level = Bar(row, w=240, h=14, color=ACCENT)
        self.cal_level.pack(side="left")

        steps = ttk.Frame(f)
        steps.pack(fill="x", pady=14)
        self.step_lbl, self.step_btn = {}, {}
        for i, (key, name) in enumerate(STEPS):
            ttk.Label(steps, text=name, font=("Segoe UI", 11)).grid(row=i, column=0, sticky="w", pady=3)
            lbl = ttk.Label(steps, text="", width=22)
            lbl.grid(row=i, column=1, padx=14, sticky="w")
            btn = ttk.Button(steps, text="Grabar de nuevo", command=lambda k=key: self.start_cal([k]))
            btn.grid(row=i, column=2, sticky="w")
            self.step_lbl[key], self.step_btn[key] = lbl, btn

        bar = ttk.Frame(f)
        bar.pack(fill="x", pady=(6, 0))
        self.btn_all = ttk.Button(bar, text="▶  Calibrar todo", style="Accent.TButton",
                                  command=lambda: self.start_cal([k for k, _ in STEPS]))
        self.btn_all.pack(side="left")
        self.btn_cancel = ttk.Button(bar, text="Cancelar", command=self.cancel_cal, state="disabled")
        self.btn_cancel.pack(side="left", padx=8)
        ttk.Button(bar, text="Ir al mando  →", command=lambda: self.nb.select(self.pad_tab)).pack(side="right")

    def refresh_steps(self):
        for key, _ in STEPS:
            if key in VOWELS:
                done = key in self.cal.get("vowels", {})
            else:
                done = ("wlow" if key == "low" else "whigh") in self.cal
            txt = "✔ listo" if done else "pendiente"
            if done and key == "low":
                txt += f"  ({self.cal['wlow']:.0f} Hz)"
            if done and key == "high":
                txt += f"  ({self.cal['whigh']:.0f} Hz)"
            self.step_lbl[key].config(text=txt, foreground=GREEN if done else DIM)

    def set_cal_buttons(self, running):
        st = "disabled" if running else "normal"
        for b in self.step_btn.values():
            b.config(state=st)
        self.btn_all.config(state=st)
        self.btn_cancel.config(state="normal" if running else "disabled")

    def start_cal(self, keys):
        if self.cal_running:
            return
        if self.engine.stream is None:
            messagebox.showwarning("Micrófono", "Primero elige un micrófono que se abra correctamente.")
            return
        self.cal_running, self.cancel = True, False
        self.set_cal_buttons(True)
        threading.Thread(target=self._cal_worker, args=(keys,), daemon=True).start()

    def cancel_cal(self):
        self.cancel = True

    def _cal_worker(self, keys):
        try:
            for key in keys:
                ok = False
                for attempt in range(3):
                    if self.cancel:
                        break
                    ok = self._record_one(key)
                    if ok or self.cancel:
                        break
                    self.ui_q.put(("inst", "No se detectó bien ese sonido.\nVamos de nuevo…"))
                    time.sleep(1.4)
                if self.cancel:
                    break
                self.ui_q.put(("step", key, ok))
                time.sleep(0.6)
        finally:
            self.engine.recorder = None
            self.ui_q.put(("done", len(keys) > 1))

    def _record_one(self, key):
        name = dict(STEPS)[key]
        for s in (3, 2, 1):
            if self.cancel:
                return False
            self.ui_q.put(("inst", f"{name}\nPrepárate…  {s}"))
            self.ui_q.put(("prog", 0.0))
            time.sleep(0.8)
        self.ui_q.put(("inst", f"¡AHORA!\n{INSTR[key]}"))
        rec = []
        self.engine.recorder = rec
        t0 = time.time()
        while True:
            el = time.time() - t0
            if el >= CAL_SECONDS or self.cancel:
                break
            self.ui_q.put(("prog", el / CAL_SECONDS))
            time.sleep(0.05)
        self.engine.recorder = None
        self.ui_q.put(("prog", 0.0))
        if self.cancel:
            return False

        frames = rec[4:]  # descarta el arranque
        if key in VOWELS:
            feats = [f["feats"] for f in frames if f["feats"] is not None]
            if len(feats) < 12:
                return False
            arr = np.array(feats)
            self.cal["vowels"][key] = {"mu": arr.mean(axis=0).tolist(), "var": arr.var(axis=0).tolist()}
        else:
            fs = [f["wf"] for f in frames if f["whistle"]]
            if len(fs) < 8:
                return False
            self.cal["wlow" if key == "low" else "whigh"] = float(np.median(fs))
        self.cal["sr"] = self.engine.sr
        save_cal(self.cal)
        prof = build_profile(self.cal)
        if prof:
            self.engine.set_profile(prof)
        return True

    # ---------- pestaña mando ----------
    def _build_pad_tab(self):
        f = self.pad_tab = ttk.Frame(self.nb, padding=14)
        self.nb.add(f, text="  2 · Mando  ")
        left = ttk.Frame(f)
        left.pack(side="left", fill="both")
        right = ttk.Frame(f)
        right.pack(side="left", fill="both", expand=True, padx=(18, 0))

        # --- mando dibujado ---
        c = self.canvas = tk.Canvas(left, width=520, height=330, bg=PANEL, highlightthickness=0)
        c.pack()
        body, edge = "#2a2e3b", "#3a3f4d"
        c.create_polygon(90, 100, 430, 100, 500, 200, 480, 300, 410, 300, 350, 232, 170, 232,
                         110, 300, 40, 300, 20, 200, smooth=True, fill=body, outline=edge, width=2)
        c.create_rectangle(80, 72, 170, 92, fill=shade("#6b7285", .5), outline="")
        c.create_text(125, 82, text="LB", fill=DIM, font=("Segoe UI", 8, "bold"))
        self.rb_item = c.create_rectangle(350, 72, 440, 92, fill=shade(BTN_COLORS["u"], .25), outline=edge, width=2)
        self.rb_text = c.create_text(395, 82, text="RB", fill=DIM, font=("Segoe UI", 8, "bold"))
        c.create_oval(250, 122, 270, 142, fill=edge, outline="")           # botón guía
        c.create_oval(222, 150, 234, 162, fill=edge, outline="")           # back
        c.create_oval(286, 150, 298, 162, fill=edge, outline="")           # start
        c.create_rectangle(178, 199, 202, 211, fill=edge, outline="")      # d-pad
        c.create_rectangle(184, 193, 196, 217, fill=edge, outline="")
        c.create_oval(308, 183, 352, 227, outline=edge, width=2)           # stick derecho (decor)
        # stick izquierdo
        self.sc = (140, 160)
        c.create_oval(self.sc[0] - 40, self.sc[1] - 40, self.sc[0] + 40, self.sc[1] + 40,
                      fill="#20232d", outline=edge, width=2)
        self.stick = c.create_oval(0, 0, 0, 0, fill=ACCENT, outline="#fff", width=2)
        # botones de cara
        self.face = {}
        for v, (cx, cy) in (("i", (390, 116)), ("a", (390, 184)), ("e", (356, 150)), ("o", (424, 150))):
            item = c.create_oval(cx - 17, cy - 17, cx + 17, cy + 17, fill=shade(BTN_COLORS[v], .25),
                                 outline=edge, width=2)
            txt = c.create_text(cx, cy, text=VOWELS[v][1], fill=DIM, font=("Segoe UI", 12, "bold"))
            self.face[v] = (item, txt)
        self._move_stick(0.0)

        # --- leyenda ---
        legend = ttk.Frame(left)
        legend.pack(fill="x", pady=(10, 0))
        self.chips = {}
        for i, (v, (_, xb, ps, action)) in enumerate(VOWELS.items()):
            chip = tk.Label(legend, text=f"  {v * 3}  →  {xb} {ps}   {action}", anchor="w",
                            bg=PANEL2, fg=FG, font=("Segoe UI", 11), padx=8, pady=6)
            chip.grid(row=i // 2, column=i % 2, sticky="ew", padx=3, pady=3)
            self.chips[v] = chip
        legend.columnconfigure(0, weight=1)
        legend.columnconfigure(1, weight=1)

        # --- panel derecho ---
        lf = ttk.LabelFrame(right, text=" Lo que escucho ", padding=10)
        lf.pack(fill="x")
        self.big = tk.Label(lf, text="–", font=("Segoe UI", 56, "bold"), bg=PANEL, fg=DIM, width=3)
        self.big.pack()
        self.detail = tk.Label(lf, text="", bg=PANEL, fg=DIM, font=("Segoe UI", 9))
        self.detail.pack()
        ttk.Label(lf, text="Volumen").pack(anchor="w", pady=(8, 2))
        self.level = Bar(lf, w=340, h=14)
        self.level.pack(anchor="w")
        ttk.Label(lf, text="Silbido (dirección)").pack(anchor="w", pady=(8, 2))
        self.wbar = WhistleBar(lf, w=340, h=38)
        self.wbar.pack(anchor="w")
        self.steer_lbl = tk.Label(lf, text="", bg=PANEL, fg=DIM, font=("Segoe UI", 9))
        self.steer_lbl.pack(anchor="w")

        of = ttk.LabelFrame(right, text=" Salida al juego ", padding=10)
        of.pack(fill="x", pady=10)
        self.out_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(of, text="Enviar al mando virtual (para jugar)", variable=self.out_var,
                        command=self.toggle_output).pack(anchor="w")
        self.out_lbl = tk.Label(of, text="○ Solo prueba: no se envía nada al juego", bg=PANEL,
                                fg=DIM, font=("Segoe UI", 9))
        self.out_lbl.pack(anchor="w", pady=(4, 0))

        sf = ttk.LabelFrame(right, text=" Ajustes ", padding=10)
        sf.pack(fill="x")
        self._slider(sf, "Tolerancia de vocales (más alto = acepta más)", "max_dist", 1.5, 4.5, "{:.1f}")
        self._slider(sf, "Umbral de silbido (más bajo = más sensible)", "whistle_ratio", 0.25, 0.75, "{:.2f}")
        self._slider(sf, "Volumen mínimo de vocales", "vowel_rms", 0.0003, 0.006, "{:.4f}")
        self.latch_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(sf, text="Acelerar como interruptor ('aaa' enciende/apaga; 'eee' lo apaga)",
                        variable=self.latch_var,
                        command=lambda: self.engine.cfg.__setitem__("accel_latch", self.latch_var.get())
                        ).pack(anchor="w", pady=(8, 0))

    def _slider(self, parent, text, key, lo, hi, fmt):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=text).pack(anchor="w")
        line = ttk.Frame(row)
        line.pack(fill="x")
        val = tk.Label(line, text=fmt.format(self.engine.cfg[key]), width=7, bg=PANEL, fg=FG)

        def on_change(v, key=key):
            x = float(v)
            self.engine.cfg[key] = x
            val.config(text=fmt.format(x))

        sc = ttk.Scale(line, from_=lo, to=hi, orient="horizontal", command=on_change)
        sc.set(self.engine.cfg[key])
        sc.pack(side="left", fill="x", expand=True)
        val.pack(side="left", padx=6)

    def toggle_output(self):
        ok, msg = self.engine.set_output(self.out_var.get())
        if not ok:
            self.out_var.set(False)
            messagebox.showerror("Mando virtual", msg)
        if self.out_var.get():
            self.out_lbl.config(text="● ENVIANDO al mando virtual: haz clic en el juego", fg=GREEN)
        else:
            self.out_lbl.config(text="○ Solo prueba: no se envía nada al juego", fg=DIM)

    def _move_stick(self, lx):
        cx, cy = self.sc
        x = cx + lx * 20
        self.canvas.coords(self.stick, x - 20, cy - 20, x + 20, cy + 20)

    # ---------- bucle de interfaz ----------
    def _tick(self):
        try:
            while True:
                self._handle(self.ui_q.get_nowait())
        except queue.Empty:
            pass
        try:
            self._refresh_view()
        except Exception as e:
            self.set_status(f"Error de interfaz: {e}", RED)
        self.after(40, self._tick)

    def _handle(self, m):
        kind = m[0]
        if kind == "inst":
            self.inst.config(text=m[1])
        elif kind == "prog":
            self.prog.set(m[1])
        elif kind == "step":
            self.refresh_steps()
        elif kind == "done":
            self.cal_running = False
            self.set_cal_buttons(False)
            self.refresh_steps()
            ready = self.engine.profile is not None
            if self.cancel:
                self.inst.config(text="Calibración cancelada.")
            elif ready:
                self.inst.config(text="✔ Calibración lista.\nPásate a la pestaña «Mando» para probarla.")
                if m[1]:
                    self.after(1500, lambda: self.nb.select(self.pad_tab))
            else:
                self.inst.config(text="Faltan pasos por calibrar (alguno no se detectó).\n"
                                      "Repite los que digan «pendiente».")

    def _refresh_view(self):
        st = self.engine.state
        rms = st["rms"]
        lvl = float(np.clip((np.log10(max(rms, 1e-6)) + 4.0) / 3.0, 0.0, 1.0))
        self.cal_level.set(lvl)
        self.level.set(lvl)

        pressed = st["pressed"]
        for v, (item, txt) in self.face.items():
            lit = v in pressed
            self.canvas.itemconfig(item, fill=BTN_COLORS[v] if lit else shade(BTN_COLORS[v], .25),
                                   outline="#ffffff" if lit else "#3a3f4d", width=4 if lit else 2)
            self.canvas.itemconfig(txt, fill="#000000" if lit else DIM)
        lit = "u" in pressed
        self.canvas.itemconfig(self.rb_item, fill=BTN_COLORS["u"] if lit else shade(BTN_COLORS["u"], .25),
                               outline="#ffffff" if lit else "#3a3f4d", width=3 if lit else 2)
        self.canvas.itemconfig(self.rb_text, fill="#000000" if lit else DIM)
        self._move_stick(st["lx"])

        for v, chip in self.chips.items():
            on = v in pressed
            chip.config(bg=BTN_COLORS[v] if on else PANEL2, fg="#000000" if on else FG)

        active = st["active"]
        if active:
            self.big.config(text=active.upper(), fg=BTN_COLORS[active])
        else:
            self.big.config(text="–", fg=DIM)
        f0 = f"{st['f0']:.0f} Hz" if st["f0"] else "---"
        lab = st["label"] or "-"
        self.detail.config(text=f"vocal: {lab}   distancia: {st['dist']:.2f}   tono: {f0}"
                                f"   {'(calibra primero)' if self.engine.profile is None else ''}")
        prof = self.engine.profile
        wl = prof["wlow"] if prof else WHISTLE_LOW_DEFAULT
        wh = prof["whigh"] if prof else WHISTLE_HIGH_DEFAULT
        self.wbar.set(st["wf"], wl, wh)
        wtxt = f"silbido: {st['wf']:.0f} Hz" if st["wf"] else "silbido: ---"
        self.steer_lbl.config(text=f"{wtxt}    giro: {st['lx']:+.2f}    pico: {st['wratio']:.2f}")
        if self.engine.error:
            self.set_status(f"Error de audio: {self.engine.error}", RED)

    def on_close(self):
        self.cancel = True
        self.engine.recorder = None
        self.engine.set_output(False)
        self.engine.close()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
