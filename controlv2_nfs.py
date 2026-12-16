"""
Control de Need for Speed por voz  -  v2

  Dirección (stick izquierdo X):  silbido GRAVE -> izquierda | silbido AGUDO -> derecha
  Botones (vocales: corta = pulsación, sostenida = mantener):
      aaa -> A        (Acelerar)
      eee -> Cuadrado (Freno)            [en Xbox: X]
      ooo -> Círculo  (Ralentizar tiempo)[en Xbox: B]
      iii -> Triángulo(Nitro)            [en Xbox: Y]
      uuu -> RB       (extra, cámbialo en VOWELS)

Primera vez: te pide una calibración corta (vocales + silbido grave/agudo)
y la guarda en perfil_voz.json. Las siguientes veces la reutiliza.
"""
import json
import os
import time

import numpy as np
import sounddevice as sd
import vgamepad as vg

# ==========================================================
DEVICE_ID = None        # None = micrófono predeterminado
HOP_SIZE = 512            # ~11.6 ms a 44.1 kHz (respuesta rápida)
WIN_SIZE = 2048           # ventana de análisis (~46 ms)
NFFT = 4096
PROFILE_FILE = "perfil_voz.json"
PROFILE_VERSION = 5
DEBUG = True              # muestra ratio de silbido y distancia a la vocal
# ==========================================================

# --- Niveles de volumen ---
SILENCE_RMS = 0.0006
VOWEL_MIN_RMS = 0.0007
WHISTLE_MIN_RMS = 0.0005

# --- Silbido (dirección) ---
WHISTLE_FMIN, WHISTLE_FMAX = 430.0, 3600.0
WHISTLE_MIN_RATIO = 0.35      # % de energía en la banda del silbido (baja si no detecta)
WHISTLE_LOW_DEFAULT = 800.0   # se sobreescribe con la calibración
WHISTLE_HIGH_DEFAULT = 2000.0
WHISTLE_ON_FRAMES = 2         # ~23 ms para activar
STEER_DEADZONE = 0.12
STEER_SMOOTH = 0.50           # 0..1, más alto = reacciona más rápido
STEER_HOLD_S = 0.08           # mantiene el giro un instante tras dejar de silbar

# --- Vocales ---
F0_MIN, F0_MAX = 70.0, 420.0  # rango de voz hablada/cantada
VOICED_MIN_CONF = 0.30
N_MEL, N_CEPS = 18, 7
MEL_FMIN, MEL_FMAX = 150.0, 3800.0
MAX_DIST = 0.22               # distancia coseno máxima (0..2, más bajo = más estricto)
MARGIN = 1.12                 # la 2ª mejor vocal debe estar >= 1.12x más lejos (o +0.012)
VOWEL_ON_FRAMES = 2           # ~23 ms para activar (permite pulsación rápida)
VOWEL_OFF_FRAMES = 3          # ~35 ms para soltar

# "hold": todas las vocales presionan su botón mientras suenan (corta = pulsación, sostenida = mantener)
# "latch": decir 'aaa' alterna acelerar ON/OFF (así puedes silbar y acelerar a la vez)
ACCEL_MODE = "hold"

VOWELS = {
    "a": (vg.XUSB_BUTTON.XUSB_GAMEPAD_A, "A/Acelerar"),
    "e": (vg.XUSB_BUTTON.XUSB_GAMEPAD_X, "Cuadrado/Freno"),
    "o": (vg.XUSB_BUTTON.XUSB_GAMEPAD_B, "Circulo/Ralentizar"),
    "i": (vg.XUSB_BUTTON.XUSB_GAMEPAD_Y, "Triangulo/Nitro"),
    "u": (vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER, "RB/Extra"),
}


# ==========================================================
# DSP
# ==========================================================
def _mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _imel(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


class Dsp:
    def __init__(self, sr: float):
        self.sr = sr
        self.window = np.hanning(WIN_SIZE)
        self.ring = np.zeros(WIN_SIZE, dtype=np.float64)
        self.w0 = int(WHISTLE_FMIN * NFFT / sr)
        self.w1 = int(WHISTLE_FMAX * NFFT / sr)
        self.t0 = int(80 * NFFT / sr)
        self.t1 = int(6000 * NFFT / sr)
        self.min_lag = max(1, int(sr / F0_MAX))
        self.max_lag = min(WIN_SIZE - 1, int(sr / F0_MIN))
        self.fb = self._filterbank()
        n = np.arange(N_MEL)
        self.dct = np.sqrt(2.0 / N_MEL) * np.array(
            [np.cos(np.pi * k * (n + 0.5) / N_MEL) for k in range(1, N_CEPS + 1)]
        )

    def reset_buffer(self):
        """Reinicia la ventana deslizante de audio."""
        self.ring.fill(0.0)

    def push_and_analyze(self, chunk: np.ndarray) -> dict:
        """Agrega un bloque nuevo al búfer deslizante y analiza la ventana completa."""
        c = chunk.astype(np.float64).flatten()
        m = len(c)
        if m >= WIN_SIZE:
            self.ring[:] = c[-WIN_SIZE:]
        elif m > 0:
            self.ring[:-m] = self.ring[m:]
            self.ring[-m:] = c
        return self.analyze(self.ring)

    def _filterbank(self):
        nbins = NFFT // 2 + 1
        hz = _imel(np.linspace(_mel(MEL_FMIN), _mel(MEL_FMAX), N_MEL + 2))
        bins = np.floor(hz * NFFT / self.sr).astype(int)
        fb = np.zeros((N_MEL, nbins))
        for i in range(N_MEL):
            l, c, r = bins[i], bins[i + 1], bins[i + 2]
            c = max(c, l + 1)
            r = max(r, c + 1)
            for k in range(l, c):
                fb[i, k] = (k - l) / (c - l)
            for k in range(c, r):
                fb[i, k] = (r - k) / (r - c)
        return fb

    def analyze(self, signal: np.ndarray) -> dict:
        res = {"rms": 0.0, "whistle": False, "wf": None, "wratio": 0.0, "peak_f": None,
               "voiced": False, "f0": None, "conf": 0.0, "feats": None}
        sig = signal.astype(np.float64).flatten()
        if len(sig) != WIN_SIZE:
            return res
        sig = sig - sig.mean()
        rms = float(np.sqrt(np.mean(sig * sig)))
        res["rms"] = rms
        if rms < SILENCE_RMS:
            return res

        spec = np.abs(np.fft.rfft(sig * self.window, NFFT)) ** 2
        n = len(sig)
        ac = np.fft.irfft(np.abs(np.fft.rfft(sig, 2 * n)) ** 2)[:n]
        if ac[0] <= 1e-12:
            return res

        # ---- ¿Silbido? pico dominante en 430-3600 Hz con periodicidad en su frecuencia ----
        k = self.w0 + int(np.argmax(spec[self.w0:self.w1]))
        peak_e = spec[max(1, k - 4):k + 5].sum()
        band_total = spec[self.w0:self.w1].sum() + 1e-20
        ratio = float(peak_e / band_total)
        res["wratio"] = ratio
        if 0 < k < len(spec) - 1:
            a, b, c = np.log(spec[k - 1:k + 2] + 1e-20)
            den = a - 2 * b + c
            d = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
            d = float(np.clip(d, -1.0, 1.0))
            wf = float((k + d) * self.sr / NFFT)
            res["peak_f"] = wf
            if (WHISTLE_FMIN * 0.8 <= wf <= WHISTLE_FMAX * 1.2
                    and ratio >= WHISTLE_MIN_RATIO and rms >= WHISTLE_MIN_RMS):
                lag_w = max(2, int(round(self.sr / wf)))
                lo_l, hi_l = max(1, lag_w - 2), min(n, lag_w + 3)
                if lo_l < hi_l:
                    ac_w = float(np.max(ac[lo_l:hi_l]) / ac[0])
                    sub_start = max(self.min_lag, int(round(1.4 * lag_w)))
                    ac_sub = float(np.max(ac[sub_start:self.max_lag + 1]) / ac[0]) if sub_start <= self.max_lag else 0.0
                    if ac_w >= 0.45 and ac_sub <= ac_w + 0.12:
                        res["whistle"] = True
                        res["wf"] = wf
                        return res

        # ---- ¿Voz con altura (vocal)? ----
        if self.min_lag >= self.max_lag:
            return res
        seg = ac[self.min_lag:self.max_lag + 1]
        peak = self.min_lag + int(np.argmax(seg))
        conf = float(ac[peak] / ac[0])
        res["conf"] = conf
        if conf < VOICED_MIN_CONF or rms < VOWEL_MIN_RMS:
            return res
        res["voiced"] = True
        res["f0"] = float(self.sr / peak)

        # ---- Timbre con pre-énfasis (+5 dB/oct), Mel normalizado y vector unitario ----
        pre = np.empty_like(sig)
        pre[0] = sig[0]
        pre[1:] = sig[1:] - 0.85 * sig[:-1]
        spec_v = np.abs(np.fft.rfft(pre * self.window, NFFT)) ** 2
        mel_e = self.fb @ spec_v
        mel_e = mel_e / (mel_e.sum() + 1e-20)
        logm = np.log(mel_e + 1e-4)
        feats = self.dct @ logm
        res["feats"] = feats / (np.linalg.norm(feats) + 1e-12)
        return res


def classify(feats, profile):
    mu = profile["mu"]
    dists = sorted(
        (1.0 - float(feats @ mu[v]), v) for v in mu
    )
    best_d, best_v = dists[0]
    second_d = dists[1][0] if len(dists) > 1 else 2.0
    if best_d <= MAX_DIST and (second_d >= best_d * MARGIN or (second_d - best_d) >= 0.012):
        return best_v, best_d
    return None, best_d


# ==========================================================
# Calibración
# ==========================================================
def _open_input(sr: float, callback=None):
    return sd.InputStream(
        device=DEVICE_ID, channels=1, samplerate=sr,
        blocksize=HOP_SIZE, latency="low", dtype="float32",
        callback=callback,
    )


def _capture(stream, dsp, seconds):
    for _ in range(12):               # descarta ~140 ms de audio viejo del buffer
        stream.read(HOP_SIZE)
    dsp.reset_buffer()
    warmup = max(1, WIN_SIZE // HOP_SIZE)
    for _ in range(warmup):
        dsp.push_and_analyze(stream.read(HOP_SIZE)[0])
    n = int(seconds * dsp.sr / HOP_SIZE)
    return [dsp.push_and_analyze(stream.read(HOP_SIZE)[0]) for _ in range(n)]


def _countdown(msg):
    print(f"\n>> {msg}")
    for s in (3, 2, 1):
        print(f"   {s}...", end="\r", flush=True)
        time.sleep(0.8)
    print("   ¡YA!      ")


def _trim_steady(good_feats):
    """Descarta transitorios de inicio/fin y los valores más atípicos."""
    arr = np.array(good_feats, dtype=np.float64)
    if len(arr) > 25:
        s = max(2, int(0.12 * len(arr)))
        e = max(2, int(0.08 * len(arr)))
        arr = arr[s:-e]
    med = np.median(arr, axis=0)
    d = np.linalg.norm(arr - med, axis=1)
    keep = max(12, int(len(arr) * 0.85))
    return arr[np.argsort(d)[:keep]]


def _record_vowel(stream, dsp, v, name):
    while True:
        _countdown(f"Di '{v * 3}' sostenida  ({name})")
        frames = _capture(stream, dsp, 2.5)
        good = [f["feats"] for f in frames if f["feats"] is not None]
        if len(good) >= 30:
            steady = _trim_steady(good)
            print(f"   OK ({len(steady)} bloques estables)")
            return steady
        print("   Muy pocas muestras válidas, repite (más fuerte / más sostenida).")


def _build_vowel_stats(feats_by_vowel):
    mu = {}
    for v, arr in feats_by_vowel.items():
        m = arr.mean(axis=0)
        mu[v] = m / (np.linalg.norm(m) + 1e-12)
    return mu


def _check_separation(feats_by_vowel, profile):
    print("\n--- Calidad de separación ---")
    weak = []
    for v, arr in feats_by_vowel.items():
        preds = [classify(f, profile)[0] for f in arr]
        ok = sum(p == v for p in preds)
        pct = 100.0 * ok / len(preds)
        extra = ""
        if pct < 85.0:
            weak.append(v)
            others = [p or "ninguna" for p in preds if p != v]
            top = max(set(others), key=others.count) if others else ""
            extra = f"  [confusión frecuente con '{top}']" if top else ""
        print(f"   '{v}': {pct:5.1f}% ({ok}/{len(preds)}){extra}")
    return weak


def _calibrate_whistles(stream, dsp):
    wh = {}
    for key, label in (("low", "silbido GRAVE (el más grave que puedas)"),
                       ("high", "silbido AGUDO (el más agudo cómodo)")):
        for _ in range(3):
            _countdown(f"Haz un {label}")
            frames = _capture(stream, dsp, 2.5)
            fs = [f["wf"] for f in frames if f["whistle"]]
            if len(fs) >= 16:
                wh[key] = float(np.median(fs))
                print(f"   OK -> {wh[key]:.0f} Hz ({len(fs)} bloques)")
                break
            max_rms = max((f["rms"] for f in frames), default=0.0)
            max_rat = max((f["wratio"] for f in frames), default=0.0)
            pfs = [f["peak_f"] for f in frames if f["peak_f"]]
            med_pf = f"{np.median(pfs):.0f} Hz" if pfs else "---"
            print(f"   No detecté silbido claro (rms max={max_rms:.4f}, ratio max={max_rat:.2f}, pico~{med_pf}), repite.")

    wlow = wh.get("low", WHISTLE_LOW_DEFAULT)
    whigh = wh.get("high", WHISTLE_HIGH_DEFAULT)
    if whigh < wlow * 1.3:           # rango demasiado estrecho -> valores por defecto
        wlow, whigh = WHISTLE_LOW_DEFAULT, WHISTLE_HIGH_DEFAULT
    return wlow, whigh


def calibrate(dsp, sr):
    print("\n=== CALIBRACIÓN ===")
    print("Mantén cada sonido ~2.5 s, a volumen cómodo y constante.")
    feats_by_vowel = {}
    with _open_input(sr) as stream:
        for v, (_, name) in VOWELS.items():
            feats_by_vowel[v] = _record_vowel(stream, dsp, v, name)

        while True:
            mu = _build_vowel_stats(feats_by_vowel)
            weak = _check_separation(feats_by_vowel, {"mu": mu})
            if not weak:
                break
            ans = input(f"Vocales bajas ({','.join(weak)}). ¿Repetir alguna? (ej. 'e' o Enter para seguir): ").strip().lower()
            chosen = [c for c in ans.replace(",", " ").split() if c in VOWELS]
            if not chosen:
                break
            for v in chosen:
                feats_by_vowel[v] = _record_vowel(stream, dsp, v, VOWELS[v][1])

        wlow, whigh = _calibrate_whistles(stream, dsp)

    mu = _build_vowel_stats(feats_by_vowel)
    data = {"version": PROFILE_VERSION, "sr": sr,
            "mu": {v: m.tolist() for v, m in mu.items()},
            "wlow": wlow, "whigh": whigh}
    with open(PROFILE_FILE, "w") as fh:
        json.dump(data, fh)
    print(f"\nPerfil guardado en {PROFILE_FILE}\n")
    return _load_profile_dict(data)


def _load_profile_dict(data):
    mu = {}
    for v, m in data["mu"].items():
        vec = np.array(m, dtype=np.float64)
        mu[v] = vec / (np.linalg.norm(vec) + 1e-12)
    return {"sr": data["sr"],
            "mu": mu,
            "wlow": data["wlow"], "whigh": data["whigh"]}


def load_or_calibrate(dsp, sr):
    if os.path.exists(PROFILE_FILE):
        with open(PROFILE_FILE) as fh:
            data = json.load(fh)
        valid_dim = all(len(m) == N_CEPS for m in data.get("mu", {}).values())
        if (data.get("version") == PROFILE_VERSION
                and abs(data.get("sr", 0) - sr) < 1
                and set(data.get("mu", {})) == set(VOWELS)
                and valid_dim):
            ans = input(f"Perfil encontrado ({PROFILE_FILE}). ¿Usarlo? [S=sí / c=solo silbido / n=todo]: ").strip().lower()
            if ans == "c":
                with _open_input(sr) as stream:
                    data["wlow"], data["whigh"] = _calibrate_whistles(stream, dsp)
                with open(PROFILE_FILE, "w") as fh:
                    json.dump(data, fh)
                print(f"\nSilbido guardado en {PROFILE_FILE} ({data['wlow']:.0f}-{data['whigh']:.0f} Hz)\n")
                return _load_profile_dict(data)
            if ans != "n":
                return _load_profile_dict(data)
        else:
            print("El perfil no coincide con la versión/micrófono actual: hay que recalibrar.")
    return calibrate(dsp, sr)


# ==========================================================
# Controlador
# ==========================================================
class VoiceController:
    def __init__(self, dsp, profile):
        self.dsp = dsp
        self.p = profile
        self.pad = vg.VX360Gamepad()
        self.log_c = np.log(np.sqrt(profile["wlow"] * profile["whigh"]))
        self.log_span = np.log(profile["whigh"]) - self.log_c

        self.active = None
        self.cand, self.cand_n, self.miss_n = None, 0, 0
        self.prev_active = None
        self.accel_on = False

        self.whistle_n = 0
        self.last_whistle_t = -10.0
        self.target_x = 0.0
        self.lx = 0.0
        self.status = {}

    # --- dirección ---
    def _whistle_to_x(self, f):
        pos = float(np.clip((np.log(f) - self.log_c) / self.log_span, -1.0, 1.0))
        if abs(pos) < STEER_DEADZONE:
            return 0.0
        return float(np.sign(pos) * (abs(pos) - STEER_DEADZONE) / (1.0 - STEER_DEADZONE))

    # --- vocal estable (anti-rebote) ---
    def _track_vowel(self, label):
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

    def callback(self, indata, frames, time_info, status):
        now = time.monotonic()
        r = self.dsp.push_and_analyze(indata)

        # Dirección
        if r["whistle"]:
            self.whistle_n += 1
        else:
            self.whistle_n = 0
        if self.whistle_n >= WHISTLE_ON_FRAMES:
            self.target_x = self._whistle_to_x(r["wf"])
            self.last_whistle_t = now
        elif now - self.last_whistle_t > STEER_HOLD_S:
            self.target_x = 0.0
        self.lx += (self.target_x - self.lx) * STEER_SMOOTH

        # Vocales
        label, dist = (None, 0.0)
        if not r["whistle"] and r["feats"] is not None:
            label, dist = classify(r["feats"], self.p)
        self._track_vowel(label)

        if self.active == "a" and self.prev_active != "a" and ACCEL_MODE == "latch":
            self.accel_on = not self.accel_on
        if self.active == "e":
            self.accel_on = False        # frenar cancela el acelerador latcheado
        self.prev_active = self.active

        # Salida al mando
        self.pad.left_joystick_float(x_value_float=float(self.lx), y_value_float=0.0)
        pressed = []
        for v, (btn, name) in VOWELS.items():
            if v == "a" and ACCEL_MODE == "latch":
                on = self.accel_on
            else:
                on = self.active == v
            if on:
                self.pad.press_button(button=btn)
                pressed.append(name)
            else:
                self.pad.release_button(button=btn)
        self.pad.update()

        self.status = {"rms": r["rms"], "wf": r["wf"], "wratio": r["wratio"],
                       "f0": r["f0"], "label": label, "dist": dist,
                       "lx": self.lx, "buttons": pressed}

    def reset(self):
        self.pad.reset()
        self.pad.update()


# ==========================================================
def main():
    try:
        info = (sd.query_devices(DEVICE_ID, "input") if DEVICE_ID is not None
                else sd.query_devices(kind="input"))
        sr = float(info["default_samplerate"]) or 44100.0
        print(f"Dispositivo: {info['name']}  |  {sr:.0f} Hz")
    except Exception as e:
        print(f"Aviso al consultar dispositivo: {e}")
        sr = 44100.0

    dsp = Dsp(sr)
    profile = load_or_calibrate(dsp, sr)
    ctrl = VoiceController(dsp, profile)

    print("--- MANDO POR VOZ v2 ---")
    print("• Silbido grave -> Izquierda | Silbido agudo -> Derecha")
    for v, (_, name) in VOWELS.items():
        print(f"• '{v * 3}' -> {name}")
    if ACCEL_MODE == "latch":
        print("• Acelerar es tipo interruptor: 'aaa' lo enciende/apaga; 'eee' (freno) lo apaga.")
    else:
        print("• Vocal corta -> pulsación | Vocal sostenida -> mantener botón.")
    print("Ctrl+C para salir.\n")

    try:
        with _open_input(sr, callback=ctrl.callback):
            while True:
                s = ctrl.status
                if s:
                    wf = f"{s['wf']:5.0f}Hz" if s["wf"] else "  ---  "
                    line = (f"\rRMS {s['rms']:.4f} | silbido {wf} | LX {s['lx']:+.2f} | "
                            f"vocal {s['label'] or '-'} | {s['buttons']}")
                    if DEBUG:
                        line += f" | pico {s['wratio']:.2f} dist {s['dist']:.2f}"
                    print(line + "        ", end="", flush=True)
                time.sleep(0.05)
    except KeyboardInterrupt:
        print("\nDeteniendo...")
    finally:
        ctrl.reset()
        print("Mando restablecido.")


if __name__ == "__main__":
    main()