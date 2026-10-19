#!/usr/bin/env python3
"""
breath.py — Real-time breath detection tool

Reads from the default microphone and emits breath events (inhale, exhale,
cycle_end) as JSON lines to stdout, writes a rolling CSV log, and optionally
sends OSC messages.

Usage
-----
    python breath.py               # detect and print events
    python breath.py --osc         # also forward via OSC to 127.0.0.1:9000
    python breath.py --calibrate   # 10-s ambient recording → recommended threshold
"""

import argparse
import collections
import csv
import json
import os
import sys
import time
import threading

import numpy as np
import sounddevice as sd
from scipy.signal import butter, sosfilt, sosfilt_zi

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TUNING CONSTANTS — adjust these to suit your microphone / environment   ║
# ╚══════════════════════════════════════════════════════════════════════════╝
SAMPLE_RATE            = 16000   # Hz
CHUNK_SIZE             = 256     # samples per callback  (~16 ms)
BANDPASS_LOW           = 80      # Hz  — filter low  cut
BANDPASS_HIGH          = 800     # Hz  — filter high cut
ENVELOPE_WINDOW_MS     = 200     # ms  — rolling RMS window  (~3200 samples)
SMOOTH_WINDOW_MS       = 500     # ms  — Hann smoothing window over RMS chunks
SPEECH_GATE_THRESHOLD  = 0.02    # dRMS/dt; raise this if breath triggers the gate
SPEECH_GATE_HOLDOFF_MS = 800     # ms  — suppress events after a speech transient
MIN_BREATH_DURATION_S  = 1.5     # s   — discard slope reversals shorter than this
SWING_DB               = 6.0    # dB — envelope must move this far from its latest peak/trough before the phase flips
ACTIVITY_LEVEL         = 0.0008 # envelope level — if the envelope stays below this for IDLE_WINDOW_S, you are holding your breath
IDLE_WINDOW_S          = 3.0    # s   — how long the envelope must stay under ACTIVITY_LEVEL to count as a breath hold
MAX_PHASE_S           = 12.0   # s   — if stuck in same phase this long, allow reset
STARTUP_MUTE_S         = 2.5    # s   — ignore events during initial mic settling
CSV_PATH               = "breath_log.csv"
OSC_HOST               = "127.0.0.1"
OSC_PORT               = 9000
METER_SCALE            = 0.005   # envelope value that fills the ASCII bar (tune to mic)
WS_PORT                = 8765
LEVEL_SEND_EVERY       = 3       # chunks between envelope samples sent to subscribed WS clients (~48 ms)
# ╚══════════════════════════════════════════════════════════════════════════╝

# ── Derived constants (do not edit) ──────────────────────────────────────────
_CHUNK_MS  = CHUNK_SIZE / SAMPLE_RATE * 1000                   # ≈ 16.0 ms
_ENV_SAMPS = int(SAMPLE_RATE * ENVELOPE_WINDOW_MS / 1000)      # 3200 samples
_SMOOTH_N  = max(3, round(SMOOTH_WINDOW_MS / _CHUNK_MS))       # ≈ 31 chunks
_HOLDOFF_N = max(1, round(SPEECH_GATE_HOLDOFF_MS / _CHUNK_MS)) # ≈ 50 chunks
_IDLE_N    = max(1, round(IDLE_WINDOW_S * 1000 / _CHUNK_MS))   # ≈ 188 chunks

# Enable ANSI escape codes on Windows
if sys.platform == "win32":
    os.system("")  # noqa: S605

_ws_clients: set = set()
_level_clients: set = set()   # clients that opted in to the continuous envelope stream

def _ws_send(evt: dict):
    msg = json.dumps(evt)
    dead = set()
    for ws in list(_ws_clients):
        try:
            ws.send(msg)
        except Exception:
            dead.add(ws)
    _ws_clients.difference_update(dead)

def _ws_send_level(evt: dict):
    """Send an envelope sample to subscribed clients only (never to mandala.html)."""
    msg = json.dumps(evt)
    dead = set()
    for ws in list(_level_clients):
        try:
            ws.send(msg)
        except Exception:
            dead.add(ws)
    _level_clients.difference_update(dead)

def _start_ws_server():
    from websockets.sync.server import serve as ws_serve
    def _handler(websocket):
        _ws_clients.add(websocket)
        print(f"[ws] client connected  total={len(_ws_clients)}", file=sys.stderr)
        try:
            for msg in websocket:
                # Clients are silent by default (mandala.html never sends anything).
                # A client opts in to the envelope stream with {"subscribe": "level"}.
                try:
                    if json.loads(msg).get("subscribe") == "level":
                        _level_clients.add(websocket)
                except Exception:
                    pass
        finally:
            _ws_clients.discard(websocket)
            _level_clients.discard(websocket)
            print(f"[ws] client disconnected  total={len(_ws_clients)}", file=sys.stderr)
    def _thread():
        try:
            with ws_serve(_handler, "localhost", WS_PORT) as server:
                print(f"[ws] server listening on port {WS_PORT}", file=sys.stderr)
                server.serve_forever()
        except Exception as e:
            print(f"[ws] server error: {e}", file=sys.stderr)
    t = threading.Thread(target=_thread, daemon=True)
    t.start()


# ── Filter design ─────────────────────────────────────────────────────────────

def _design_filter():
    """4th-order Butterworth bandpass; returns (sos, zi)."""
    nyq = SAMPLE_RATE / 2.0
    sos = butter(4, [BANDPASS_LOW / nyq, BANDPASS_HIGH / nyq],
                 btype="band", output="sos")
    return sos, sosfilt_zi(sos)


class PhaseDetector:
    """Peak/trough detector with hysteresis, working in dB.

    A phase only flips once the envelope has moved SWING_DB away from its latest
    extreme, so small wobbles inside one exhale (or noise while holding your
    breath) never register. Working in dB means the quiet inhale needs the same
    *relative* change as the loud exhale, so it is not drowned out by it.

    update(level) returns None, ("trough", level) or ("peak", level), where level
    is the envelope value at the extreme that just ended.
    """

    def __init__(self, swing_db: float = SWING_DB):
        self.swing = swing_db
        self.reset()

    def reset(self) -> None:
        self.dir = 0        # +1 rising, -1 falling, 0 not yet known
        self.lo = self.hi = None
        self.lo_lvl = self.hi_lvl = 0.0

    def update(self, level: float):
        db = 20.0 * np.log10(max(level, 1e-7))
        if self.lo is None:
            self.lo = self.hi = db
            self.lo_lvl = self.hi_lvl = level
            return None
        if self.dir >= 0 and db > self.hi:
            self.hi, self.hi_lvl = db, level
        if self.dir <= 0 and db < self.lo:
            self.lo, self.lo_lvl = db, level

        if self.dir == 0:
            if db > self.lo + self.swing:
                self.dir, self.hi, self.hi_lvl = 1, db, level
                return ("trough", self.lo_lvl)
            if db < self.hi - self.swing:
                self.dir, self.lo, self.lo_lvl = -1, db, level
                return ("peak", self.hi_lvl)
        elif self.dir == 1 and db < self.hi - self.swing:
            self.dir, self.lo, self.lo_lvl = -1, db, level
            return ("peak", self.hi_lvl)
        elif self.dir == -1 and db > self.lo + self.swing:
            self.dir, self.hi, self.hi_lvl = 1, db, level
            return ("trough", self.lo_lvl)
        return None


def _hann_weights(n: int) -> np.ndarray:
    w = np.hanning(n).astype(np.float64)
    return w / w.sum()


# ── Calibration ───────────────────────────────────────────────────────────────

def calibrate() -> None:
    """Record 10 s of ambient noise and recommend SPEECH_GATE_THRESHOLD."""
    duration = 10
    print(
        f"[calibrate] Recording {duration}s of ambient noise — stay quiet …",
        file=sys.stderr,
    )
    audio = sd.rec(
        duration * SAMPLE_RATE, samplerate=SAMPLE_RATE, channels=1, dtype="float32"
    )
    sd.wait()
    samples = audio[:, 0]

    drms_vals: list = []
    prev_rms = 0.0
    for i in range(0, len(samples) - CHUNK_SIZE, CHUNK_SIZE):
        block    = samples[i : i + CHUNK_SIZE]
        rms      = float(np.sqrt(np.mean(block ** 2)))
        drms_vals.append(abs(rms - prev_rms))
        prev_rms = rms

    arr = np.array(drms_vals)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    rec = round(float(p95) * 3.0, 5)

    print(
        f"[calibrate] dRMS/dt  median={p50:.5f}  p95={p95:.5f}  p99={p99:.5f}",
        file=sys.stderr,
    )
    print(f"[calibrate] Recommended SPEECH_GATE_THRESHOLD = {rec}", file=sys.stderr)
    print(f"[calibrate] Set that value at the top of breath.py and re-run.", file=sys.stderr)
    sys.exit(0)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real-time breath detection tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--osc", action="store_true",
        help="Send events via OSC UDP to 127.0.0.1:9000",
    )
    parser.add_argument(
        "--calibrate", action="store_true",
        help="Record 10 s ambient noise and recommend SPEECH_GATE_THRESHOLD",
    )
    parser.add_argument("--ws", action="store_true",
        help=f"Broadcast events via WebSocket on ws://localhost:{WS_PORT}")
    args = parser.parse_args()

    if args.calibrate:
        calibrate()

    if args.ws:
        _start_ws_server()

    # ── OSC client (optional) ─────────────────────────────────────────────────
    osc_client = None
    if args.osc:
        from pythonosc.udp_client import SimpleUDPClient  # type: ignore
        osc_client = SimpleUDPClient(OSC_HOST, OSC_PORT)

    # ── Filter ────────────────────────────────────────────────────────────────
    sos, _zi0 = _design_filter()
    # Wrap zi in a list so the closure can reassign it without nonlocal
    zi_state = [_zi0.copy()]
    hann     = _hann_weights(_SMOOTH_N)

    # ── Audio chunk queue: sounddevice thread → main thread ───────────────────
    _queue = collections.deque()
    _qlock = threading.Lock()

    def _audio_callback(indata, frames, time_info, status):
        # Runs in sounddevice's internal thread — keep it minimal.
        raw               = indata[:, 0].copy()
        filt, zi_state[0] = sosfilt(sos, raw, zi=zi_state[0])
        with _qlock:
            _queue.append((raw, filt.astype(np.float32)))

    # ── CSV output ────────────────────────────────────────────────────────────
    _csv_file = open(CSV_PATH, "w", newline="", buffering=1)
    _csv      = csv.DictWriter(
        _csv_file,
        fieldnames=["timestamp", "event", "duration_s", "amplitude", "bpm_rolling"],
    )
    _csv.writeheader()

    # ── Event emission ────────────────────────────────────────────────────────
    def _emit(evt: dict) -> None:
        print(json.dumps(evt), flush=True)
        _csv.writerow(evt)
        if args.ws:
            _ws_send(evt)
        if osc_client:
            osc_client.send_message(
                "/breath/event",
                [evt["event"], evt["timestamp"],
                 evt["duration_s"], evt["amplitude"], evt["bpm_rolling"]],
            )

    # ── ASCII level meter (written to stderr, does not pollute JSON stdout) ───
    _MW = 40
    def _meter(level: float, speech: bool, label: str = "") -> None:
        filled = min(_MW, int(_MW * level / max(METER_SCALE, 1e-9)))
        bar    = "█" * filled + "░" * (_MW - filled)
        gate   = " \033[31m[SPEECH]\033[0m" if speech else "         "
        tag    = f"  \033[32m{label}\033[0m" if label else ""
        sys.stderr.write(f"\r[{bar}] {level:.5f}{gate}{tag}   ")
        sys.stderr.flush()

    # ── Processing state ──────────────────────────────────────────────────────
    # Rolling 200-ms sample window for RMS (filtered audio)
    _env_win     = collections.deque(maxlen=_ENV_SAMPS)
    # One RMS value per chunk, fed into Hann smoothing
    _rms_chunks  = collections.deque(maxlen=_SMOOTH_N * 4)
    # Smoothed envelope, one value per chunk
    _smooth_hist = collections.deque(maxlen=_SMOOTH_N * 4)
    # Recent inhale timestamps for rolling BPM
    _inhale_ts   = collections.deque(maxlen=10)

    _speech_hold = 0
    _level_n     = 0        # chunk counter for throttling the envelope stream
    _prev_rms    = 0.0
    _det         = PhaseDetector()
    _act_hist    = collections.deque(maxlen=_IDLE_N)   # recent envelope, for breath-hold detection
    _last_t      = None     # float | None — timestamp of last emitted event
    _last_type   = None     # "inhale" | "exhale" | "cycle_end"
    _stream_start = time.time()

    def _rolling_bpm() -> float:
        if len(_inhale_ts) < 2:
            return 0.0
        diffs = [_inhale_ts[i + 1] - _inhale_ts[i] for i in range(len(_inhale_ts) - 1)]
        return 60.0 / (sum(diffs) / len(diffs))

    def _process(raw: np.ndarray, filt: np.ndarray) -> None:
        nonlocal _speech_hold, _prev_rms, _last_t, _last_type, _level_n

        now = time.time()

        # ── Step 1 · Speech gate — raw RMS derivative ─────────────────────────
        raw_rms   = float(np.sqrt(np.mean(raw ** 2)))
        drms      = abs(raw_rms - _prev_rms)
        _prev_rms = raw_rms

        if drms > SPEECH_GATE_THRESHOLD:
            _speech_hold = _HOLDOFF_N
        elif _speech_hold > 0:
            _speech_hold -= 1
        speech = _speech_hold > 0

        # ── Step 2 · 200-ms rolling RMS on filtered audio ─────────────────────
        _env_win.extend(filt)  # deque clips to maxlen automatically
        env_arr  = np.array(_env_win, dtype=np.float32)
        filt_rms = float(np.sqrt(np.mean(env_arr ** 2)))
        _rms_chunks.append(filt_rms)

        # ── Step 3 · Hann-smoothed envelope ───────────────────────────────────
        if len(_rms_chunks) >= _SMOOTH_N:
            chunk_arr = np.array(list(_rms_chunks)[-_SMOOTH_N:], dtype=np.float64)
            smoothed  = float(np.dot(hann, chunk_arr))
        else:
            smoothed = filt_rms
        _smooth_hist.append(smoothed)

        # Breath hold: the envelope has stayed below ACTIVITY_LEVEL for IDLE_WINDOW_S.
        # (A real exhale is far louder than that, so any breathing keeps this False.)
        _act_hist.append(smoothed)
        idle = len(_act_hist) == _IDLE_N and max(_act_hist) < ACTIVITY_LEVEL

        # Continuous envelope for subscribed WebSocket clients (breathcurve.html).
        # Not written to stdout/CSV/OSC, and never sent to clients that didn't opt in.
        _level_n += 1
        if args.ws and _level_clients and _level_n % LEVEL_SEND_EVERY == 0:
            _ws_send_level({
                "event":     "level",
                "timestamp": round(now, 3),
                "amplitude": round(smoothed, 6),
                "speech":    speech,
                "hold":      idle,
            })

        # ── Step 4 · Peak / trough detector (hysteresis, in dB) ───────────────
        label = ""
        if idle:
            # Holding the breath: no events, and forget the old phase so the
            # next breath starts cleanly.
            _det.reset()
            _last_t = _last_type = None
            label = "HOLD"
        elif not speech:
            since = (now - _last_t) if _last_t is not None else 0.0

            # Phase timeout: if we've been stuck in one phase too long, unlock.
            if _last_t is not None and since > MAX_PHASE_S:
                _last_type = None

            turn = _det.update(smoothed)
            mute_ok = (now - _stream_start) >= STARTUP_MUTE_S
            dur_ok  = _last_t is None or since >= MIN_BREATH_DURATION_S

            if turn is not None and turn[0] == "trough":
                # Envelope turned upward after a trough → inhale starts.
                amp = turn[1]
                if dur_ok and _last_type != "inhale" and mute_ok:
                    if _last_type == "exhale" and _inhale_ts:
                        _emit({
                            "event":       "cycle_end",
                            "timestamp":   round(now, 3),
                            "duration_s":  round(now - _inhale_ts[-1], 3),
                            "amplitude":   round(amp, 6),
                            "bpm_rolling": round(_rolling_bpm(), 2),
                        })
                    _inhale_ts.append(now)
                    _emit({
                        "event":       "inhale",
                        "timestamp":   round(now, 3),
                        "duration_s":  round(since, 3),
                        "amplitude":   round(amp, 6),
                        "bpm_rolling": round(_rolling_bpm(), 2),
                    })
                    _last_t    = now
                    _last_type = "inhale"
                    label      = "INHALE"

            elif turn is not None and turn[0] == "peak":
                # Envelope turned downward after a peak → exhale starts.
                amp = turn[1]
                if dur_ok and _last_type != "exhale" and mute_ok:
                    _emit({
                        "event":       "exhale",
                        "timestamp":   round(now, 3),
                        "duration_s":  round(since, 3),
                        "amplitude":   round(amp, 6),
                        "bpm_rolling": round(_rolling_bpm(), 2),
                    })
                    _last_t    = now
                    _last_type = "exhale"
                    label      = "EXHALE"

        _meter(smoothed, speech, label)

    # ── Startup banner ────────────────────────────────────────────────────────
    print(
        f"[breath] SR={SAMPLE_RATE} Hz  chunk={CHUNK_SIZE} ({_CHUNK_MS:.0f} ms)  "
        f"bandpass={BANDPASS_LOW}-{BANDPASS_HIGH} Hz\n"
        f"[breath] env_window={ENVELOPE_WINDOW_MS} ms ({_ENV_SAMPS} smp)  "
        f"smooth={SMOOTH_WINDOW_MS} ms ({_SMOOTH_N} chunks)  "
        f"gate_thr={SPEECH_GATE_THRESHOLD}",
        file=sys.stderr,
    )
    print(
        f"[breath] min_phase={MIN_BREATH_DURATION_S}s  swing={SWING_DB}dB  hold<{ACTIVITY_LEVEL}/{IDLE_WINDOW_S}s  "
        f"max_phase={MAX_PHASE_S}s  startup_mute={STARTUP_MUTE_S}s",
        file=sys.stderr,
    )
    print(f"[breath] Events → stdout (JSON)  +  {CSV_PATH}", file=sys.stderr)
    if args.ws:
        print(f"[breath] WebSocket → ws://localhost:{WS_PORT}  (open mandala.html)", file=sys.stderr)
    if osc_client:
        print(f"[breath] OSC  →  {OSC_HOST}:{OSC_PORT}", file=sys.stderr)
    print("[breath] Press Ctrl-C to stop.\n", file=sys.stderr)

    # ── Stream ────────────────────────────────────────────────────────────────
    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=CHUNK_SIZE,
            callback=_audio_callback,
        ):
            while True:
                raw_c = filt_c = None
                with _qlock:
                    if _queue:
                        raw_c, filt_c = _queue.popleft()
                if raw_c is not None:
                    _process(raw_c, filt_c)
                else:
                    time.sleep(0.005)

    except KeyboardInterrupt:
        print("\n[breath] Stopped.", file=sys.stderr)
    finally:
        _csv_file.close()


if __name__ == "__main__":
    main()
