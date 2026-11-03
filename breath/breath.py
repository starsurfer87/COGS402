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
    python breath.py --calibrate   # 10-s ambient recording -> recommended threshold
    python breath.py --wav f.wav   # run the detector offline on a recording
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
SPEECH_GATE_THRESHOLD  = 0.12655    # dRMS/dt; raise this if breath triggers the gate
SPEECH_GATE_HOLDOFF_MS = 800     # ms  — suppress events after a speech transient
MIN_BREATH_DURATION_S  = 1.0     # s   — min time between two phase onsets
STARTUP_MUTE_S         = 2.5    # s   — ignore events during initial mic settling
# Breath-sound detector: a phase starts only when NEW breath sound appears.
# Silence (sound fading back to the noise floor) never advances the phase.
ON_RATIO               = 2.5    # × noise floor — envelope above this = breath sound
OFF_RATIO              = 1.6    # × noise floor — envelope below this = silence
ONSET_CONFIRM_MS       = 150    # ms  — sound must persist this long to start a phase
OFFSET_CONFIRM_MS      = 250    # ms  — silence must persist this long to end a phase
HOLD_MIN_S             = 1.5    # s   — silence longer than this emits hold_in / hold_out
DIP_RATIO              = 0.55   # back-to-back phases: envelope must dip below peak × this …
REBOUND_RATIO          = 1.5    # … then rise to dip_min × this to count as a new phase
FLOOR_DOUBLE_S         = 15.0   # s   — noise floor can creep up by 2× over this time
FLOOR_MIN              = 1e-7   # lower clamp on the noise floor estimate
# Inhale/exhale labelling. Phases alternate; these keep the labels the right way round.
SYNC_ONSET_S           = 1.0    # s   — SPACE within this long after a sound starts labels it inhale
LEARN_PHASES           = 6      # phases after a SPACE sync used to learn how your in/out differ
AUTO_FLIP              = True   # auto-correct inverted labels (exhale assumed louder until learned)
FLIP_WINDOW            = 5      # recent inhale/exhale pairs considered …
FLIP_MIN_WRONG         = 4      # … this many must look inverted before the labels flip
VOTE_MARGIN            = 0.5    # min score difference (≈14 % louder by default) for a pair to vote
CSV_PATH               = "breath_log.csv"
OSC_HOST               = "127.0.0.1"
OSC_PORT               = 9000
METER_SCALE            = 0.005   # envelope value that fills the ASCII bar (tune to mic)
WS_PORT                = 8765
LEVEL_HZ               = 20     # rate of the continuous "level" stream (WebSocket / OSC)
LEVEL_PEAK_ALPHA       = 0.3    # how fast the "typical breath peak" used for level adapts
MAX_BACKLOG_S          = 0.5    # s   — if processing falls this far behind the mic, skip ahead
METER_HZ               = 20     # ASCII meter redraw rate (console writes are slow on Windows)
# ╚══════════════════════════════════════════════════════════════════════════╝

# ── Derived constants (do not edit) ──────────────────────────────────────────
_CHUNK_MS  = CHUNK_SIZE / SAMPLE_RATE * 1000                   # ≈ 16.0 ms
_ENV_SAMPS = int(SAMPLE_RATE * ENVELOPE_WINDOW_MS / 1000)      # 3200 samples
_SMOOTH_N  = max(3, round(SMOOTH_WINDOW_MS / _CHUNK_MS))       # ≈ 31 chunks
_HOLDOFF_N = max(1, round(SPEECH_GATE_HOLDOFF_MS / _CHUNK_MS)) # ≈ 50 chunks
_ONSET_N   = max(1, round(ONSET_CONFIRM_MS / _CHUNK_MS))       # ≈ 9 chunks
_OFFSET_N  = max(1, round(OFFSET_CONFIRM_MS / _CHUNK_MS))      # ≈ 16 chunks
_FLOOR_RISE = 2.0 ** (_CHUNK_MS / 1000 / FLOOR_DOUBLE_S)       # per-chunk floor creep
_LEVEL_N   = max(1, round(1000 / LEVEL_HZ / _CHUNK_MS))        # ≈ 3 chunks

# Enable ANSI escape codes on Windows
if sys.platform == "win32":
    os.system("")  # noqa: S605
    import msvcrt
else:
    msvcrt = None

# Commands from the keyboard / WebSocket clients ("inhale" = sync, "flip")
_cmds = collections.deque()

_ws_clients: set = set()
_level_clients: set = set()   # clients that opted in to the level stream with {"subscribe": "level"}

_ws_out = collections.deque(maxlen=200)   # oldest messages dropped if clients stall
_ws_wake = threading.Event()

def _ws_send(evt: dict, level_only: bool = False):
    """Queue a message; the sender thread delivers it. Never blocks the caller.
    level_only messages go only to clients subscribed to the level stream."""
    _ws_out.append((json.dumps(evt), level_only))
    _ws_wake.set()

def _ws_sender():
    while True:
        _ws_wake.wait()
        _ws_wake.clear()
        while _ws_out:
            msg, level_only = _ws_out.popleft()
            dead = set()
            for ws in list(_level_clients if level_only else _ws_clients):
                try:
                    ws.send(msg)
                except Exception:
                    dead.add(ws)
            _ws_clients.difference_update(dead)
            _level_clients.difference_update(dead)

def _start_ws_server():
    from websockets.sync.server import serve as ws_serve
    def _handler(websocket):
        _ws_clients.add(websocket)
        print(f"[ws] client connected  total={len(_ws_clients)}", file=sys.stderr)
        try:
            for msg in websocket:
                # Accept plain "inhale" / "flip" or {"cmd": "inhale"}.
                # A client opts in to the level stream with {"subscribe": "level"}.
                try:
                    data = json.loads(msg)
                    if data.get("subscribe") == "level":
                        _level_clients.add(websocket)
                    cmd = data.get("cmd", "")
                except Exception:
                    cmd = str(msg).strip()
                if cmd in ("inhale", "flip"):
                    _cmds.append(cmd)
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
    threading.Thread(target=_ws_sender, daemon=True).start()


# ── Windows console: disable QuickEdit ───────────────────────────────────────
# In the classic Windows console, clicking the window starts a text selection
# and every console write then BLOCKS until the selection is cleared — which
# freezes detection while the mic keeps buffering. Returns a restore function.

def _disable_quickedit():
    if sys.platform != "win32":
        return lambda: None
    try:
        import ctypes
        k32  = ctypes.windll.kernel32
        h    = k32.GetStdHandle(-10)            # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if not k32.GetConsoleMode(h, ctypes.byref(mode)):
            return lambda: None
        old = mode.value
        k32.SetConsoleMode(h, (old | 0x80) & ~0x40)   # EXTENDED_FLAGS on, QUICK_EDIT off
        return lambda: k32.SetConsoleMode(h, old)
    except Exception:
        return lambda: None


# ── Filter design ─────────────────────────────────────────────────────────────

def _design_filter():
    """4th-order Butterworth bandpass; returns (sos, zi)."""
    nyq = SAMPLE_RATE / 2.0
    sos = butter(4, [BANDPASS_LOW / nyq, BANDPASS_HIGH / nyq],
                 btype="band", output="sos")
    return sos, sosfilt_zi(sos)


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
    parser.add_argument("--wav", metavar="FILE",
        help="Process a WAV recording instead of the live microphone (for testing/tuning)")
    # Testing aid for --wav: inject commands at file times, e.g. --cmd 12.5:inhale
    parser.add_argument("--cmd", action="append", default=[], help=argparse.SUPPRESS)
    # Testing aid for --wav: print the level stream to stdout as well
    parser.add_argument("--levels", action="store_true", help=argparse.SUPPRESS)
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
        extrasaction="ignore",   # e.g. "corrected" goes to stdout / WebSocket only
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

    # ── Level stream: WebSocket / OSC only (too frequent for stdout / CSV) ────
    def _level_out(msg: dict) -> None:
        if args.levels:
            print(json.dumps(msg), flush=True)
        if args.ws and _level_clients:
            _ws_send(msg, level_only=True)
        if osc_client:
            osc_client.send_message(
                "/breath/level",
                [msg["level"], msg["raw"], int(msg["active"]),
                 msg["phase"] or "", int(msg["held"])],
            )

    # ── ASCII level meter (written to stderr, does not pollute JSON stdout) ───
    _MW = 40
    _meter_t = [0.0]
    def _meter(level: float, speech: bool, label: str = "") -> None:
        if args.wav:
            return
        t = time.time()
        if t - _meter_t[0] < 1.0 / METER_HZ:
            return
        _meter_t[0] = t
        # Auto-scale: full bar ≈ 1.5 × your loudest typical breath (once known)
        scale  = 1.5 * max(_S.ref_peak.values()) if _S.ref_peak else METER_SCALE
        filled = min(_MW, int(_MW * level / max(scale, 1e-9)))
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
    # Recent inhale timestamps for rolling BPM
    _inhale_ts   = collections.deque(maxlen=10)

    _speech_hold = 0
    _prev_rms    = 0.0

    # Breath-sound detector state
    class _S:
        floor     = None    # adaptive noise-floor estimate of the smoothed envelope
        active    = False   # True while breath sound is present
        above_n   = 0       # consecutive chunks above the on-threshold
        below_n   = 0       # consecutive chunks below the off-threshold
        phase     = None    # "inhale" | "exhale" — the phase currently in progress
        onset_t   = None    # when the current phase's sound started
        offset_t  = None    # when the current phase's sound ended (None while sounding)
        peak      = 0.0     # loudest envelope value in the current phase
        in_dip    = False   # envelope has dipped well below peak (possible phase change)
        dip_min   = 0.0
        held      = False   # hold event already emitted for this silence
        prev_dur  = 0.0     # sound duration of the last completed phase
        prev_peak = 0.0     # peak envelope of the last completed phase
        pid       = 0       # phase counter
        cen_sum   = 0.0     # energy-weighted spectral centroid accumulator (current phase)
        cen_w     = 0.0
        ref_peak  = {}      # per phase: running "typical" peak → level 1.0
        level_n   = 0       # chunks since last level message

    # ── Inhale/exhale labelling: sync, learning, auto-correction ──────────────
    # Each completed phase gets a feature vector [log peak, spectral centroid kHz].
    # score = W · features, higher = more exhale-like. W defaults to "exhale is
    # louder"; after a SPACE sync it is learned from your own breaths.
    class _L:
        W       = np.array([1.0 / np.log(1.3), 0.0]) if AUTO_FLIP else None
        hist    = collections.deque(maxlen=FLIP_WINDOW + 1)   # [pid, label, feat]
        votes   = collections.deque(maxlen=FLIP_WINDOW)       # +1 ok, -1 inverted
        learn   = None    # {pid: [label, feat]} while learning after a sync

    _spec_win   = np.hanning(CHUNK_SIZE)
    _spec_freqs = np.fft.rfftfreq(CHUNK_SIZE, 1.0 / SAMPLE_RATE)
    _spec_band  = (_spec_freqs >= 80) & (_spec_freqs <= 4000)
    _last_now   = [0.0]

    def _rolling_bpm() -> float:
        if len(_inhale_ts) < 2:
            return 0.0
        diffs = [_inhale_ts[i + 1] - _inhale_ts[i] for i in range(len(_inhale_ts) - 1)]
        return 60.0 / (sum(diffs) / len(diffs))

    def _event(name: str, now: float, dur: float, amp: float) -> dict:
        return {
            "event":       name,
            "timestamp":   round(now, 3),
            "duration_s":  round(dur, 3),
            "amplitude":   round(amp, 6),
            "bpm_rolling": round(_rolling_bpm(), 2),
        }

    def _start_phase(now: float, level: float) -> str:
        """New breath sound began → advance to the next phase (strict alternation)."""
        new = "exhale" if _S.phase == "inhale" else "inhale"
        if new == "inhale":
            if _S.phase == "exhale" and _inhale_ts:
                _emit(_event("cycle_end", now, now - _inhale_ts[-1], _S.prev_peak))
            _inhale_ts.append(now)
        # duration_s / amplitude describe the phase that just completed
        _emit(_event(new, now, _S.prev_dur, _S.prev_peak))
        _S.phase, _S.onset_t, _S.offset_t = new, now, None
        _S.peak, _S.in_dip, _S.held = level, False, False
        _S.pid += 1
        _S.cen_sum = _S.cen_w = 0.0
        return new.upper()

    def _finish_phase() -> None:
        """Record the features of the phase whose sound just ended."""
        if _S.phase is None:
            return
        r = _S.ref_peak.get(_S.phase)
        _S.ref_peak[_S.phase] = _S.peak if r is None else r + LEVEL_PEAK_ALPHA * (_S.peak - r)
        cen  = _S.cen_sum / _S.cen_w if _S.cen_w > 0 else 0.0
        feat = np.array([np.log(max(_S.peak, 1e-12)), cen / 1000.0])
        if _L.learn is not None:
            _L.learn[_S.pid] = [_S.phase, feat]
            if len(_L.learn) >= LEARN_PHASES:
                _learn_finish()
            return
        if _L.hist and _L.hist[-1][0] == _S.pid:      # same phase resumed: update
            _L.hist[-1][2] = feat
            return
        _L.hist.append([_S.pid, _S.phase, feat])
        if _L.W is None or len(_L.hist) < 2:
            return
        p_pid, p_lab, p_feat = _L.hist[-2]
        if p_pid != _S.pid - 1 or p_lab == _S.phase:
            return
        ex, inh = (feat, p_feat) if _S.phase == "exhale" else (p_feat, feat)
        diff = float(_L.W @ (ex - inh))
        if abs(diff) >= VOTE_MARGIN:
            _L.votes.append(1 if diff > 0 else -1)
        if list(_L.votes).count(-1) >= FLIP_MIN_WRONG:
            print(f"\n[breath] labels looked inverted for {FLIP_MIN_WRONG} breaths "
                  f"— auto-flipping", file=sys.stderr)
            _flip(_last_now[0], "auto")

    def _learn_finish() -> None:
        samples = list(_L.learn.values())
        _L.learn = None
        _L.hist.clear()
        _L.votes.clear()
        X_in = np.array([f for lab, f in samples if lab == "inhale"])
        X_ex = np.array([f for lab, f in samples if lab == "exhale"])
        if len(X_in) < 2 or len(X_ex) < 2:
            print("\n[breath] learn: not enough of both phases — keeping previous model",
                  file=sys.stderr)
            return
        d   = X_ex.mean(0) - X_in.mean(0)
        s2  = (X_ex.var(0) + X_in.var(0)) / 2 + np.array([0.01, 0.0025])
        sep = np.abs(d) / np.sqrt(s2)
        desc = f"exhale {np.exp(d[0]):.2f}x as loud, centroid {d[1] * 1000:+.0f} Hz"
        if sep.max() < 1.0:
            _L.W = None
            print(f"\n[breath] learn: inhale/exhale sound too similar ({desc}) — "
                  f"auto-correct off, relying on alternation + SPACE", file=sys.stderr)
        else:
            w = d / s2
            _L.W = w / float(w @ d)
            print(f"\n[breath] learn: {desc} — auto-correct on", file=sys.stderr)

    def _flip(now: float, reason: str) -> None:
        """Swap the current phase label and re-announce it with the right name.
        reason ("auto" | "manual" | "sync") is sent as the event's "corrected"
        field so clients can tell a correction from a new phase starting."""
        if _S.phase is None:
            return
        _S.phase = "exhale" if _S.phase == "inhale" else "inhale"
        _S.ref_peak = {("exhale" if k == "inhale" else "inhale"): v
                       for k, v in _S.ref_peak.items()}
        for h in _L.hist:
            h[1] = "exhale" if h[1] == "inhale" else "inhale"
        if _L.learn:
            for v in _L.learn.values():
                v[0] = "exhale" if v[0] == "inhale" else "inhale"
        _L.votes.clear()
        if _S.held:
            name = "hold_in" if _S.phase == "inhale" else "hold_out"
        else:
            name = _S.phase
        _emit({**_event(name, now, _S.prev_dur, _S.prev_peak), "corrected": reason})

    def _command(cmd: str, now: float) -> None:
        if cmd == "flip":
            print("\n[breath] manual flip", file=sys.stderr)
            _flip(now, "manual")
        elif cmd == "inhale":
            # "I am starting an inhale": a sound that just began IS the inhale;
            # otherwise the NEXT sound will be the inhale.
            if _S.active and _S.onset_t is not None and now - _S.onset_t <= SYNC_ONSET_S:
                if _S.phase != "inhale":
                    _flip(now, "sync")
            elif _S.phase != "exhale":
                if _S.active:
                    _flip(now, "sync")       # the sound playing now is the exhale
                else:
                    _S.phase = "exhale"      # silent: next onset alternates to inhale
            print(f"\n[breath] SPACE sync — learning your breath for {LEARN_PHASES} phases",
                  file=sys.stderr)
            _L.learn = {}
            _L.hist.clear()
            _L.votes.clear()

    def _process(raw: np.ndarray, filt: np.ndarray, now: float, t0: float) -> None:
        nonlocal _speech_hold, _prev_rms
        _last_now[0] = now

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
        if len(_rms_chunks) < _SMOOTH_N:
            _meter(filt_rms, speech, "")
            return
        chunk_arr = np.array(list(_rms_chunks)[-_SMOOTH_N:], dtype=np.float64)
        smoothed  = float(np.dot(hann, chunk_arr))

        # ── Step 4 · Breath-sound onset / offset detector ─────────────────────
        # A phase advances ONLY when new breath sound starts (from silence, or
        # after a clear dip in a continuous breath). When the sound fades to
        # silence the current phase is kept, and a long silence is reported as
        # hold_in / hold_out — so holding your breath holds the phase.
        if not speech:
            # Noise floor: follows the envelope down instantly, creeps up slowly.
            if _S.floor is None:
                _S.floor = smoothed
            _S.floor = max(FLOOR_MIN, min(_S.floor * _FLOOR_RISE, smoothed))
            on_thr  = _S.floor * ON_RATIO
            off_thr = _S.floor * OFF_RATIO
            muted   = (now - t0) < STARTUP_MUTE_S
            since   = (now - _S.onset_t) if _S.onset_t is not None else 1e9

            if not _S.active:
                _S.above_n = _S.above_n + 1 if smoothed > on_thr else 0
                if _S.above_n >= _ONSET_N and not muted:
                    _S.active, _S.below_n = True, 0
                    if since >= MIN_BREATH_DURATION_S:
                        _start_phase(now, smoothed)
                    else:
                        # Too soon after the last onset: same phase resuming.
                        _S.offset_t = None
                elif (_S.phase and not _S.held and _S.offset_t is not None
                        and now - _S.offset_t >= HOLD_MIN_S):
                    _S.held = True
                    _emit(_event("hold_in" if _S.phase == "inhale" else "hold_out",
                                 now, _S.prev_dur, _S.prev_peak))
            else:
                _S.peak = max(_S.peak, smoothed)
                pw = np.abs(np.fft.rfft(raw * _spec_win))[_spec_band] ** 2
                if pw.sum() > 0:
                    _S.cen_sum += float(pw @ _spec_freqs[_spec_band])
                    _S.cen_w   += float(pw.sum())
                _S.below_n = _S.below_n + 1 if smoothed < off_thr else 0
                if _S.below_n >= _OFFSET_N:
                    # Sound ended — phase is complete, but do NOT advance it.
                    _S.active, _S.above_n = False, 0
                    _S.offset_t  = now - OFFSET_CONFIRM_MS / 1000
                    if _S.onset_t is not None:
                        _S.prev_dur = _S.offset_t - _S.onset_t
                    _S.prev_peak = _S.peak
                    _finish_phase()
                elif smoothed < _S.peak * DIP_RATIO:
                    if not _S.in_dip:
                        _S.in_dip, _S.dip_min = True, smoothed
                    _S.dip_min = min(_S.dip_min, smoothed)
                elif (_S.in_dip and smoothed > _S.dip_min * REBOUND_RATIO
                        and smoothed > on_thr and since >= MIN_BREATH_DURATION_S):
                    # Continuous breath with a clear dip: inhale turned into exhale.
                    _S.prev_dur, _S.prev_peak = since, _S.peak
                    _finish_phase()
                    _start_phase(now, smoothed)

        if speech:
            label = ""
        elif _S.phase is None:
            label = "waiting"
        elif _S.active:
            label = _S.phase.upper()
        elif _S.held:
            label = "HOLD (" + ("full" if _S.phase == "inhale" else "empty") + ")"
        else:
            label = _S.phase.upper() + " (pause)"
        if _L.learn is not None:
            label += " [learning]"
        _meter(smoothed, speech, label)

        # ── Step 5 · Continuous level stream (~LEVEL_HZ) ──────────────────────
        # level: 0 at silence, ~1 at a typical peak for this phase (can exceed 1).
        _S.level_n += 1
        if _S.level_n >= _LEVEL_N and _S.floor is not None:
            _S.level_n = 0
            off_thr = _S.floor * OFF_RATIO
            # Each phase is scaled to its own typical peak, so quiet inhales
            # still reach ~1; "raw" keeps the absolute loudness.
            ref = (_S.ref_peak.get(_S.phase)
                   or next(iter(_S.ref_peak.values()), _S.floor * ON_RATIO * 4))
            level   = (smoothed - off_thr) / max(ref - off_thr, 1e-12)
            _level_out({
                "event":  "level",
                "timestamp": round(now, 3),
                "level":  round(min(max(level, 0.0), 2.0), 3),
                "raw":    round(smoothed, 7),
                "amplitude": round(smoothed, 6),   # same envelope as raw (name used by breathcurve.html)
                "on_thr": round(_S.floor * ON_RATIO, 7),   # envelope above this = breath sound
                "off_thr": round(off_thr, 7),              # envelope below this = silence
                "active": bool(_S.active and not speech),
                "phase":  _S.phase,
                "held":   bool(_S.held),
                "speech": bool(speech),
            })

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
        f"[breath] on/off={ON_RATIO}/{OFF_RATIO}×floor  min_phase={MIN_BREATH_DURATION_S}s  "
        f"hold_after={HOLD_MIN_S}s  startup_mute={STARTUP_MUTE_S}s",
        file=sys.stderr,
    )
    print(f"[breath] Events → stdout (JSON)  +  {CSV_PATH}", file=sys.stderr)
    if args.ws:
        print(f"[breath] WebSocket → ws://localhost:{WS_PORT}  (open mandala.html)", file=sys.stderr)
    if osc_client:
        print(f"[breath] OSC  →  {OSC_HOST}:{OSC_PORT}", file=sys.stderr)

    # ── Offline WAV mode ──────────────────────────────────────────────────────
    if args.wav:
        from scipy.io import wavfile
        from scipy.signal import resample_poly
        sr, data = wavfile.read(args.wav)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if np.issubdtype(data.dtype, np.integer):
            data = data / float(np.iinfo(data.dtype).max)
        data = data.astype(np.float32)
        if sr != SAMPLE_RATE:
            data = resample_poly(data, SAMPLE_RATE, sr).astype(np.float32)
        print(f"[breath] WAV → {args.wav}  ({len(data) / SAMPLE_RATE:.1f}s)\n", file=sys.stderr)
        t0 = 0.0   # timestamps are seconds from the start of the file
        pending = sorted((float(c.split(":")[0]), c.split(":")[1]) for c in args.cmd)
        try:
            for i in range(0, len(data) - CHUNK_SIZE + 1, CHUNK_SIZE):
                while pending and pending[0][0] <= t0 + i / SAMPLE_RATE:
                    _command(pending.pop(0)[1], t0 + i / SAMPLE_RATE)
                raw = data[i : i + CHUNK_SIZE]
                filt, zi_state[0] = sosfilt(sos, raw, zi=zi_state[0])
                _process(raw, filt.astype(np.float32), t0 + i / SAMPLE_RATE, t0)
        finally:
            sys.stderr.write("\n")
            _csv_file.close()
        return

    print("[breath] SPACE = sync (press as you START an inhale)   F = flip in/out   "
          "Ctrl-C = stop\n", file=sys.stderr)

    # ── Stream ────────────────────────────────────────────────────────────────
    # Detection runs on the AUDIO clock (samples received), not the wall clock,
    # so timing stays correct even if processing is briefly delayed.
    t0        = time.time()
    n_chunks  = 0
    max_q     = max(1, round(MAX_BACKLOG_S * 1000 / _CHUNK_MS))
    _restore_console = _disable_quickedit()
    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=CHUNK_SIZE,
            callback=_audio_callback,
        ):
            while True:
                while msvcrt and msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch == " ":
                        _cmds.append("inhale")
                    elif ch in "fF":
                        _cmds.append("flip")
                audio_now = t0 + n_chunks * CHUNK_SIZE / SAMPLE_RATE
                while _cmds:
                    _command(_cmds.popleft(), audio_now)
                raw_c = filt_c = None
                skipped = 0
                with _qlock:
                    # Fell behind (console blocked, CPU hiccup …)? Skip stale audio
                    # rather than replaying it as a burst of late events.
                    while len(_queue) > max_q:
                        _queue.popleft()
                        skipped += 1
                    if _queue:
                        raw_c, filt_c = _queue.popleft()
                if skipped:
                    n_chunks += skipped
                    print(f"\n[breath] processing stalled — skipped "
                          f"{skipped * _CHUNK_MS / 1000:.1f}s of audio", file=sys.stderr)
                if raw_c is not None:
                    n_chunks += 1
                    _process(raw_c, filt_c, t0 + n_chunks * CHUNK_SIZE / SAMPLE_RATE, t0)
                else:
                    time.sleep(0.005)

    except KeyboardInterrupt:
        print("\n[breath] Stopped.", file=sys.stderr)
    finally:
        _restore_console()
        _csv_file.close()


if __name__ == "__main__":
    main()
