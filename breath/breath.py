#!/usr/bin/env python3
"""
breath.py — Real-time breath detection tool

Reads from the default microphone and emits breath events (inhale, exhale,
cycle_end, hold_in, hold_out) as JSON lines to stdout, writes a rolling CSV
log, and optionally sends OSC / WebSocket messages.

The detection itself lives in detectors/ (default: band). This file wires
audio input -> detector -> derive -> outputs. See DESIGN_SPEC.md.

Usage
-----
    python breath.py               # detect and print events
    python breath.py --osc         # also forward via OSC to 127.0.0.1:9000
    python breath.py --ws          # also broadcast via WebSocket
    python breath.py --calibrate   # 10-s ambient recording -> energy detector's speech gate
    python breath.py --wav f.wav   # run the detector offline on a recording
                                   # (any audio file ffmpeg can read, e.g. .m4a/.mp4)
    python breath.py --ws --pacer a52    # start with the A52 pacer running
    python breath.py --pacer-list        # list the pacer sequences
"""

import argparse
import collections
import os
import sys
import threading
import time

import numpy as np
import sounddevice as sd

from derive import Derive
from detectors import DETECTORS, load_param_file, make_detector, parse_overrides
from detectors.energy import EnergyParams       # for --calibrate (energy-specific)
from pacer.control import PacerController, parse_cmd
from pacer.sequences import SequenceError
from sinks import Meter, Sinks, cmds, start_ws_server
from sources import disable_quickedit, load_audio, to_rate

# ── Output / runtime settings (detector tuning lives in EnergyParams) ────────
CSV_PATH        = "breath_log.csv"
OSC_HOST        = "127.0.0.1"
OSC_PORT        = 9000
WS_PORT         = 8765
MAX_BACKLOG_S   = 0.5    # s — if processing falls this far behind the mic, skip ahead
METER_HZ        = 20     # ASCII meter redraw rate (console writes are slow on Windows)
METER_SCALE     = 0.005  # meter full-scale for detectors that don't supply their own

# Enable ANSI escape codes on Windows
if sys.platform == "win32":
    os.system("")  # noqa: S605
    import msvcrt
else:
    msvcrt = None


# ── Calibration ───────────────────────────────────────────────────────────────

def calibrate(p: EnergyParams) -> None:
    """Record 10 s of ambient noise and recommend SPEECH_GATE_THRESHOLD."""
    duration = 10
    print(
        f"[calibrate] Recording {duration}s of ambient noise — stay quiet …",
        file=sys.stderr,
    )
    audio = sd.rec(
        duration * p.sample_rate, samplerate=p.sample_rate, channels=1, dtype="float32"
    )
    sd.wait()
    samples = audio[:, 0]

    drms_vals: list = []
    prev_rms = 0.0
    for i in range(0, len(samples) - p.chunk_size, p.chunk_size):
        block    = samples[i : i + p.chunk_size]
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
    print(f"[calibrate] Set speech_gate_threshold in EnergyParams "
          f"(detectors/energy.py) and re-run.", file=sys.stderr)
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
        help="Process an audio recording instead of the live microphone (for testing/tuning)")
    parser.add_argument("--detector", choices=sorted(DETECTORS), default="band",
        help="Which breath detector to use (default: band)")
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
        help="Override a detector parameter, e.g. --param hold_min_s=1.0 (repeatable)")
    parser.add_argument("--param-file", metavar="FILE",
        help="Load detector parameters from a JSON file, e.g. "
             "detectors/band_mouth_breathing_defaults.json (--param overrides it)")
    parser.add_argument("--pacer", metavar="ID",
        help="Start with this pacer sequence running (P toggles it; see --pacer-list)")
    parser.add_argument("--pacer-file", metavar="FILE",
        help="Pacer sequences JSON (default: pacer/sequences.json)")
    parser.add_argument("--pacer-list", action="store_true",
        help="List the pacer sequences and exit")
    parser.add_argument("--no-pacer-prior", action="store_true",
        help="Don't let detectors that support it (band) use the running pacer as "
             "their inhale/exhale prior (on by default)")
    # Testing aid for --wav: inject commands at file times, e.g. --cmd 12.5:inhale,
    # --cmd 20:pacer=box, --cmd 60:pacer_stop
    parser.add_argument("--cmd", action="append", default=[], help=argparse.SUPPRESS)
    # Testing aid for --wav: print the level stream to stdout as well
    parser.add_argument("--levels", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.pacer_list:
        try:
            seqs = PacerController(path=args.pacer_file).sequences
        except SequenceError as e:
            parser.error(str(e))
        for s in seqs.values():
            steps = ", ".join(f"{st} {d:g}s" for st, d in s.steps)
            print(f"{s.id:<12} {s.name:<20} cycle {s.cycle_s:g}s  ({steps})")
        sys.exit(0)

    if args.calibrate:
        calibrate(EnergyParams())    # recommends the energy detector's speech gate

    if args.ws:
        start_ws_server(WS_PORT)

    # ── OSC client (optional) ─────────────────────────────────────────────────
    osc_client = None
    if args.osc:
        from pythonosc.udp_client import SimpleUDPClient  # type: ignore
        osc_client = SimpleUDPClient(OSC_HOST, OSC_PORT)

    # ── Detector → derive → sinks ─────────────────────────────────────────────
    try:
        params = load_param_file(args.param_file) if args.param_file else {}
        params.update(parse_overrides(args.param))
        det = make_detector(args.detector, params)
    except ValueError as e:
        parser.error(str(e))
    # Event timestamps: seconds from the start of the file, or Unix time live.
    t0     = 0.0 if args.wav else time.time()
    derive = Derive(t0)
    out    = Sinks(CSV_PATH, ws=args.ws, osc_client=osc_client,
                   levels_stdout=args.levels)
    # The console meter needs a detector that supplies `display`
    # (level, speech, label); `meter_scale` is optional.
    has_meter = hasattr(det, "display")
    meter  = Meter(METER_HZ, enabled=has_meter and not args.wav)

    # ── Pacer (off unless --pacer, P, or a WebSocket command turns it on) ────
    # A detector opts in to the pacer prior by having a `prior` attribute; it
    # is used whenever a pacer is running, unless --no-pacer-prior.
    use_prior = not args.no_pacer_prior and hasattr(det, "prior")
    pacer = PacerController(t0, path=args.pacer_file, prior=use_prior)
    if use_prior:
        det.prior = pacer.prior
    if args.pacer:
        try:
            pacer.find(args.pacer)
        except SequenceError as e:
            parser.error(str(e))

    def handle(outputs: list, now: float) -> None:
        for msg in derive.feed(outputs):
            out.send(msg)
        pacer.observe(outputs)
        for msg in pacer.tick(now):
            out.send(msg)

    def command(cmd, now: float) -> None:
        """A keyboard / WebSocket / --cmd command: pacer commands are dicts."""
        if isinstance(cmd, dict):
            for msg in pacer.command(cmd, now):
                out.send(msg)
        else:
            handle(det.command(cmd, now), now)

    sr, chunk = det.sample_rate, det.chunk_size
    chunk_ms  = chunk / sr * 1000

    # ── Startup banner ────────────────────────────────────────────────────────
    print(f"[breath] detector={det.name}  SR={sr} Hz  chunk={chunk} ({chunk_ms:.0f} ms)",
          file=sys.stderr)
    for line in getattr(det, "describe", lambda: [])():
        print(f"[breath] {line}", file=sys.stderr)
    if args.param_file:
        print(f"[breath] Parameters ← {args.param_file}", file=sys.stderr)
    print(f"[breath] Events → stdout (JSON)  +  {CSV_PATH}", file=sys.stderr)
    if args.ws:
        print(f"[breath] WebSocket → ws://localhost:{WS_PORT}  (open mandala.html)", file=sys.stderr)
    if osc_client:
        print(f"[breath] OSC  →  {OSC_HOST}:{OSC_PORT}", file=sys.stderr)
    if args.pacer:
        print(f"[breath] Pacer → {pacer.find(args.pacer).id}  (detector prior "
              f"{'on' if use_prior else 'off'})", file=sys.stderr)
        for msg in pacer.start(args.pacer, 0.0):
            out.send(msg)

    # ── Offline file mode ─────────────────────────────────────────────────────
    if args.wav:
        data, file_sr = load_audio(args.wav)
        data = to_rate(data, file_sr, sr)
        print(f"[breath] WAV → {args.wav}  ({len(data) / sr:.1f}s)\n", file=sys.stderr)
        pending = sorted(((float(c.split(":", 1)[0]), parse_cmd(c.split(":", 1)[1]))
                          for c in args.cmd), key=lambda tc: tc[0])
        try:
            for i in range(0, len(data) - chunk + 1, chunk):
                # Timestamps are seconds from the start of the file (chunk start).
                now = i / sr
                while pending and pending[0][0] <= now:
                    command(pending.pop(0)[1], now)
                handle(det.process(data[i : i + chunk], now), now)
        finally:
            sys.stderr.write("\n")
            out.close()
        return

    print("[breath] SPACE = sync (press as you START an inhale)   F = flip in/out   "
          "P = pacer on/off   Ctrl-C = stop\n", file=sys.stderr)

    # ── Audio chunk queue: sounddevice thread → main thread ───────────────────
    _queue = collections.deque()
    _qlock = threading.Lock()

    def _audio_callback(indata, frames, time_info, status):
        # Runs in sounddevice's internal thread — keep it minimal.
        raw = indata[:, 0].copy()
        with _qlock:
            _queue.append(raw)

    # ── Stream ────────────────────────────────────────────────────────────────
    # Detection runs on the AUDIO clock (samples received), not the wall clock,
    # so timing stays correct even if processing is briefly delayed.
    n_chunks  = 0
    max_q     = max(1, round(MAX_BACKLOG_S * 1000 / chunk_ms))
    _restore_console = disable_quickedit()
    try:
        with sd.InputStream(
            samplerate=sr,
            channels=1,
            dtype="float32",
            blocksize=chunk,
            callback=_audio_callback,
        ):
            while True:
                while msvcrt and msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch == " ":
                        cmds.append("inhale")
                    elif ch in "fF":
                        cmds.append("flip")
                    elif ch in "pP":
                        cmds.append({"cmd": "pacer_toggle"})
                audio_now = n_chunks * chunk / sr
                while cmds:
                    command(cmds.popleft(), audio_now)
                raw_c = None
                skipped = 0
                with _qlock:
                    # Fell behind (console blocked, CPU hiccup …)? Skip stale audio
                    # rather than replaying it as a burst of late events.
                    while len(_queue) > max_q:
                        _queue.popleft()
                        skipped += 1
                    if _queue:
                        raw_c = _queue.popleft()
                if skipped:
                    n_chunks += skipped
                    print(f"\n[breath] processing stalled — skipped "
                          f"{skipped * chunk_ms / 1000:.1f}s of audio", file=sys.stderr)
                if raw_c is not None:
                    n_chunks += 1
                    now = n_chunks * chunk / sr
                    handle(det.process(raw_c, now), now)
                    if has_meter:
                        meter.update(*det.display, getattr(det, "meter_scale", METER_SCALE))
                else:
                    time.sleep(0.005)

    except KeyboardInterrupt:
        print("\n[breath] Stopped.", file=sys.stderr)
    finally:
        _restore_console()
        out.close()


if __name__ == "__main__":
    main()
