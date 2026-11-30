#!/usr/bin/env python3
"""
simulate.py - a simulated breath source for testing the visualisations
without depending on the breath detector.

It plays the cycle  inhale -> hold_in -> exhale -> hold_out  and emits the
same detector outputs a real detector does (core/model.py: Assertion and
Frame). Those go through the real Derive and Sinks, so the stdout JSON,
CSV, WebSocket (ws://localhost:8765) and OSC output is identical to
breath.py's: same events, ids, durations, amplitudes, bpm_rolling, cycle_end
and 20 Hz level messages.

Usage
-----
    python simulate.py                       # default: 1 breath cycle ~13 s
    python simulate.py --peak 1.5 --speed 2  # louder and twice as fast
    python simulate.py --cycles 5            # stop after 5 cycles
    python simulate.py --pacer box           # breathe a pacer sequence, pacer running too

Live keys (in this terminal):
    UP / DOWN       peak level  +/- 0.1   (1.0 = a typical breath)
    RIGHT / LEFT    speed       +/- 0.1x  (2.0 = twice as fast)
    SPACE           restart at the start of an inhale
    Ctrl-C          stop

Do not run it at the same time as breath.py: both use the WebSocket port.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time

from core.model import (EXHALE, HOLD_IN, HOLD_OUT, INHALE, NONE, Assertion,
                        Frame)
from derive import Derive
from pacer.control import PacerController
from pacer.sequences import SequenceError
from sinks import Sinks, cmds, start_ws_server

# Same values as breath.py (not imported: breath.py needs the audio libraries).
WS_PORT  = 8765
OSC_HOST = "127.0.0.1"
OSC_PORT = 9000

STEP        = 0.05      # s per frame: 20 Hz, like the detector's level_hz
FLOOR       = 0.0003    # background amplitude when silent (energy detector units)
AMP_REF     = 0.004     # amplitude at level 1.0, above the floor
HOLD_LAG_S  = 1.5       # a hold is announced this long after the sound ends,
                        # like the detector's hold_min_s (capped at half the hold)
SOUND       = (INHALE, EXHALE)
DEFAULT_DURATIONS = {INHALE: 3.0, HOLD_IN: 3.0, EXHALE: 4.0, HOLD_OUT: 3.0}
PEAK_RANGE  = (0.1, 2.0)
SPEED_RANGE = (0.2, 5.0)


class Simulator:
    """Produces detector outputs for a repeating breath cycle.

    No clock of its own: `tick(dt)` advances the simulation by `dt` seconds
    and returns the Assertions and Frames produced, in order. `peak` and
    `speed` may be changed at any time; speed changes apply smoothly.
    """

    def __init__(self, peak: float = 1.0, speed: float = 1.0, durations=None,
                 jitter: float = 0.0, cycles: int = 0, seed=None, steps=None):
        """steps: optional [(state, seconds), ...] played in order instead of
        inhale -> hold_in -> exhale -> hold_out with `durations` (e.g. a pacer
        sequence's steps)."""
        self.peak, self.speed = peak, speed
        self.dur = {**DEFAULT_DURATIONS, **(durations or {})}
        self.steps = (list(steps) if steps else
                      [(s, self.dur[s]) for s in (INHALE, HOLD_IN, EXHALE, HOLD_OUT)])
        self._i = 0                  # index of the current step in self.steps
        self.jitter, self.max_cycles = jitter, cycles
        self.cycles_done = 0
        self.done = False
        self.t = 0.0                 # simulation (audio) clock, seconds
        self.state = None            # current segment; None before the first step
        self._rng = random.Random(seed)
        self._acc = 0.0
        self._restart = False
        self._p = 0.0                # progress through the segment, 0..1
        self._dur = 0.0              # this segment's length at speed 1.0
        self._mult = 1.0             # this phase's random loudness factor
        self._phase_peak = 0.0       # loudest frame amplitude in this phase
        self._hold_t0 = 0.0
        self._hold_sent = False

    def restart(self) -> None:
        """Start again from the beginning of an inhale on the next frame."""
        self._restart = True

    def tick(self, dt: float) -> list:
        if self.done:
            return []
        self._acc += dt
        outs: list = []
        while self._acc >= STEP - 1e-9 and not self.done:
            self._acc -= STEP
            self._step(outs)
        return outs

    # ── internals ────────────────────────────────────────────────────────────

    def _jit(self) -> float:
        return 1.0 + self._rng.uniform(-self.jitter, self.jitter) if self.jitter else 1.0

    def _begin(self, i: int, outs: list) -> None:
        self._i = i
        state, secs = self.steps[i]
        self.state, self._p = state, 0.0
        self._dur = max(0.0, secs * self._jit())
        if state in SOUND:
            self._mult = self._jit()
            self._phase_peak = 0.0
            outs.append(Assertion(emitted_at=self.t, frm=self.t, state=state, kind="start"))
        else:
            self._hold_t0, self._hold_sent = self.t, False

    def _advance(self, outs: list) -> None:
        """The current segment is over: begin the next one (skipping a hold
        of zero length, as a breath with no pause has none)."""
        nxt = self._i + 1
        if nxt == len(self.steps):
            nxt = 0
            self.cycles_done += 1
            if self.max_cycles and self.cycles_done >= self.max_cycles:
                self.done = True
                return
        self._begin(nxt, outs)
        if self.state not in SOUND and self._dur <= 0:
            self._advance(outs)

    def _step(self, outs: list) -> None:
        if self.state is None or self._restart:
            self._restart = False
            self._begin(0, outs)
        self.t += STEP
        self._p += STEP * self.speed / self._dur if self._dur > 0 else 1.0
        if self._p >= 1.0 - 1e-9:   # summing STEP/dur can fall just short of 1.0,
            self._p = max(self._p, 1.0)   # which would add a frame to every segment

        if self.state in SOUND:
            env = math.sin(math.pi * min(self._p, 1.0)) ** 2
            level = min(PEAK_RANGE[1], max(0.0, self.peak * self._mult * env))
            amp = FLOOR + level * AMP_REF
            self._phase_peak = max(self._phase_peak, amp)
            outs.append(Frame(t=self.t, level=round(level, 3), amplitude=round(amp, 6),
                              active=True))
            if self._p >= 1.0:
                outs.append(Assertion(emitted_at=self.t, frm=self.t, state=NONE, kind="end",
                                      segment={"peak": round(self._phase_peak, 6)}))
                self._advance(outs)
        else:
            outs.append(Frame(t=self.t, level=0.0, amplitude=FLOOR, active=False))
            if not self._hold_sent and self._p >= min(HOLD_LAG_S * self.speed / self._dur, 0.5):
                self._hold_sent = True
                outs.append(Assertion(emitted_at=self.t, frm=self._hold_t0, state=self.state,
                                      kind="hold"))
            if self._p >= 1.0:
                self._advance(outs)


# ── Command line ──────────────────────────────────────────────────────────────

def _clamp(v: float, lo_hi) -> float:
    return round(min(lo_hi[1], max(lo_hi[0], v)), 2)


def _read_keys(sim: Simulator) -> bool:
    """Apply any pending key presses to `sim` (Windows console). True if changed."""
    if sys.platform != "win32":
        return False
    import msvcrt
    changed = False
    while msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):                  # arrow keys come as a prefix + code
            code = msvcrt.getwch()
            if code == "H":   sim.peak  = _clamp(sim.peak + 0.1, PEAK_RANGE)
            elif code == "P": sim.peak  = _clamp(sim.peak - 0.1, PEAK_RANGE)
            elif code == "M": sim.speed = _clamp(sim.speed + 0.1, SPEED_RANGE)
            elif code == "K": sim.speed = _clamp(sim.speed - 0.1, SPEED_RANGE)
            else:
                continue
            changed = True
        elif ch == " ":
            sim.restart()
    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulated breath source (same output as breath.py)",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("--peak", type=float, default=1.0,
                    help="peak breath level, 1.0 = a typical breath (default 1.0)")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="breath speed multiplier, 2.0 = twice as fast (default 1.0)")
    ap.add_argument("--inhale-s", type=float, default=DEFAULT_DURATIONS[INHALE])
    ap.add_argument("--hold-in-s", type=float, default=DEFAULT_DURATIONS[HOLD_IN],
                    help="0 = no hold after the inhale")
    ap.add_argument("--exhale-s", type=float, default=DEFAULT_DURATIONS[EXHALE])
    ap.add_argument("--hold-out-s", type=float, default=DEFAULT_DURATIONS[HOLD_OUT],
                    help="0 = no hold after the exhale")
    ap.add_argument("--jitter", type=float, default=0.0,
                    help="random variation of durations and loudness, e.g. 0.15 = +/-15%%")
    ap.add_argument("--cycles", type=int, default=0, help="stop after N cycles (0 = forever)")
    ap.add_argument("--pacer", metavar="ID",
                    help="breathe this pacer sequence (instead of the --*-s durations) and "
                         "run the pacer alongside, with its events and match scores")
    ap.add_argument("--pacer-file", metavar="FILE",
                    help="pacer sequences JSON (default: pacer/sequences.json)")
    ap.add_argument("--osc", action="store_true", help="also send OSC to 127.0.0.1:9000")
    ap.add_argument("--csv", default="sim_log.csv",
                    help="event log (default sim_log.csv; breath_log.csv is left alone)")
    args = ap.parse_args()

    t0 = time.time()
    pacer = PacerController(t0, path=args.pacer_file)
    steps = None
    if args.pacer:
        try:
            steps = pacer.find(args.pacer).steps
        except SequenceError as e:
            ap.error(str(e))

    sim = Simulator(
        peak=_clamp(args.peak, PEAK_RANGE), speed=_clamp(args.speed, SPEED_RANGE),
        durations={INHALE: args.inhale_s, HOLD_IN: args.hold_in_s,
                   EXHALE: args.exhale_s, HOLD_OUT: args.hold_out_s},
        jitter=args.jitter, cycles=args.cycles, steps=steps)

    start_ws_server(WS_PORT)
    osc_client = None
    if args.osc:
        from pythonosc.udp_client import SimpleUDPClient  # type: ignore
        osc_client = SimpleUDPClient(OSC_HOST, OSC_PORT)
    derive = Derive(t0)
    out = Sinks(args.csv, ws=True, osc_client=osc_client, pacer_csv_path="sim_pacer_log.csv")
    if args.pacer:
        for msg in pacer.start(args.pacer, 0.0):
            out.send(msg)

    print(f"[sim] WebSocket -> ws://localhost:{WS_PORT}  (open wave.html / mandala.html)",
          file=sys.stderr)
    print("[sim] UP/DOWN = peak   LEFT/RIGHT = speed   SPACE = restart inhale   Ctrl-C = stop",
          file=sys.stderr)
    print(f"[sim] peak={sim.peak}  speed={sim.speed}", file=sys.stderr)

    last = time.monotonic()
    try:
        while not sim.done:
            if _read_keys(sim):
                print(f"[sim] peak={sim.peak}  speed={sim.speed}", file=sys.stderr)
            while cmds:                      # browser keys: only "inhale" means anything here
                if cmds.popleft() == "inhale":
                    sim.restart()
            now = time.monotonic()
            outs = sim.tick(now - last)
            for msg in derive.feed(outs):
                out.send(msg)
            pacer.observe(outs)
            for msg in pacer.tick(sim.t):
                out.send(msg)
            last = now
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n[sim] Stopped.", file=sys.stderr)
    finally:
        out.close()


if __name__ == "__main__":
    main()
