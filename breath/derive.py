"""
derive.py - turn detector outputs into the legacy event / level messages.

Detectors emit assertions, phase hints and frames (core/model.py). Everything
the rest of the system consumes - the JSON events on stdout, the CSV, the
WebSocket and OSC messages, and the browser pages - is built here, once, for
every detector. See DESIGN_SPEC.md section 5.

Event timestamps are the assertion's `emitted_at` (audio time) plus `t0`, the
wall-clock start of a live session (0.0 for offline files), exactly as the old
`now` in breath.py.
"""

from __future__ import annotations

import collections

from core.model import (EXHALE, HOLD_IN, HOLD_OUT, INHALE, Assertion, Frame,
                        PhaseHint)


class Derive:
    def __init__(self, t0: float = 0.0):
        self.t0 = t0
        self.phase = None                       # last inhale/exhale seen
        self.held = False
        self._inhale_ts = collections.deque(maxlen=10)   # for rolling BPM

    def feed(self, outputs: list) -> list[dict]:
        """Consume detector outputs in order; return the messages to send.

        Each message is a dict with an "event" key: "inhale", "exhale",
        "cycle_end", "hold_in", "hold_out" or "level".
        """
        msgs: list[dict] = []
        for o in outputs:
            if isinstance(o, Assertion):
                self._assertion(o, msgs)
            elif isinstance(o, PhaseHint):
                self.phase = o.phase
            elif isinstance(o, Frame):
                msgs.append(self._level(o))
        return msgs

    # ── helpers ───────────────────────────────────────────────────────────────

    def _rolling_bpm(self) -> float:
        ts = self._inhale_ts
        if len(ts) < 2:
            return 0.0
        diffs = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
        return 60.0 / (sum(diffs) / len(diffs))

    def _event(self, name: str, now: float, dur: float, amp: float) -> dict:
        return {
            "event":       name,
            "timestamp":   round(self.t0 + now, 3),
            "duration_s":  round(dur, 3),
            "amplitude":   round(amp, 6),
            "bpm_rolling": round(self._rolling_bpm(), 2),
        }

    def _assertion(self, a: Assertion, msgs: list) -> None:
        comp = a.completed or {}
        dur = comp.get("duration_s", 0.0)
        amp = comp.get("amplitude", 0.0)
        now = a.emitted_at

        if a.kind == "start":
            if a.state == INHALE:
                if self.phase == EXHALE and self._inhale_ts:
                    msgs.append(self._event("cycle_end", now,
                                            now - self._inhale_ts[-1], amp))
                self._inhale_ts.append(now)
            msgs.append(self._event(a.state, now, dur, amp))
            self.phase, self.held = a.state, False
        elif a.kind == "hold":
            msgs.append(self._event(a.state, now, dur, amp))
            self.held = True
            self.phase = INHALE if a.state == HOLD_IN else EXHALE
        elif a.kind == "flip":
            msgs.append({**self._event(a.state, now, dur, amp),
                         "corrected": a.corrected})
            if a.state in (HOLD_IN, HOLD_OUT):
                self.held = True
                self.phase = INHALE if a.state == HOLD_IN else EXHALE
            else:
                self.phase, self.held = a.state, False
        # "resume", "end" and "revise" change the timeline only, not the events.

    def _level(self, f: Frame) -> dict:
        return {
            "event":     "level",
            "timestamp": round(self.t0 + f.t, 3),
            "level":     f.level,
            "raw":       f.raw,
            "amplitude": f.amplitude,
            "on_thr":    f.on_thr,
            "off_thr":   f.off_thr,
            "active":    f.active,
            "phase":     self.phase,
            "held":      bool(self.held),
            "speech":    f.speech,
        }
