"""
derive.py - turn detector outputs into the event / level messages.

Detectors emit assertions, phase hints and frames (core/model.py). Everything
the rest of the system consumes - the JSON events on stdout, the CSV, the
WebSocket and OSC messages, and the browser pages - is built here, once, for
every detector. See DESIGN_SPEC.md section 5 and EVENT_CHANGES.md.

Events are about ONE segment (a breath phase or a hold), so every field on an
event describes the same thing:

    inhale / exhale        a phase started (or its label was corrected)
    inhale_end / exhale_end    that phase's sound ended: duration_s, amplitude
    hold_in / hold_out     silence became a hold (or its label was corrected)
    hold_in_end / hold_out_end   that hold ended: duration_s
    cycle_end              a full breath cycle completed: duration_s, amplitude

Start events carry no duration or amplitude (not known yet). `id` ties a
segment's start, end and corrections together. `bpm_rolling` is session-wide,
not about the segment.

Event timestamps are the assertion's `emitted_at` (audio time) plus `t0`, the
wall-clock start of a live session (0.0 for offline files).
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
        self._next_id = 1
        self._phase = None      # {"id", "state", "frm", "open"}: latest phase
        self._hold = None       # {"id", "state", "frm"}: hold in progress
        self._peak = 0.0        # loudest frame amplitude in the phase (fallback)
        self._cycle_peak = 0.0  # loudest phase peak since the cycle began
        self._cycle_id = None   # id of the inhale that began the cycle

    def feed(self, outputs: list) -> list[dict]:
        """Consume detector outputs in order; return the messages to send.

        Each message is a dict with an "event" key (see the module docstring)
        or "level".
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

    def _new_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def _event(self, name: str, now: float, seg_id, dur=None, amp=None) -> dict:
        d = {"event": name, "timestamp": round(self.t0 + now, 3)}
        if dur is not None:
            d["duration_s"] = round(dur, 3)
        if amp is not None:
            d["amplitude"] = round(amp, 6)
        d["bpm_rolling"] = round(self._rolling_bpm(), 2)
        if seg_id is not None:
            d["id"] = seg_id
        return d

    def _end_phase(self, end_frm: float, now: float, stats, msgs: list) -> None:
        """Close the phase in progress and announce its stats."""
        seg = self._phase
        stats = stats or {}
        # Always from the detector's own timestamps, never taken from `stats`:
        # the event's duration then matches the timeline that scoring reads.
        dur = end_frm - seg["frm"]
        amp = stats["peak"] if "peak" in stats else self._peak
        seg["open"] = False
        self._cycle_peak = max(self._cycle_peak, amp)
        msgs.append(self._event(seg["state"] + "_end", now, seg["id"], dur, amp))

    def _end_hold(self, end_frm: float, now: float, msgs: list) -> None:
        h = self._hold
        self._hold = None
        msgs.append(self._event(h["state"] + "_end", now, h["id"], end_frm - h["frm"]))

    # ── assertions ────────────────────────────────────────────────────────────

    def _assertion(self, a: Assertion, msgs: list) -> None:
        now = a.emitted_at

        if a.kind == "start":
            if self._hold is not None:
                self._end_hold(a.frm, now, msgs)
            if self._phase is not None and self._phase["open"]:
                self._end_phase(a.frm, now, None, msgs)   # detector sent no end
            if a.state == INHALE:
                if self.phase == EXHALE and self._inhale_ts:
                    msgs.append(self._event("cycle_end", now, self._cycle_id,
                                            now - self._inhale_ts[-1], self._cycle_peak))
                self._inhale_ts.append(now)
                self._cycle_peak = 0.0
            seg_id = self._new_id()
            self._phase = {"id": seg_id, "state": a.state, "frm": a.frm, "open": True}
            if a.state == INHALE:
                self._cycle_id = seg_id
            self._peak = 0.0
            msgs.append(self._event(a.state, now, seg_id))
            self.phase, self.held = a.state, False

        elif a.kind == "end":
            if self._phase is not None and self._phase["open"]:
                self._end_phase(a.frm, now, a.segment, msgs)

        elif a.kind == "resume":
            if self._phase is not None:
                self._phase["open"] = True      # a later end re-sends this segment's stats

        elif a.kind == "hold":
            self._hold = {"id": self._new_id(), "state": a.state, "frm": a.frm}
            msgs.append(self._event(a.state, now, self._hold["id"]))
            self.held = True
            self.phase = INHALE if a.state == HOLD_IN else EXHALE

        elif a.kind == "revise":
            if self._phase is not None:         # relabel the sound; no event
                self._phase["state"] = a.state

        elif a.kind == "flip":
            if a.state in (HOLD_IN, HOLD_OUT):
                seg = self._hold
                self.held = True
                self.phase = INHALE if a.state == HOLD_IN else EXHALE
            else:
                seg = self._phase
                self.phase, self.held = a.state, False
            if seg is not None:
                seg["state"] = a.state
            msgs.append({**self._event(a.state, now, seg["id"] if seg else None),
                         "corrected": a.corrected})

    def _level(self, f: Frame) -> dict:
        if f.active and f.amplitude > self._peak:
            self._peak = f.amplitude
        return {
            "event":     "level",
            "timestamp": round(self.t0 + f.t, 3),
            "level":     f.level,
            "amplitude": f.amplitude,
            "on_thr":    f.on_thr,
            "off_thr":   f.off_thr,
            "active":    f.active,
            "phase":     self.phase,
            "held":      bool(self.held),
            "speech":    f.speech,
        }
