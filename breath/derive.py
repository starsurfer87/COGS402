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
        self._next_id = 1
        self._phase = None      # latest phase record (also the last item of _recs)
        self._hold = None       # {"id", "state", "frm"}: hold in progress
        self._peak = 0.0        # loudest frame amplitude in the phase (fallback)
        # Recent phases, oldest first. Cycles, BPM and cycle_end are worked out
        # from these on demand, never kept as running counters, so a label
        # correction (flip) fixes everything computed afterwards. Each record:
        #   id, state (names the phase's events), label (what the cycle logic
        #   sees: inhale/exhale, kept in step with corrections), frm, t (when
        #   its start was announced), peak, open, cycle_end_sent
        self._recs = collections.deque(maxlen=200)
        self._base_prev = None  # label of the last record dropped off the front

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
                self._hint(o.phase)
            elif isinstance(o, Frame):
                msgs.append(self._level(o))
        return msgs

    # ── helpers ───────────────────────────────────────────────────────────────

    def _hint(self, phase: str) -> None:
        """The detector says the last phase was `phase`, whatever it was called."""
        self.phase = phase
        if self._recs:
            self._recs[-1]["label"] = phase
        else:                       # nothing announced yet: remember the hint
            self._recs.append({"id": None, "state": phase, "label": phase, "frm": None,
                               "t": None, "peak": 0.0, "open": False, "cycle_end_sent": True})

    def _cycles(self):
        """(records, indices of the records that start a cycle).

        A cycle starts at the first inhale after an exhale, or at the very
        first inhale. An inhale that follows an inhale, with or without a hold
        between them, continues the cycle.
        """
        recs = list(self._recs)
        prev = self._base_prev
        starts = []
        for i, r in enumerate(recs):
            if r["label"] == INHALE and prev != INHALE:
                starts.append(i)
            prev = r["label"]
        return recs, starts

    @staticmethod
    def _peak_between(recs, i: int, j: int) -> float:
        """Loudest phase peak among recs[i:j]."""
        return max((r["peak"] for r in recs[i:j]), default=0.0)

    # Weight of each cycle in the rolling BPM relative to the next newer one:
    # newest = 1, the one before = BPM_DECAY, then BPM_DECAY**2, ... At 0.5 the
    # latest cycle carries about half the weight, so a change of pace shows up
    # within a cycle or two. 1.0 would be a plain average of the last 9 cycles.
    BPM_DECAY = 0.5

    def _rolling_bpm(self) -> float:
        """Cycles per minute over the last 10 cycle starts, weighted toward recent cycles."""
        recs, starts = self._cycles()
        ts = [recs[i]["t"] for i in starts[-10:]]
        if len(ts) < 2:
            return 0.0
        diffs = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]           # oldest first
        weights = [self.BPM_DECAY ** (len(diffs) - 1 - i) for i in range(len(diffs))]
        mean = sum(w * d for w, d in zip(weights, diffs)) / sum(weights)
        return 60.0 / mean

    def _cycle_end_before(self, recs, starts, i: int, now: float):
        """The cycle_end message for the inhale at recs[i] (or the one about to
        be appended, if i == len(recs)), or None if it closes no cycle."""
        prev_start = [s for s in starts if s < i]
        prev = recs[i - 1] if i > 0 else None
        if not prev_start or prev is None or prev["label"] != EXHALE:
            return None
        p = recs[prev_start[-1]]
        t = recs[i]["t"] if i < len(recs) else now
        return self._event("cycle_end", now, p["id"], t - p["t"],
                           self._peak_between(recs, prev_start[-1], i))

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
        seg["peak"] = max(seg["peak"], amp)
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
            # An inhale after an exhale closes the previous cycle right away
            # (cycle_end), based on the label it has now. If that label is later
            # corrected, the records are fixed, so BPM and later cycles stay right.
            recs, starts = self._cycles()
            prev = recs[-1]["label"] if recs else self._base_prev
            cycle_end = (self._cycle_end_before(recs, starts, len(recs), now)
                         if a.state == INHALE and prev != INHALE else None)
            if cycle_end is not None:
                msgs.append(cycle_end)
            seg_id = self._new_id()
            self._phase = {"id": seg_id, "state": a.state, "label": a.state, "frm": a.frm,
                           "t": now, "peak": 0.0, "open": True,
                           "cycle_end_sent": cycle_end is not None}
            if len(self._recs) == self._recs.maxlen:
                self._base_prev = self._recs[0]["label"]
            self._recs.append(self._phase)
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
                self._phase["label"] = a.state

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
            if self._phase is not None:         # a held phase is the latest phase too
                self._phase["label"] = self.phase
                self._late_cycle_end(now, msgs)
            msgs.append({**self._event(a.state, now, seg["id"] if seg else None),
                         "corrected": a.corrected})

    def _late_cycle_end(self, now: float, msgs: list) -> None:
        """A correction turned the latest phase into an inhale that follows an
        exhale, so it begins a cycle: send the cycle_end it missed at its start
        (measured to when that inhale really started, not to now)."""
        rec = self._phase
        if rec["label"] != INHALE or rec["cycle_end_sent"]:
            return
        recs, starts = self._cycles()
        i = len(recs) - 1
        if recs[i] is not rec or i not in starts:
            return
        cycle_end = self._cycle_end_before(recs, starts, i, now)
        if cycle_end is not None:
            rec["cycle_end_sent"] = True
            msgs.append(cycle_end)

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
