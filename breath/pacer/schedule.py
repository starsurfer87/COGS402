"""
schedule.py - the pacer timeline: which step of a sequence is due at time t.

Pure and clock-free: times are seconds on the same clock as the detector's
`now` (the audio clock), so a pacer run on a recording (--wav) is repeatable
and lines up exactly with the detected breath.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Optional

from annotations import Segment
from core.model import EXHALE, INHALE
from pacer.sequences import Sequence


@dataclass(frozen=True)
class Step:
    """One step of the running pacer: step `step` of cycle `cycle` (both from 0)."""
    state: str
    step: int
    cycle: int
    t: float             # when it starts
    duration_s: float

    def progress(self, t: float) -> float:
        return min(1.0, max(0.0, (t - self.t) / self.duration_s))


class Pacer:
    def __init__(self, seq: Sequence, start: float):
        self.seq, self.start = seq, start
        self.cycle_s = seq.cycle_s
        self._offsets = []              # start of each step within a cycle
        acc = 0.0
        for _, s in seq.steps:
            self._offsets.append(acc)
            acc += s
        self._next = (0, 0)             # (cycle, step) of the next step to announce

    # ── times ────────────────────────────────────────────────────────────────

    def step_start(self, cycle: int, step: int) -> float:
        return self.start + cycle * self.cycle_s + self._offsets[step]

    def cycle_start(self, cycle: int) -> float:
        return self.start + cycle * self.cycle_s

    def _step(self, cycle: int, step: int) -> Step:
        state, dur = self.seq.steps[step]
        return Step(state, step, cycle, self.step_start(cycle, step), dur)

    def state_at(self, t: float) -> Optional[Step]:
        """The step in progress at time t (None before the pacer started)."""
        if t < self.start:
            return None
        el = t - self.start
        cycle = int(el // self.cycle_s)
        within = el - cycle * self.cycle_s
        step = min(len(self._offsets) - 1, bisect.bisect_right(self._offsets, within) - 1)
        return self._step(cycle, step)

    # ── stream of step changes ───────────────────────────────────────────────

    def advance(self, now: float) -> list[Step]:
        """Steps that have begun since the last call, up to and including `now`."""
        out = []
        n = len(self.seq.steps)
        while self.step_start(*self._next) <= now:
            out.append(self._step(*self._next))
            c, s = self._next
            self._next = (c, s + 1) if s + 1 < n else (c + 1, 0)
        return out

    # ── uses of the timeline ─────────────────────────────────────────────────

    def expected_label(self, t: float) -> Optional[str]:
        """The breath phase (inhale / exhale) the pacer asks for at time t. During
        a hold it is the next breathing step, since a sound that starts in a hold
        is an early start of that step. None before the pacer started."""
        st = self.state_at(t)
        if st is None:
            return None
        n = len(self.seq.steps)
        for k in range(n):
            state = self.seq.steps[(st.step + k) % n][0]
            if state in (INHALE, EXHALE):
                return state
        return None                     # not reached: a sequence has a breathing step

    def segments(self, t0: float, t1: float) -> list[Segment]:
        """The pacer's steps over [t0, t1) as annotation segments."""
        st = self.state_at(max(t0, self.start))
        if st is None or t1 <= t0:
            return []
        out = []
        n = len(self.seq.steps)
        c, s = st.cycle, st.step
        while True:
            a = self.step_start(c, s)
            if a >= t1:
                break
            b = a + self.seq.steps[s][1]
            out.append(Segment(max(a, t0), min(b, t1), self.seq.steps[s][0]))
            c, s = (c, s + 1) if s + 1 < n else (c + 1, 0)
        return out
