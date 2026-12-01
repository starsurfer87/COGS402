"""
match.py - live pacer match metric (see evaluation/pacer_match.py for what is
measured). One PacerMatch belongs to one run of one pacer: starting, stopping
or switching the pacer starts a new one, so the history is cleared.
"""

from __future__ import annotations

import math

from evaluation.pacer_match import match_arrays, window_arrays
from evaluation.timeline import CODES, DT
from pacer.schedule import Pacer


class PacerMatch:
    def __init__(self, pacer: Pacer, assertions, grace_s: float = 0.5,
                 settle_s: float = 2.0, window_cycles: int = 10, decay: float = 0.8):
        """`assertions`: the detector's assertion dicts so far (a shared,
        growing sequence; earlier ones are needed where they still cover the
        window)."""
        self.pacer = pacer
        self.assertions = assertions
        self.grace_frames = max(0, round(grace_s / DT))
        self.settle_s, self.window_cycles, self.decay = settle_s, window_cycles, decay
        self._next = 0          # next pacer cycle to score

    def update(self, now: float) -> list[dict]:
        """Score each cycle that ended at least `settle_s` ago (so late hold
        and flip assertions have arrived). Returns one result per cycle."""
        out = []
        p = self.pacer
        while p.cycle_start(self._next + 1) + self.settle_s <= now:
            out.append(self.score(self._next))
            self._next += 1
        return out

    def score(self, k: int) -> dict:
        """Score the window of cycles ending with cycle k (re-built from the
        corrected timeline every time, so late corrections fix older cycles)."""
        p = self.pacer
        first = max(0, k - self.window_cycles + 1)
        t0, t1 = p.cycle_start(first), p.cycle_start(k + 1)
        pacer, detected = window_arrays(list(self.assertions), p.segments(t0, t1), t0, t1)
        n = len(pacer)

        def frame(t):           # same rounding as the timeline's segment spans
            return min(n, max(0, int(math.ceil((t - t0) / DT - 0.5))))
        bounds = [(frame(p.cycle_start(c)), frame(p.cycle_start(c + 1)))
                  for c in range(first, k + 1)]
        prev = CODES[p.seq.steps[-1][0]] if first > 0 else None
        # Early in a run the window isn't full yet: assume the missing cycles matched
        # perfectly, so the first (usually poor, still finding the rhythm) cycles
        # don't set the agreement on their own. They drop out as real cycles arrive.
        prior = self.window_cycles - len(bounds)
        res = match_arrays(pacer, detected, bounds, self.grace_frames, self.decay, prev,
                           prior_cycles=prior)
        res["cycle"] = k
        return res
