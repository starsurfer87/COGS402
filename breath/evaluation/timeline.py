"""
timeline.py - turn a detector's assertion log (and the ground truth) into
per-frame label arrays on a common time grid (DESIGN_SPEC.md section 3).

Grid: frame k covers [k*dt, (k+1)*dt) and is read at its centre.
State codes: 0 none, 1 inhale, 2 exhale, 3 hold_in, 4 hold_out.
"""

from __future__ import annotations

import numpy as np

from evaluation.annotations import IGNORE, Segment

DT = 0.01   # seconds per frame

CODES = {"none": 0, "inhale": 1, "exhale": 2, "hold_in": 3, "hold_out": 4}
NAMES = {v: k for k, v in CODES.items()}


def n_frames(duration: float, dt: float = DT) -> int:
    return int(np.ceil(duration / dt - 1e-9))


def _span(frm: float, to, n: int, dt: float) -> tuple[int, int]:
    """Frame index range [lo, hi) whose centres lie in [frm, to)."""
    lo = int(np.ceil(frm / dt - 0.5))
    hi = n if to is None else int(np.ceil(to / dt - 0.5))
    return max(lo, 0), min(hi, n)


def _apply(belief: np.ndarray, a: dict, dt: float) -> None:
    lo, hi = _span(a["from"], a.get("to"), len(belief), dt)
    if hi > lo:
        belief[lo:hi] = CODES[a["state"]]


def corrected_timeline(assertions: list[dict], n: int, dt: float = DT) -> np.ndarray:
    """The detector's final belief about every moment: all assertions applied
    in emission order, later ones overwriting earlier ones."""
    belief = np.zeros(n, dtype=np.int8)
    for a in sorted(assertions, key=lambda a: a["emitted_at"]):   # stable
        _apply(belief, a, dt)
    return belief


def strict_timeline(assertions: list[dict], n: int, dt: float = DT) -> np.ndarray:
    """What the detector was reporting at each moment: the label for time t is
    read after applying only the assertions emitted by t."""
    belief = np.zeros(n, dtype=np.int8)
    out = np.zeros(n, dtype=np.int8)
    pending = sorted(assertions, key=lambda a: a["emitted_at"])   # stable
    j = 0
    for k in range(n):
        tau = (k + 0.5) * dt
        while j < len(pending) and pending[j]["emitted_at"] <= tau:
            _apply(belief, pending[j], dt)
            j += 1
        out[k] = belief[k]
    return out


def truth_arrays(segments: list[Segment], n: int, dt: float = DT):
    """Ground truth as (state codes, ignore mask) on the same grid."""
    codes = np.zeros(n, dtype=np.int8)
    ignore = np.zeros(n, dtype=bool)
    for s in segments:
        lo, hi = _span(s.start, s.end, n, dt)
        if hi <= lo:
            continue
        if s.label == IGNORE:
            ignore[lo:hi] = True
        else:
            codes[lo:hi] = CODES[s.label]
    return codes, ignore
