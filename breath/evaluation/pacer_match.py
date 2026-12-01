"""
pacer_match.py - how well the detected breath follows a pacer.

Shares the evaluator's machinery: the detected breath is the detector's
corrected timeline (timeline.corrected_timeline, so flips and backdated holds
are counted), the pacer is turned into frames exactly like ground-truth labels
(timeline.truth_arrays), and lag uses score.py's segment matching.

    agreement   share of frames where the detected state equals the pacer's.
                For `grace_s` after each pacer step change, the previous step
                also counts (one-sided: reaction time only makes people late).
                Detected "none" (silence too short to be a hold) never matches.
    lag_s       mean (detected start - pacer start) of inhale / exhale steps,
                over steps paired one-to-one with a detected phase (IoU >= 0.5)

Both are worked out per pacer cycle and averaged with weights decay**age
(newest cycle = 1).
"""

from __future__ import annotations

import numpy as np

from annotations import Segment
from evaluation.score import match_segments, runs
from evaluation.timeline import CODES, DT, corrected_timeline, n_frames, truth_arrays

BREATH_CODES = (CODES["inhale"], CODES["exhale"])


def window_arrays(assertions: list[dict], segments: list[Segment], t0: float, t1: float,
                  dt: float = DT):
    """(pacer codes, detected codes) for the window [t0, t1), frame 0 at t0.

    `assertions` are detector assertion dicts (Assertion.to_dict()); every one
    emitted so far may be passed, earlier ones only matter where they still
    cover the window. `segments` are the pacer's steps (Pacer.segments)."""
    n = n_frames(t1 - t0, dt)
    shifted = [{**a, "from": a["from"] - t0,
                "to": None if a.get("to") is None else a["to"] - t0} for a in assertions]
    detected = corrected_timeline(shifted, n, dt)
    pacer, _ = truth_arrays([Segment(s.start - t0, s.end - t0, s.label) for s in segments],
                            n, dt)
    return pacer, detected


def grace_alternative(pacer: np.ndarray, grace_frames: int, prev_code=None) -> np.ndarray:
    """For each frame, the pacer state that also counts as a match (-1 = none):
    the previous step's state for `grace_frames` after each change. `prev_code`
    is the pacer state just before frame 0, if there was one."""
    alt = np.full(len(pacer), -1, dtype=np.int8)
    if grace_frames <= 0 or len(pacer) == 0:
        return alt
    if prev_code is not None and prev_code != pacer[0]:
        alt[:grace_frames] = prev_code
    for b in np.nonzero(np.diff(pacer))[0] + 1:
        alt[b:b + grace_frames] = pacer[b - 1]
    return alt


def _weighted(values: list, decay: float):
    """Mean of (cycle_age, value) pairs weighted decay**age; None if empty."""
    if not values:
        return None
    ws = [decay ** age for age, _ in values]
    return sum(w * v for w, (_, v) in zip(ws, values)) / sum(ws)


def match_arrays(pacer: np.ndarray, detected: np.ndarray, cycle_bounds: list,
                 grace_frames: int, decay: float = 0.8, prev_code=None,
                 dt: float = DT, prior_cycles: int = 0) -> dict:
    """Score `detected` against `pacer` (equal-length state-code arrays).

    cycle_bounds: [(lo, hi), ...] frame ranges of the pacer cycles, oldest first.
    prior_cycles: assumed perfectly matching cycles (agreement 1) before the
    oldest real one; they count in the weighted agreement at the oldest ages,
    so early in a run one poor cycle doesn't decide the score on its own.
    lag_s and the per-cycle lists use real cycles only.
    Returns agreement / lag_s (weighted over cycles), the newest cycle's own
    values, and per-cycle lists."""
    ok = (detected == pacer) | (detected == grace_alternative(pacer, grace_frames, prev_code))
    n_cyc = len(cycle_bounds)
    per_agree = [float(ok[lo:hi].mean()) if hi > lo else None for lo, hi in cycle_bounds]

    # lag: pair pacer inhale/exhale steps with detected phases of the same label
    lags: list[list[float]] = [[] for _ in range(n_cyc)]
    p_runs, d_runs = runs(pacer, set(BREATH_CODES)), runs(detected, set(BREATH_CODES))
    for c in BREATH_CODES:
        ps = [(s, e) for cc, s, e in p_runs if cc == c]
        ds = [(s, e) for cc, s, e in d_runs if cc == c]
        for i, j in match_segments([(s * dt, e * dt) for s, e in ps],
                                   [(s * dt, e * dt) for s, e in ds]):
            k = next((k for k, (lo, hi) in enumerate(cycle_bounds) if lo <= ps[i][0] < hi), None)
            if k is not None:
                lags[k].append((ds[j][0] - ps[i][0]) * dt)
    per_lag = [sum(v) / len(v) if v else None for v in lags]

    def age(k):
        return n_cyc - 1 - k
    agreement = _weighted([(age(k), a) for k, a in enumerate(per_agree) if a is not None]
                          + [(n_cyc + j, 1.0) for j in range(prior_cycles)], decay)
    lag = _weighted([(age(k), l) for k, l in enumerate(per_lag) if l is not None], decay)
    return {"agreement": agreement, "agreement_last": per_agree[-1] if per_agree else None,
            "lag_s": lag, "lag_last": per_lag[-1] if per_lag else None,
            "cycles": n_cyc, "per_cycle_agreement": per_agree, "per_cycle_lag": per_lag}
