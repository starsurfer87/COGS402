"""
holds.py - infer hold_in / hold_out labels from inhale / exhale labels
(labeling/DESIGN.md, "Holds are inferred").

You only mark inhales and exhales (and `ignore` regions). A hold is the silence
between two breath phases that lasts at least `min_hold` seconds:

* it starts the moment the preceding sound stops and ends when the next phase
  starts, so it touches both neighbours (DESIGN_SPEC.md section 6);
* it is `hold_in` after an inhale and `hold_out` after an exhale;
* silence before the first phase or after the last one is not a hold (nothing
  bounds it);
* a gap that overlaps an `ignore` region is not a hold: the region is there
  because that stretch was not clean silence.

This is the provisional answer to the open "hold guideline" question in
DESIGN_SPEC.md section 9. The 1.5 s default matches the energy detector's
`hold_min_s`, but the labels are meant to be ground truth, so change it in the
tool if your recordings call for something else.
"""

from __future__ import annotations

from annotations import IGNORE, Segment

DEFAULT_HOLD_MIN = 1.5     # seconds of silence that make a hold
HOLD_AFTER = {"inhale": "hold_in", "exhale": "hold_out"}
HOLD_LABELS = tuple(HOLD_AFTER.values())


def split_holds(segs: list[Segment]) -> tuple[list[Segment], list[Segment]]:
    """Return (everything except holds, the holds)."""
    others = [s for s in segs if s.label not in HOLD_LABELS]
    holds = [s for s in segs if s.label in HOLD_LABELS]
    return others, holds


def derive_holds(segs: list[Segment], min_hold: float = DEFAULT_HOLD_MIN) -> list[Segment]:
    """Holds implied by the inhale/exhale segments in `segs` (any hold
    segments passed in are ignored)."""
    phases = sorted((s for s in segs if s.label in HOLD_AFTER), key=lambda s: s.start)
    ignores = [s for s in segs if s.label == IGNORE]
    holds: list[Segment] = []
    for a, b in zip(phases, phases[1:]):
        gap = b.start - a.end
        if gap <= 0.001 or gap + 1e-9 < min_hold:
            continue
        if any(i.start < b.start and i.end > a.end for i in ignores):
            continue
        holds.append(Segment(round(a.end, 3), round(b.start, 3), HOLD_AFTER[a.label]))
    return holds


def with_holds(segs: list[Segment], min_hold: float = DEFAULT_HOLD_MIN) -> list[Segment]:
    """The segments plus their inferred holds, sorted by time."""
    others, _ = split_holds(segs)
    return sorted(others + derive_holds(others, min_hold), key=lambda s: (s.start, s.end))
