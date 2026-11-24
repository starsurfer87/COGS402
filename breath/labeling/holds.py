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
DESIGN_SPEC.md section 9. The labels are meant to be ground truth, so change
the minimum length in the tool if your recordings call for something else.

The same module infers the "outside" ignore regions: everything before the
first marked phase and after the last one is `ignore`, because nothing there
was labelled, so a detector should not be scored on it.
"""

from __future__ import annotations

from annotations import IGNORE, Segment

DEFAULT_HOLD_MIN = 0.5     # seconds of silence that make a hold
MIN_OUTSIDE = 0.05         # shorter stretches before/after the breathing are not worth an ignore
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


def derive_outer_ignores(segs: list[Segment], duration: float) -> list[Segment]:
    """`ignore` regions for the time before the first inhale/exhale and after
    the last one (none if there are no phases at all)."""
    phases = [s for s in segs if s.label in HOLD_AFTER]
    if not phases:
        return []
    first = min(s.start for s in phases)
    last = max(s.end for s in phases)
    out: list[Segment] = []
    if first >= MIN_OUTSIDE:
        out.append(Segment(0.0, round(first, 3), IGNORE))
    if duration - last >= MIN_OUTSIDE:
        out.append(Segment(round(last, 3), round(duration, 3), IGNORE))
    return out


def split_outer_ignores(segs: list[Segment], duration: float
                        ) -> tuple[list[Segment], list[Segment]]:
    """Return (segments without the outside-ignores, the outside-ignores found).
    An `ignore` counts as one of them if it matches the region that would be
    inferred, to within a millisecond or two. Any other `ignore` is the user's."""
    derived = derive_outer_ignores(segs, duration)
    found = [s for s in segs if s.label == IGNORE and
             any(abs(s.start - d.start) < 0.002 and abs(s.end - d.end) < 0.002 for d in derived)]
    return [s for s in segs if s not in found], found


def with_holds(segs: list[Segment], min_hold: float = DEFAULT_HOLD_MIN) -> list[Segment]:
    """The segments plus their inferred holds, sorted by time."""
    others, _ = split_holds(segs)
    return sorted(others + derive_holds(others, min_hold), key=lambda s: (s.start, s.end))
