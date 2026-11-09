"""
annotations.py - ground-truth label files (DESIGN_SPEC.md section 6).

One segment per line, tab-separated:  start<TAB>end<TAB>label
(seconds from the start of the audio). Audacity's label-track export is
already in this format. Lines that are blank or start with `\\` or `#` are
ignored, and extra columns after the label are ignored.

Labels: inhale, exhale, hold_in, hold_out. `ignore` marks a region excluded
from scoring (speech, noise, unclear breathing). Time not covered by any
label is "none".
"""

from __future__ import annotations

from dataclasses import dataclass

LABELS = ("inhale", "exhale", "hold_in", "hold_out")
IGNORE = "ignore"
_VALID = LABELS + (IGNORE,)


class AnnotationError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("\n".join(problems))
        self.problems = problems


@dataclass
class Segment:
    start: float
    end: float
    label: str


def parse_labels(text: str, source: str = "<labels>") -> list[Segment]:
    segs: list[Segment] = []
    problems: list[str] = []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("\\") or line.startswith("#"):
            continue
        parts = line.split("\t") if "\t" in line else line.split(None, 2)
        if len(parts) < 3:
            problems.append(f"{source}:{n}: expected start, end, label: {line!r}")
            continue
        try:
            start, end = float(parts[0]), float(parts[1])
        except ValueError:
            problems.append(f"{source}:{n}: start/end are not numbers: {line!r}")
            continue
        label = parts[2].split()[0].lower() if parts[2].split() else ""
        if label not in _VALID:
            problems.append(f"{source}:{n}: unknown label {parts[2]!r} "
                            f"(use {', '.join(_VALID)})")
            continue
        segs.append(Segment(start, end, label))
    if problems:
        raise AnnotationError(problems)
    return segs


def validate(segs: list[Segment], duration: float | None = None,
             source: str = "<labels>", tolerance: float = 0.05) -> None:
    """Raise AnnotationError for reversed/negative times, overlaps between
    scored labels, or labels beyond the end of the audio."""
    problems: list[str] = []
    for s in segs:
        if s.start < 0:
            problems.append(f"{source}: negative start in {s}")
        if s.end <= s.start:
            problems.append(f"{source}: end is not after start in {s}")
        if duration is not None and s.end > duration + tolerance:
            problems.append(f"{source}: {s.label} {s.start:.2f}-{s.end:.2f} s "
                            f"runs past the end of the audio ({duration:.2f} s)")
    scored = sorted((s for s in segs if s.label != IGNORE), key=lambda s: s.start)
    for a, b in zip(scored, scored[1:]):
        if b.start < a.end - 1e-9:
            problems.append(f"{source}: {a.label} {a.start:.2f}-{a.end:.2f} s overlaps "
                            f"{b.label} {b.start:.2f}-{b.end:.2f} s")
    if problems:
        raise AnnotationError(problems)


def load_labels(path: str, duration: float | None = None) -> list[Segment]:
    with open(path) as f:
        segs = parse_labels(f.read(), source=path)
    validate(segs, duration, source=path)
    return segs
