"""
labels_io.py - read and write label files for the labeling tool.

The format, parser and validator belong to annotations.py (DESIGN_SPEC.md
section 6); this module only adds file naming, atomic saving and a lenient
read that reports problems instead of raising, so the editor can open a file
that needs fixing.
"""

from __future__ import annotations

import os

from annotations import AnnotationError, Segment, parse_labels, validate


def labels_path_for(audio_path: str) -> str:
    """<recording>.labels.txt next to the audio file."""
    return os.path.splitext(audio_path)[0] + ".labels.txt"


def format_labels(segs: list[Segment]) -> str:
    """Tab-separated lines sorted by time, in the Audacity label format."""
    ordered = sorted(segs, key=lambda s: (s.start, s.end))
    return "".join(f"{s.start:.3f}\t{s.end:.3f}\t{s.label}\n" for s in ordered)


def save_labels(path: str, segs: list[Segment], duration: float | None = None) -> None:
    """Validate, then write atomically. Raises AnnotationError and leaves any
    existing file untouched if the segments are invalid."""
    segs = [Segment(round(s.start, 3), round(s.end, 3), s.label) for s in segs]
    validate(segs, duration, source=os.path.basename(path))
    tmp = path + ".tmp"
    with open(tmp, "w", newline="\n") as f:
        f.write(format_labels(segs))
    os.replace(tmp, path)


def read_labels(path: str, duration: float | None = None
                ) -> tuple[list[Segment], list[str]]:
    """Return (segments, problems). A missing file is simply no labels. A file
    that parses but fails validation still returns its segments, with the
    problems listed; a file that does not parse returns no segments."""
    if not os.path.exists(path):
        return [], []
    with open(path) as f:
        text = f.read()
    try:
        segs = parse_labels(text, source=os.path.basename(path))
    except AnnotationError as e:
        return [], e.problems
    try:
        validate(segs, duration, source=os.path.basename(path))
    except AnnotationError as e:
        return segs, e.problems
    return segs, []
