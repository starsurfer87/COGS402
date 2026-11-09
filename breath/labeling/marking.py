"""
marking.py - turn hold-to-mark key events into label segments
(labeling/DESIGN.md, "Live marking").

While recording you hold a key for as long as a phase lasts: key-down is the
start and key-up the end. A person reacts late, so both edges are shifted
earlier by a reaction lag (default 0.2 s) before the segments are written;
the editor is then used to fine-tune them.

Rules
* Only one scored phase is open at a time. Pressing another scored key closes
  the open one at that moment (the earlier key is treated as released).
* `ignore` is independent: it may overlap anything and does not close or get
  closed by the scored phases.
* Repeated key-downs (key auto-repeat) and key-ups with no key-down are
  ignored.
* A `None` label means "release everything" (the browser window lost focus).
* Anything still open when the recording ends is closed at the end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from annotations import IGNORE, Segment

DEFAULT_LAG = 0.2    # seconds a person typically takes to react
MIN_LEN = 0.05       # segments shorter than this (after the lag) are dropped


@dataclass
class KeyEvent:
    t: float                 # seconds on the audio clock
    label: Optional[str]     # None = release every open key
    down: bool


def events_to_segments(events: list[KeyEvent], duration: float,
                       lag_start: float = DEFAULT_LAG,
                       lag_end: float = DEFAULT_LAG,
                       min_len: float = MIN_LEN) -> list[Segment]:
    """Convert key events into segments on the audio clock (see module doc)."""
    raw: list[tuple[float, float, str]] = []
    open_: dict[str, float] = {}

    def close(label: str, t: float) -> None:
        start = open_.pop(label, None)
        if start is not None and t > start:
            raw.append((start, t, label))

    for ev in sorted(events, key=lambda e: e.t):
        if ev.label is None:
            for label in list(open_):
                close(label, ev.t)
        elif ev.down:
            if ev.label in open_:
                continue                                  # key auto-repeat
            if ev.label != IGNORE:
                for label in [x for x in open_ if x != IGNORE]:
                    close(label, ev.t)                    # switching phase
            open_[ev.label] = ev.t
        else:
            close(ev.label, ev.t)
    for label in list(open_):
        close(label, duration)

    segs: list[Segment] = []
    for start, end, label in raw:
        start = max(0.0, start - lag_start)
        end = min(duration, end - lag_end)
        if end - start >= min_len:
            segs.append(Segment(round(start, 3), round(end, 3), label))
    return _remove_overlaps(segs, min_len)


def _remove_overlaps(segs: list[Segment], min_len: float) -> list[Segment]:
    """Trim scored segments so none overlap (a lag larger than a short gap can
    push a start before the previous end). `ignore` segments are left alone."""
    scored = sorted((s for s in segs if s.label != IGNORE), key=lambda s: s.start)
    ignored = [s for s in segs if s.label == IGNORE]
    out: list[Segment] = []
    for s in scored:
        if out and s.start < out[-1].end:
            out[-1].end = s.start
            if out[-1].end - out[-1].start < min_len:
                out.pop()
        out.append(s)
    return sorted(out + ignored, key=lambda s: (s.start, s.end))
