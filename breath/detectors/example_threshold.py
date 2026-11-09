"""
example_threshold.py - the smallest useful detector, as a template.

It calls anything louder than a fixed level an "exhale" and everything else
silence. No inhales, no holds, no labelling: it exists to show the shape of a
detector (see README.md in this folder) and to give the comparison tools a
trivial baseline.

Copy this file to start a new detector.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass

import numpy as np

from core.model import EXHALE, NONE, Assertion, Frame


@dataclass
class ThresholdParams:
    # Parameters live in a dataclass so `--param key=value` can override them.
    sample_rate: int = 16000
    chunk_size: int = 256          # samples per process() call
    threshold: float = 0.0008      # smoothed RMS above this = breath sound
    smooth_chunks: int = 10        # moving-average length (~160 ms)
    frame_every: int = 3           # emit a diagnostic frame every N chunks


class ThresholdDetector:
    name = "threshold"

    def __init__(self, params: ThresholdParams | None = None):
        self.p = params or ThresholdParams()
        self.sample_rate = self.p.sample_rate     # required attributes
        self.chunk_size = self.p.chunk_size
        self._recent = collections.deque(maxlen=self.p.smooth_chunks)
        self._active = False
        self._n = 0

    def process(self, chunk: np.ndarray, now: float) -> list:
        """`chunk` is chunk_size samples; `now` is the audio time at its END."""
        p, out = self.p, []
        self._recent.append(float(np.sqrt(np.mean(chunk ** 2))))
        level = sum(self._recent) / len(self._recent)
        chunk_s = p.chunk_size / p.sample_rate

        if level > p.threshold and not self._active:
            self._active = True
            # The sound began somewhere in the last chunk: from = start of it.
            out.append(Assertion(emitted_at=now, frm=now - chunk_s,
                                 state=EXHALE, kind="start"))
        elif level <= p.threshold and self._active:
            self._active = False
            out.append(Assertion(emitted_at=now, frm=now - chunk_s,
                                 state=NONE, kind="end"))

        self._n += 1
        if self._n % p.frame_every == 0:          # optional diagnostics
            out.append(Frame(t=now, level=level / p.threshold, raw=level,
                             amplitude=level, active=self._active, speech=False,
                             on_thr=p.threshold, off_thr=p.threshold))
        return out

    def command(self, cmd: str, now: float) -> list:
        return []        # no user commands (sync / flip) supported
