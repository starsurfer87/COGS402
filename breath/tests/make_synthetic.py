#!/usr/bin/env python3
"""
make_synthetic.py - generate a deterministic synthetic breathing recording.

Used by the golden-file safety net (run_golden.py). The recording is built to
exercise the detector's main paths: quiet inhales, louder exhales, short
pauses, a breath hold, a missed quiet inhale (which inverts the alternation
until a flip), and a stretch of breath-free silence at the start.

Usage:
    python make_synthetic.py [output.wav]      # default: data/synthetic.wav
"""

import os
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 16000
DURATION_S = 50.0
FLOOR_RMS = 0.0003      # background noise level (RMS)
INHALE_PEAK = 0.0010    # added RMS at the loudest point of an inhale
EXHALE_PEAK = 0.0030    # ... and of an exhale

# (kind, start_s, end_s). Everything else is background noise only.
# Intended story:
#   4-7.6    inhale, exhale
#   9.6-13.4 inhale, exhale             (normal 1 s pauses)
#   16-18    inhale, hold ~4 s, exhale 22-25   (hold_in)
#   28-31    exhale only: the inhale at ~26 is "missed", so labels go
#            backwards from here until a flip corrects them
#   33-35.5  inhale (labelled exhale by alternation)
#   37-40    exhale
#   42-44    inhale, then 47-50 exhale
SEGMENTS = [
    ("inhale", 4.0, 6.0), ("exhale", 6.6, 9.2),
    ("inhale", 10.2, 12.2), ("exhale", 12.8, 15.4),
    ("inhale", 16.4, 18.4), ("exhale", 22.6, 25.4),
    ("exhale", 28.0, 30.6),
    ("inhale", 33.0, 35.0), ("exhale", 36.0, 38.8),
    ("inhale", 40.4, 42.4), ("exhale", 43.2, 46.0),
]


def band_noise(n, rng, lo=80.0, hi=800.0):
    """Unit-variance noise limited to the breath band."""
    white = rng.standard_normal(n)
    sos = butter(4, [lo / (SR / 2), hi / (SR / 2)], btype="band", output="sos")
    x = sosfilt(sos, white)
    return x / x.std()


def build():
    rng = np.random.default_rng(402)
    n = int(DURATION_S * SR)
    t = np.arange(n) / SR
    env = np.full(n, FLOOR_RMS)
    for kind, a, b in SEGMENTS:
        peak = INHALE_PEAK if kind == "inhale" else EXHALE_PEAK
        m = (t >= a) & (t < b)
        env[m] += peak * np.sin(np.pi * (t[m] - a) / (b - a))
    x = band_noise(n, rng) * env
    return t, x.astype(np.float32)


# Ground truth for the story above (used to test the scoring pipeline end to
# end). Only the one deliberate breath hold is labelled; the other long
# silences are the "missed inhale" gaps and are left unlabelled.
HOLDS = [("hold_in", 18.4, 22.6)]


def write_labels(path):
    rows = [(a, b, kind) for kind, a, b in SEGMENTS] + [(a, b, kind) for kind, a, b in HOLDS]
    with open(path, "w") as f:
        for a, b, kind in sorted(rows):
            f.write(f"{a:.3f}\t{b:.3f}\t{kind}\n")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "data", "synthetic.wav")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    _, x = build()
    wavfile.write(out, SR, x)
    print(f"wrote {out}  ({len(x) / SR:.1f} s, {SR} Hz, float32)")
    labels = os.path.splitext(out)[0] + ".labels.txt"
    write_labels(labels)
    print(f"wrote {labels}")


if __name__ == "__main__":
    main()
