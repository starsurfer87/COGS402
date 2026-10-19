"""
synthetic_test.py
=================

Sanity check for exhale_detection.py using synthetic breathing audio, so the
pipeline can be tested without real recordings.

The synthetic signal imitates the paper's recording setup (phone ~2 cm from
the mouth):
    * exhales: loud, low-frequency noise bursts (air blowing on the mic),
    * inhales: quiet, higher-frequency hiss,
    * irregular breath timing (rate drifts, intervals jitter by +/-10 %),
    * steady background noise, and one cough as an "unusual breathing" event.

This is a crude stand-in for real breathing, useful for checking the code
runs and behaves sensibly. Real recordings will be harder.

Usage:
    python synthetic_test.py                # default 14 bpm
    python synthetic_test.py --rate 20 --seed 3
"""

import argparse

import numpy as np
from scipy import signal
from scipy.io import wavfile

from exhale_detection import detect_exhales, plot_result


def _shaped_noise(n, fs, band, rng):
    """Band-limited white noise."""
    sos = signal.butter(4, band, btype="band", fs=fs, output="sos")
    return signal.sosfilt(sos, rng.standard_normal(n))


def _burst(n):
    """Smooth rise and fall (Tukey window) for a breath sound."""
    return signal.windows.tukey(n, alpha=0.5)


def make_breathing(duration_s=90.0, fs=16000, rate_bpm=14.0, seed=0,
                   cough_at_s=40.0):
    """Return (audio, fs, true_exhales) with true_exhales as (start, end) s."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    x = 0.003 * _shaped_noise(n, fs, (50, 4000), rng)   # room noise

    truth = []
    t = rng.uniform(0.5, 2.0)
    while t < duration_s - 1:
        # Breathing rate drifts slowly and each breath jitters by +/-10 %.
        rate = rate_bpm * (1 + 0.08 * np.sin(2 * np.pi * t / 45))
        ibi = 60.0 / rate * rng.uniform(0.9, 1.1)
        inhale = 0.35 * ibi * rng.uniform(0.85, 1.15)
        pause = 0.08 * ibi
        exhale = 0.40 * ibi * rng.uniform(0.85, 1.15)

        # Inhale: quiet hiss, mostly above 1 kHz.
        i0, i1 = int(t * fs), int((t + inhale) * fs)
        if i1 < n:
            x[i0:i1] += 0.02 * _burst(i1 - i0) * \
                _shaped_noise(i1 - i0, fs, (800, 3500), rng)

        # Exhale: loud low-frequency "wind" on the microphone.
        e_start = t + inhale + pause
        e0, e1 = int(e_start * fs), int((e_start + exhale) * fs)
        if e1 < n:
            amp = 0.15 * rng.uniform(0.7, 1.3)     # breath-to-breath loudness
            x[e0:e1] += amp * _burst(e1 - e0) * \
                _shaped_noise(e1 - e0, fs, (60, 700), rng)
            # Ground truth = the louder middle of the burst (the Tukey ramps
            # are inaudible near their ends), like a human annotator would mark.
            truth.append((e_start + 0.08 * exhale, e_start + 0.92 * exhale))
        t += ibi

    if cough_at_s is not None:                       # one loud cough
        c0 = int(cough_at_s * fs)
        c1 = c0 + int(0.35 * fs)
        x[c0:c1] += 0.9 * _burst(c1 - c0) * \
            _shaped_noise(c1 - c0, fs, (100, 3000), rng)
    return x, fs, truth


def score(detected, truth, tol=0.5):
    """Match detected exhale starts to true starts within ``tol`` seconds."""
    used, hits, start_err = set(), 0, []
    for ts, _ in truth:
        best = None
        for j, (ds, _) in enumerate(detected):
            if j not in used and abs(ds - ts) <= tol:
                if best is None or abs(ds - ts) < abs(detected[best][0] - ts):
                    best = j
        if best is not None:
            used.add(best)
            hits += 1
            start_err.append(abs(detected[best][0] - ts))
    return hits, len(detected) - hits, len(truth) - hits, start_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=14.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", default="synthetic_result.png")
    ap.add_argument("--wav", default="synthetic_breathing.wav")
    args = ap.parse_args()

    x, fs, truth = make_breathing(rate_bpm=args.rate, seed=args.seed)
    wavfile.write(args.wav, fs, (x / np.abs(x).max() * 0.9).astype(np.float32))

    res = detect_exhales(x, fs)
    true_starts = np.array([s for s, _ in truth])
    true_rr = np.mean(60 / np.diff(true_starts)[1:-1])
    true_dur = np.mean([e - s for s, e in truth][1:-1])
    hits, false_pos, missed, err = score(res.exhales, truth)

    print(f"True rate      {true_rr:6.2f} bpm | estimated "
          f"{res.respiratory_rate_bpm:6.2f} bpm (initRR "
          f"{res.initial_rate_bpm:.2f})")
    print(f"True exhale    {true_dur:6.2f} s   | estimated "
          f"{res.exhale_duration_s:6.2f} s")
    print(f"Exhales: {len(truth)} true, {len(res.exhales)} detected, "
          f"{hits} matched, {false_pos} false, {missed} missed; "
          f"mean start error {np.mean(err):.2f} s")
    print(f"Unusual breathing flagged: {res.unusual_breathing}; "
          f"refinement iterations: {res.iterations}")
    plot_result(x, fs, res, args.plot, truth=truth)
    print(f"Saved {args.plot} and {args.wav}")


if __name__ == "__main__":
    main()
