#!/usr/bin/env python3
"""
plot.py - save a picture of what a detector reported against the true labels,
drawn over the recording's audio.

Rows, top to bottom (shared time axis):
  audio             the raw waveform (always shown, if the audio file is found)
  envelope          the detector's own envelope and on / off thresholds, drawn
                    from its logged `frame`s (only if the detector emitted any)
  true              ground-truth labels
  detected strict   what the detector was reporting at each moment
  detected final    its corrected belief after all revisions
Grey shading marks time that is not scored (the --exclude-start window and
ignore segments). Long recordings are split into pages of `window` seconds.

The audio path is read from the run log; pass --audio if the file has moved.

Usage (from the breath/ folder):
    python evaluation/plot.py --log data/logs/rec.energy.jsonl --labels rec.labels.txt
    python evaluation/plot.py --log a.jsonl --labels l.txt --window 20 --out-dir plots
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from annotations import load_labels                                         # noqa: E402
from evaluation.score import warmup_seconds                     # noqa: E402
from evaluation.runlog import read_log                                      # noqa: E402
from evaluation.timeline import (CODES, DT, corrected_timeline,             # noqa: E402
                                 n_frames, strict_timeline, truth_arrays)
from sources import load_audio, to_rate                                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PLOT_DIR = os.path.join(os.path.dirname(HERE), "data", "plots")
DEFAULT_WINDOW = 30.0
WAVE_BINS = 1400          # min/max columns drawn per page

# Same colours as the labeling tool (labeling/static/editor.css)
COLORS = {"inhale": "#3b82c4", "exhale": "#e08a1e", "hold_in": "#2a9d8f",
          "hold_out": "#8e5bc7"}


def load_plot_audio(log_path: str, audio_path: str | None = None):
    """(samples, sample_rate) for plotting, or None if the audio can't be found.
    Looks at `audio_path` first, then at the path stored in the run log."""
    meta = read_log(log_path)["meta"]
    path = audio_path or meta.get("audio")
    if not path or not os.path.exists(path):
        return None
    sr = int(meta.get("sample_rate") or 16000)
    data, file_sr = load_audio(path)
    return to_rate(data, file_sr, sr), sr


def _runs(mask: np.ndarray):
    """[(start_idx, end_idx)] of the True runs in a boolean array."""
    if not mask.any():
        return []
    edges = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]))


def _draw_band(ax, arr, t0, t1, dt):
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    for name, code in CODES.items():
        if name == "none":
            continue
        for s, e in _runs(arr == code):
            a, b = s * dt, e * dt
            if b < t0 or a > t1:
                continue
            ax.broken_barh([(a, b - a)], (0.1, 0.8), facecolors=COLORS[name],
                           edgecolors="none")


def _draw_wave(ax, audio, sr, t0, t1, peak):
    """Min/max waveform of audio[t0:t1], one column per ~pixel."""
    seg = audio[int(t0 * sr):int(t1 * sr)]
    if len(seg) == 0:
        return
    bins = min(WAVE_BINS, len(seg))
    edges = np.linspace(0, len(seg), bins + 1).astype(int)
    lo = np.array([seg[a:b].min() for a, b in zip(edges[:-1], edges[1:])])
    hi = np.array([seg[a:b].max() for a, b in zip(edges[:-1], edges[1:])])
    x = t0 + (edges[:-1] + edges[1:]) / 2 / sr
    ax.fill_between(x, lo, hi, color="#555", lw=0)
    ax.axhline(0, color="#bbb", lw=0.5)
    ax.set_ylim(-peak, peak)


def plot_run(log_path: str, labels_path: str, out_path: str,
             exclude_start: float | None = None, window: float | None = DEFAULT_WINDOW,
             audio=None, audio_path: str | None = None, gain: float = 1.0,
             dt: float = DT) -> list[str]:
    """Write the plot page(s) and return their paths.

    audio: optional (samples, sample_rate) already loaded, to avoid decoding
    the file again; otherwise it is loaded from audio_path or the run log.
    gain: zooms the waveform in (2 = half the range) to see quiet breaths.
    Frames are optional: the envelope row appears only if the log has them.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    log = read_log(log_path)
    if exclude_start is None:
        exclude_start = warmup_seconds(log["meta"])
    duration = log["duration_s"]
    n = n_frames(duration, dt)
    truth, ignore = truth_arrays(load_labels(labels_path, duration), n, dt)
    strict = strict_timeline(log["assertions"], n, dt)
    final = corrected_timeline(log["assertions"], n, dt)
    unscored = ((np.arange(n) + 0.5) * dt < exclude_start) | ignore

    if audio is None:
        audio = load_plot_audio(log_path, audio_path)
    wave, sr = audio if audio is not None else (None, None)
    peak = (float(np.abs(wave).max()) if wave is not None and len(wave) else 0.0) or 1.0
    peak = peak * 1.05 / max(gain, 1e-6)

    frames = log["frames"]
    ft = np.array([f["t"] for f in frames], dtype=float)
    env = np.array([f["amplitude"] for f in frames], dtype=float)

    def series(key):
        v = np.array([np.nan if f.get(key) is None else f[key] for f in frames], dtype=float)
        return v if len(v) and not np.isnan(v).all() else None
    on_thr, off_thr = (series("on_thr"), series("off_thr")) if frames else (None, None)

    rows = []                                     # (kind, height ratio)
    if wave is not None:
        rows.append(("audio", 2))
    if frames:
        rows.append(("envelope", 2))
    rows += [("true", 0.6), ("strict", 0.6), ("final", 0.6)]
    bands = {"true": truth, "strict": strict, "final": final}

    span = window if window and window > 0 else duration
    pages = max(1, int(np.ceil(duration / span - 1e-9)))
    base, ext = os.path.splitext(out_path)
    ext = ext or ".png"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    name = log["meta"].get("detector", "?")
    paths = []
    for page in range(pages):
        t0, t1 = page * span, min(duration, (page + 1) * span)
        fig, axes = plt.subplots(len(rows), 1, sharex=True, squeeze=False,
                                 figsize=(14, 2.2 + 1.2 * sum(h for _, h in rows)),
                                 gridspec_kw={"height_ratios": [h for _, h in rows]})
        axes = axes[:, 0]
        for ax, (kind, _) in zip(axes, rows):
            if kind == "audio":
                _draw_wave(ax, wave, sr, t0, t1, peak)
                ax.set_ylabel("audio")
            elif kind == "envelope":
                sel = (ft >= t0 - 1) & (ft <= t1 + 1)
                ax.plot(ft[sel], env[sel], color="#222", lw=1.1, label="envelope")
                if on_thr is not None:
                    ax.plot(ft[sel], on_thr[sel], color="#c4202f", lw=0.8, ls="--",
                            label="on threshold")
                if off_thr is not None and not np.array_equal(off_thr, on_thr, equal_nan=True):
                    ax.plot(ft[sel], off_thr[sel], color="#888", lw=0.8, ls=":",
                            label="off threshold")
                ax.set_ylabel("envelope")
                ax.set_ylim(bottom=0)
                ax.legend(loc="upper right", fontsize=8, ncol=3, frameon=False)
            else:
                _draw_band(ax, bands[kind], t0, t1, dt)
                ax.set_ylabel(kind, rotation=0, ha="right", va="center", fontsize=9)
            for s, e in _runs(unscored):
                if e * dt >= t0 and s * dt <= t1:
                    ax.axvspan(s * dt, e * dt, color="#888", alpha=0.18, lw=0)
        axes[0].set_title(f"{name}  |  {os.path.basename(labels_path)}  |  "
                          f"{t0:.0f}-{t1:.0f} s of {duration:.0f} s", fontsize=10)
        axes[-1].set_xlim(t0, t1)
        axes[-1].set_xlabel("time (s)")
        handles = [Patch(color=c, label=l) for l, c in COLORS.items()]
        handles.append(Patch(color="#888", alpha=0.3, label="not scored"))
        fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.05, 1, 1))

        path = out_path if pages == 1 else f"{base}_p{page + 1:02d}{ext}"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", action="append", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--audio", help="recording to draw (default: the path stored in the log)")
    ap.add_argument("--exclude-start", type=float, metavar="SECONDS",
                    help="default: the detector's warm-up time")
    ap.add_argument("--window", type=float, default=DEFAULT_WINDOW, metavar="SECONDS",
                    help="seconds per page (0 = one page for the whole recording)")
    ap.add_argument("--gain", type=float, default=1.0,
                    help="zoom the waveform vertically (default 1 = full range)")
    ap.add_argument("--out-dir", default=DEFAULT_PLOT_DIR)
    args = ap.parse_args()
    for log in args.log:
        out = os.path.join(args.out_dir,
                           os.path.splitext(os.path.basename(log))[0] + ".png")
        audio = load_plot_audio(log, args.audio)
        if audio is None:
            print(f"[plot] {os.path.basename(log)}: audio file not found - "
                  f"drawing without the waveform (use --audio)", file=sys.stderr)
        for p in plot_run(log, args.labels, out, args.exclude_start, args.window,
                          audio=audio, gain=args.gain):
            print(f"[plot] wrote {p}")


if __name__ == "__main__":
    main()
