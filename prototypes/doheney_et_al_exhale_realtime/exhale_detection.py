"""
exhale_detection.py
===================

Offline prototype of the exhale-detection and respiratory-rate algorithm from:

    Doheny E.P. et al., "Estimation of respiratory rate and exhale duration
    using audio signals recorded by smartphone microphones",
    Biomedical Signal Processing and Control 80 (2023) 104318.

This is a faithful re-implementation of Sections 2.3.1-2.3.3 of the paper
(pre-processing, initial respiratory-rate estimate, exhale detection and
refinement). It works on a complete recording, exactly as the paper does; it
is *not* real-time. It is intended as a reference baseline to compare a later
real-time version against.

NOT included:
    * The signal-quality classifier (Section 2.3.4). It needs labelled
      "acceptable"/"unacceptable" training recordings, which the paper does not
      publish.
    * Inhale detection. The paper never detects inhales.

Where the paper is ambiguous or relies on information we don't have, the
choice made here is marked in the code with "DEVIATION" or "ASSUMPTION".

Recording protocol assumed by the paper
---------------------------------------
Phone held horizontally, microphone ~2 cm from mouth/nose, seated at rest in a
quiet room, ~90 s of natural breathing.

Usage
-----
Command line:

    python exhale_detection.py recording.wav
    python exhale_detection.py recording.m4a --plot result.png --mains 60

As a library:

    from exhale_detection import load_audio, detect_exhales
    x, fs = load_audio("recording.wav")
    result = detect_exhales(x, fs)
    print(result.respiratory_rate_bpm, result.exhale_duration_s)
    for start, end in result.exhales:
        print(f"exhale {start:.2f}-{end:.2f} s")

Dependencies: numpy, scipy (matplotlib only for --plot; ffmpeg only for
non-WAV input such as .m4a from iPhone Voice Memos).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from dataclasses import dataclass, field

import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.ndimage import median_filter


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class Params:
    """All tunable constants, with the values given in the paper.

    Fractions of ``initIBI`` (the initial inter-breath interval, in seconds)
    make the refinement rules scale with the person's breathing rate.
    """

    # --- 2.3.1 Pre-processing ---
    audio_lowpass_hz: float = 1000.0     # 90 % of breath-audio power is < 1 kHz
    filter_order: int = 8                # all Butterworth filters are 8th order
    mains_hz: float = 50.0               # Ireland. Use 60.0 in North America.
    mains_power_fraction: float = 0.20   # notch only if mains > 20 % of power
    crop_duration_s: float = 60.0        # analysis window for the initial rate
    rate_env_lowpass_hz: float = 1.0     # "respiration envelope" cut-off

    # --- 2.3.2 Initial respiratory-rate estimate ---
    rms_window_s: float = 2.0            # unusual-breathing detector window
    unusual_peak_ratio: float = 2.0      # max peak > 2x median peak => unusual
    welch_window_s: float = 60.0         # default Hamming window length
    welch_window_unusual_s: float = 30.0 # window used if unusual breathing
    # ASSUMPTION: the paper doesn't say how many harmonics. Because the
    # envelope is low-passed at 1 Hz, harmonic k of the breathing rate is
    # filtered out once k * rate > 1 Hz. With 3 harmonics, rates above
    # ~20 bpm lose their 3rd harmonic and the estimate falls to half the true
    # rate (seen in testing at 26 bpm). 2 harmonics stays valid to ~30 bpm,
    # which covers the paper's data.
    hps_harmonics: int = 2
    min_fundamental_hz: float = 0.09     # = 5.4 bpm minimum
    max_fundamental_hz: float = 1.0      # ASSUMPTION: 60 bpm upper search limit
    peak_fraction_of_max: float = 0.80   # first peak >= 80 % of the max

    # --- 2.3.3 Exhale detection ---
    exhale_env_lowpass_hz: float = 5.0   # envelope used for exhale detection
    median_window_s: float = 0.5         # smoothing of that envelope
    otsu_window_frac: float = 0.75       # window = 75 % of initIBI
    otsu_overlap: float = 0.75           # 75 % overlap between windows
    otsu_bins: int = 256                 # histogram bins for Otsu

    # --- 2.3.3 Exhale refinement (Fig. 2b) ---
    merge_ibi_frac: float = 0.5          # IBI < 0.5*initIBI  -> merge exhales
    missed_ibi_frac: float = 1.5         # IBI > 1.5*initIBI  -> look for missed
    min_exhale_s: float = 0.2            # exhale shorter than this -> remove
    v1_max_exhale_frac: float = 0.6      # exDur > 0.6*initIBI -> too long
    v2_min_gap_frac: float = 0.4         # gap < 0.4*initIBI  -> remove shorter
    max_iterations: int = 10

    # Internal processing rate for the envelopes (Hz). The envelopes are
    # band-limited to <= 5 Hz, so 100 Hz loses nothing and makes every later
    # step ~500x cheaper than working at 48 kHz.
    env_fs: float = 100.0


@dataclass
class Result:
    """Output of :func:`detect_exhales`.

    Times are in seconds from the start of the recording.
    """

    exhales: list[tuple[float, float]]   # (start, end) of each detected exhale
    initial_rate_bpm: float              # initRR, from the spectrum
    respiratory_rate_bpm: float          # RR_final, eq. (7)
    exhale_duration_s: float             # exDur_final, eq. (5)
    unusual_breathing: bool              # cough/sigh/yawn detected (2.3.2)
    iterations: int                      # refinement iterations used
    # Arrays kept for plotting and debugging:
    env_fs: float = 0.0
    envelope: np.ndarray = field(default_factory=lambda: np.zeros(0))
    threshold: np.ndarray = field(default_factory=lambda: np.zeros(0))
    hps_freqs: np.ndarray = field(default_factory=lambda: np.zeros(0))
    hps: np.ndarray = field(default_factory=lambda: np.zeros(0))


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------

def load_audio(path: str) -> tuple[np.ndarray, float]:
    """Load an audio file as a mono float array in [-1, 1].

    WAV is read with scipy. Anything else (m4a, mp3, aac, ogg, 3gpp ...,
    i.e. the formats phones produce) is decoded with ffmpeg if installed.

    Stereo is averaged to mono, as in Section 2.3.1.
    """
    if path.lower().endswith(".wav"):
        fs, x = wavfile.read(path)
        if np.issubdtype(x.dtype, np.integer):
            x = x.astype(np.float64) / np.iinfo(x.dtype).max
        else:
            x = x.astype(np.float64)
    else:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("Non-WAV input needs ffmpeg installed.")
        # Ask ffmpeg for the file's native sample rate, keep channels as-is,
        # and output raw 32-bit float samples.
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate,channels",
             "-of", "csv=p=0", path],
            capture_output=True, text=True, check=True)
        fs_str, ch_str = probe.stdout.strip().split(",")[:2]
        fs, channels = int(fs_str), int(ch_str)
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-"],
            capture_output=True, check=True).stdout
        x = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
        if channels > 1:
            x = x.reshape(-1, channels)

    if x.ndim == 2:            # stereo -> mono by averaging channels
        x = x.mean(axis=1)
    return x, float(fs)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _lowpass_zero_phase(x: np.ndarray, fs: float, cutoff: float,
                        order: int) -> np.ndarray:
    """Zero-phase Butterworth low-pass (forward + backward filtering).

    Zero-phase means no time delay, but it needs the *whole* signal, which is
    one reason the paper's method is offline. Second-order sections are used
    because an 8th-order filter with a cut-off of 1 Hz at 48 kHz is
    numerically unstable in the plain (b, a) form.
    """
    sos = signal.butter(order, cutoff, btype="low", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def _envelope(x: np.ndarray, fs: float, cutoff: float, order: int,
              env_fs: float) -> np.ndarray:
    """Full-wave rectify, low-pass, then resample to ``env_fs``.

    Rectifying (|x|) turns the breath noise into a positive signal whose
    slow variations follow the loudness of the breath; the low-pass removes
    the fast fluctuations and leaves the loudness contour ("envelope").
    """
    env = _lowpass_zero_phase(np.abs(x), fs, cutoff, order)
    step = fs / env_fs
    idx = np.arange(0, len(env), step).astype(int)
    return np.maximum(env[idx], 0.0)   # ripple can dip slightly below zero


def _segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end) index pairs of contiguous True runs in ``mask``.

    ``end`` is exclusive.
    """
    padded = np.concatenate([[False], mask, [False]]).astype(int)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts, ends))


def _otsu_threshold(values: np.ndarray, bins: int) -> float:
    """Otsu's method: the threshold that best separates two classes.

    Builds a histogram of the values and picks the cut that maximises the
    between-class variance, i.e. it splits the samples into a "quiet" group
    and a "loud" group as cleanly as possible. No tuning needed, which is
    why the paper uses it to adapt to each recording's loudness.
    """
    hist, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    p = hist.astype(float) / max(hist.sum(), 1)
    w0 = np.cumsum(p)                      # weight of the "quiet" class
    w1 = 1.0 - w0                          # weight of the "loud" class
    mu = np.cumsum(p * centres)            # cumulative mean
    mu_total = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu_total * w0 - mu) ** 2 / (w0 * w1)
    between[~np.isfinite(between)] = 0.0
    return float(centres[np.argmax(between)])


# ---------------------------------------------------------------------------
# Step 1 - Pre-processing (Section 2.3.1)
# ---------------------------------------------------------------------------

def preprocess(x: np.ndarray, fs: float, p: Params) -> np.ndarray:
    """Low-pass at 1 kHz and, if needed, notch out mains hum.

    The paper notches 50 Hz only when it carries more than 20 % of the signal
    power (e.g. a phone recorded while charging).
    """
    x = x - np.mean(x)                                  # remove DC offset
    x = _lowpass_zero_phase(x, fs, p.audio_lowpass_hz, p.filter_order)

    f, pxx = signal.welch(x, fs=fs, nperseg=int(fs))    # 1 Hz resolution
    band = (f >= p.mains_hz - 1) & (f <= p.mains_hz + 1)
    if pxx[band].sum() > p.mains_power_fraction * pxx.sum():
        b, a = signal.iirnotch(p.mains_hz, Q=30, fs=fs)
        x = signal.filtfilt(b, a, x)
    return x


# ---------------------------------------------------------------------------
# Step 2 - Initial respiratory-rate estimate (Section 2.3.2)
# ---------------------------------------------------------------------------

def _crop_middle(x: np.ndarray, fs: float, duration_s: float) -> np.ndarray:
    """Keep ``duration_s`` seconds centred on the middle of the recording.

    DEVIATION: the paper then nudges the crop edges to fall between exhales
    using the researchers' manual annotations. We have no annotations, so
    the plain centred window is used. This only affects the initial rate
    estimate, and only slightly.
    """
    n = int(duration_s * fs)
    if len(x) <= n:
        return x
    start = (len(x) - n) // 2
    return x[start:start + n]


def _suppress_unusual_breaths(env: np.ndarray, fs: float,
                              p: Params) -> tuple[np.ndarray, bool]:
    """Scale down coughs, sighs and yawns so they don't dominate the spectrum.

    A 2 s moving RMS (50 % overlap) measures loudness per window. If the
    loudest window is more than twice the median window, that window is
    scaled down to the median level. Repeated until no window exceeds 2x.
    """
    env = env.copy()
    win = int(p.rms_window_s * fs)
    hop = win // 2
    starts = np.arange(0, max(len(env) - win, 0) + 1, hop)
    unusual = False

    for _ in range(len(starts)):           # each pass fixes one window
        rms = np.array([np.sqrt(np.mean(env[s:s + win] ** 2))
                        for s in starts])
        peaks, _ = signal.find_peaks(np.concatenate([[0], rms, [0]]))
        peaks -= 1                          # undo the padding offset
        if len(peaks) < 2:
            break
        peak_vals = rms[peaks]
        median_peak = np.median(peak_vals)
        i_max = peaks[np.argmax(peak_vals)]
        if rms[i_max] <= p.unusual_peak_ratio * median_peak:
            break
        unusual = True
        s = starts[i_max]
        env[s:s + win] *= median_peak / rms[i_max]
    return env, unusual


def _harmonic_product_spectrum(pxx: np.ndarray, n_harmonics: int) -> np.ndarray:
    """Multiply the spectrum by down-sampled copies of itself.

    Breathing is periodic but not sinusoidal, so its spectrum has peaks at
    the breathing rate f0 and at 2*f0, 3*f0 ... Compressing the spectrum by
    2, 3 ... lines all those harmonics up on f0, so the product is large at
    the true breathing rate and small elsewhere. This stops a strong 2nd
    harmonic from being mistaken for the breathing rate.
    """
    n = len(pxx) // n_harmonics
    hps = pxx[:n].copy()
    for h in range(2, n_harmonics + 1):
        hps *= pxx[::h][:n]
    return hps


def initial_rate(x: np.ndarray, fs: float, p: Params):
    """Estimate initRR (bpm) from the dominant period of the envelope.

    Returns (initRR_bpm, unusual_flag, hps_freqs, hps).
    """
    cropped = _crop_middle(x, fs, p.crop_duration_s)
    env = _envelope(cropped, fs, p.rate_env_lowpass_hz, p.filter_order,
                    p.env_fs)
    return rate_from_envelope(env, p)


def rate_from_envelope(env: np.ndarray, p: Params):
    """Estimate initRR from a 1 Hz respiration envelope sampled at p.env_fs.

    Split out from :func:`initial_rate` so the real-time detector can run the
    same estimate on a rolling buffer of recent envelope.

    Returns (initRR_bpm, unusual_flag, hps_freqs, hps).
    """
    env, unusual = _suppress_unusual_breaths(env, p.env_fs, p)

    # Welch power spectrum with a Hamming window (60 s, or 30 s when unusual
    # breathing was found) and 50 % overlap.
    win_s = p.welch_window_unusual_s if unusual else p.welch_window_s
    nperseg = min(int(win_s * p.env_fs), len(env))
    # DEVIATION: zero-padding (nfft) gives a finer frequency grid. A 60 s
    # window alone has 1/60 Hz = 1 bpm resolution, too coarse to produce the
    # paper's example value of 0.1825 Hz, so they presumably padded too.
    nfft = max(2 ** 16, nperseg)
    f, pxx = signal.welch(env - env.mean(), fs=p.env_fs, window="hamming",
                          nperseg=nperseg, noverlap=nperseg // 2, nfft=nfft)

    hps = _harmonic_product_spectrum(pxx, p.hps_harmonics)
    f_hps = f[:len(hps)]

    # Fundamental = first peak above 0.09 Hz whose height is >= 80 % of the
    # maximum. Taking the *first* such peak, not the highest, again guards
    # against picking a harmonic.
    search = (f_hps >= p.min_fundamental_hz) & (f_hps <= p.max_fundamental_hz)
    seg = hps[search]
    peaks, _ = signal.find_peaks(seg)
    if len(peaks) == 0:
        f0 = f_hps[search][np.argmax(seg)]
    else:
        good = peaks[seg[peaks] >= p.peak_fraction_of_max * seg[peaks].max()]
        f0 = f_hps[search][good[0]]
    return 60.0 * f0, unusual, f_hps, hps


# ---------------------------------------------------------------------------
# Step 3 - Exhale detection with an adaptive threshold (Section 2.3.3)
# ---------------------------------------------------------------------------

def adaptive_threshold(env: np.ndarray, fs: float, init_ibi_s: float,
                       p: Params) -> np.ndarray:
    """Per-sample Otsu threshold from overlapping windows, both directions.

    Windows are 75 % of initIBI long with 75 % overlap. Because the gap
    between exhales is normally shorter than 75 % of a breath, almost every
    window contains part of an exhale, so Otsu always has a loud and a quiet
    group to separate. Each sample's threshold is the mean of the thresholds
    of all windows covering it.

    The pass is run once with windows anchored at the start and once
    anchored at the end; the two results are averaged (the paper's "both
    directions").

    ASSUMPTION: the paper doesn't say how window thresholds are combined
    into a per-sample value; averaging overlapping windows is used here.
    """
    n = len(env)
    win = max(int(p.otsu_window_frac * init_ibi_s * fs), 2)
    hop = max(int(win * (1 - p.otsu_overlap)), 1)

    def one_pass(anchor_at_end: bool) -> np.ndarray:
        acc = np.zeros(n)
        cnt = np.zeros(n)
        starts = list(range(0, max(n - win, 0) + 1, hop))
        if anchor_at_end:
            starts = [n - win - s for s in starts if n - win - s >= 0]
        # Make sure the far edge is covered as well.
        edge = 0 if anchor_at_end else max(n - win, 0)
        if edge not in starts:
            starts.append(edge)
        for s in starts:
            thr = _otsu_threshold(env[s:s + win], p.otsu_bins)
            acc[s:s + win] += thr
            cnt[s:s + win] += 1
        return acc / np.maximum(cnt, 1)

    return 0.5 * (one_pass(False) + one_pass(True))


# ---------------------------------------------------------------------------
# Step 4 - Exhale refinement (Section 2.3.3, Fig. 2b)
# ---------------------------------------------------------------------------

def refine_exhales(env: np.ndarray, thr: np.ndarray, fs: float,
                   init_ibi_s: float, p: Params):
    """Apply the physiological rules of Fig. 2b until none fire (max 10 rounds).

    Each rule doesn't delete or add exhales directly. It edits the threshold
    in a local region and the exhales are re-detected from the new
    threshold. Rules are applied in the order of the flowchart, re-detecting
    after each rule that changed something.

    Returns (list of (start_idx, end_idx), final threshold, iterations).
    """
    thr = thr.copy()
    ibi = init_ibi_s * fs                     # expected breath length, samples
    lowered = np.zeros(len(env), dtype=bool)  # regions already halved

    def detect():
        return _segments(env > thr)

    exhales = detect()
    iteration = 0
    for iteration in range(1, p.max_iterations + 1):
        changed_any = False

        # Rule 1 - two exhale starts closer than 0.5*initIBI: they are one
        # exhale split by a dip. Fill the gap by setting the threshold to
        # 99 % of the envelope there, so the envelope is above it.
        changed = False
        for (s0, e0), (s1, _) in zip(exhales, exhales[1:]):
            if s1 - s0 < p.merge_ibi_frac * ibi:
                thr[e0:s1] = 0.99 * env[e0:s1]
                changed = True
        if changed:
            exhales, changed_any = detect(), True

        # Rule 2 - two exhale starts further apart than 1.5*initIBI: an
        # exhale was probably missed. Halve the threshold in the gap.
        # ASSUMPTION: each gap is halved only once. Repeating it every
        # iteration would eventually detect background noise in a genuine
        # pause; the paper doesn't say how this is handled.
        changed = False
        for (s0, e0), (s1, _) in zip(exhales, exhales[1:]):
            if s1 - s0 > p.missed_ibi_frac * ibi and not lowered[e0:s1].any():
                thr[e0:s1] *= 0.5
                lowered[e0:s1] = True
                changed = True
        if changed:
            exhales, changed_any = detect(), True

        # Rule 3 - exhale shorter than 0.2 s: noise blip. Remove it by
        # setting the threshold 1 % above the envelope there.
        changed = False
        for s, e in exhales:
            if e - s < p.min_exhale_s * fs:
                thr[s:e] = 1.01 * env[s:e]
                changed = True
        if changed:
            exhales, changed_any = detect(), True

        # Rule 4 - exhale longer than v1 = 0.6*initIBI: physiologically too
        # long, probably two exhales joined or noise attached. Raise the
        # threshold by 50 % over it.
        # ASSUMPTION: the paper raises it "during the corresponding IBI";
        # here it is raised over the exhale itself.
        changed = False
        for s, e in exhales:
            if e - s > p.v1_max_exhale_frac * ibi:
                thr[s:e] *= 1.5
                changed = True
        if changed:
            exhales, changed_any = detect(), True

        # Rule 5 - gap between the end of one exhale and the start of the
        # next shorter than v2 = 0.4*initIBI: one of them is spurious.
        # Remove the shorter one.
        # NOTE: the text says v2 = 40 % of initIBI; Fig. 2b shows 0.1. The
        # text value is used; change Params.v2_min_gap_frac to try 0.1.
        changed = False
        for (s0, e0), (s1, e1) in zip(exhales, exhales[1:]):
            if s1 - e0 < p.v2_min_gap_frac * ibi:
                s, e = (s0, e0) if (e0 - s0) < (e1 - s1) else (s1, e1)
                thr[s:e] = 1.01 * env[s:e]
                changed = True
        if changed:
            exhales, changed_any = detect(), True

        if not changed_any:
            break
    return exhales, thr, iteration


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def detect_exhales(x: np.ndarray, fs: float,
                   params: Params | None = None) -> Result:
    """Run the full pipeline on a mono recording ``x`` sampled at ``fs`` Hz."""
    p = params or Params()

    # 1. Pre-processing
    x = preprocess(x, fs, p)

    # 2. Initial respiratory rate from the spectrum of the 1 Hz envelope
    init_rr, unusual, f_hps, hps = initial_rate(x, fs, p)
    init_ibi = 60.0 / init_rr                      # eq. (2), in seconds

    # 3. Exhale envelope of the *whole* recording: 5 Hz low-pass, then a
    #    0.5 s moving median to remove brief spikes without blurring edges.
    env = _envelope(x, fs, p.exhale_env_lowpass_hz, p.filter_order, p.env_fs)
    env = median_filter(env, size=int(p.median_window_s * p.env_fs) | 1,
                        mode="nearest")

    # 4. Adaptive threshold, initial detection and rule-based refinement
    thr = adaptive_threshold(env, p.env_fs, init_ibi, p)
    segs, thr, iters = refine_exhales(env, thr, p.env_fs, init_ibi, p)
    exhales = [(s / p.env_fs, e / p.env_fs) for s, e in segs]

    # 5. Final measures. The first and last exhales are excluded because
    #    they may be cut off by the start/end of the recording.
    durations = np.array([e - s for s, e in exhales])
    starts = np.array([s for s, _ in exhales])
    if len(exhales) >= 3:
        ex_dur = float(durations[1:-1].mean())                 # eq. (5)
        ibis = np.diff(starts)                                 # eq. (3)
        inst_rr = 60.0 / ibis[:-1]                             # eq. (6)
        rr = float(inst_rr.mean())                             # eq. (7)
    else:
        ex_dur, rr = float("nan"), float("nan")

    return Result(exhales=exhales, initial_rate_bpm=float(init_rr),
                  respiratory_rate_bpm=rr, exhale_duration_s=ex_dur,
                  unusual_breathing=unusual, iterations=iters,
                  env_fs=p.env_fs, envelope=env, threshold=thr,
                  hps_freqs=f_hps, hps=hps)


def plot_result(x: np.ndarray, fs: float, result: Result, path: str,
                truth: list[tuple[float, float]] | None = None) -> None:
    """Save a figure like the paper's Fig. 3: audio, spectrum, envelope."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 1, figsize=(12, 9))
    t = np.arange(len(x)) / fs
    ax[0].plot(t, x, lw=0.3, color="0.3")
    ax[0].set_title("Raw audio")
    ax[0].set_xlabel("Time (s)")

    mask = result.hps_freqs <= 1.0
    ax[1].plot(result.hps_freqs[mask], result.hps[mask])
    f0 = result.initial_rate_bpm / 60
    ax[1].axvline(f0, color="tab:orange", ls="--",
                  label=f"initRR = {result.initial_rate_bpm:.1f} bpm")
    ax[1].set_title("Harmonic product spectrum of the respiration envelope")
    ax[1].set_xlabel("Frequency (Hz)")
    ax[1].legend()

    te = np.arange(len(result.envelope)) / result.env_fs
    top = result.envelope.max()
    ax[2].plot(te, result.envelope, color="tab:green", lw=1, label="Envelope")
    ax[2].plot(te, result.threshold, color="tab:orange", lw=1,
               label="Adaptive threshold")
    for i, (s, e) in enumerate(result.exhales):
        ax[2].axvspan(s, e, color="tab:green", alpha=0.15,
                      label="Detected exhale" if i == 0 else None)
    if truth:
        for i, (s, e) in enumerate(truth):
            ax[2].plot([s, e], [1.08 * top] * 2, color="tab:blue", lw=3,
                       label="True exhale" if i == 0 else None)
    ax[2].set_ylim(0, 1.15 * top)
    ax[2].set_title(f"Exhale detection — RR = {result.respiratory_rate_bpm:.2f}"
                    f" bpm, mean exhale = {result.exhale_duration_s:.2f} s")
    ax[2].set_xlabel("Time (s)")
    ax[2].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("audio", help="Recording (wav, or m4a/mp3/... via ffmpeg)")
    ap.add_argument("--plot", help="Save a diagnostic figure to this path")
    ap.add_argument("--mains", type=float, default=50.0,
                    help="Mains frequency to notch if present (50 or 60)")
    args = ap.parse_args()

    x, fs = load_audio(args.audio)
    result = detect_exhales(x, fs, Params(mains_hz=args.mains))

    print(f"Initial rate (spectrum): {result.initial_rate_bpm:6.2f} bpm")
    print(f"Respiratory rate:        {result.respiratory_rate_bpm:6.2f} bpm")
    print(f"Mean exhale duration:    {result.exhale_duration_s:6.2f} s")
    print(f"Unusual breathing:       {result.unusual_breathing}")
    print(f"Refinement iterations:   {result.iterations}")
    print(f"Exhales detected:        {len(result.exhales)}")
    for s, e in result.exhales:
        print(f"  {s:7.2f} - {e:7.2f} s  ({e - s:.2f} s)")
    if args.plot:
        plot_result(x, fs, result, args.plot)
        print(f"Figure saved to {args.plot}")


if __name__ == "__main__":
    main()
