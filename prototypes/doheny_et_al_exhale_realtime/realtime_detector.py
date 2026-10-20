"""
realtime_detector.py
====================

Real-time version of the exhale detector in ``exhale_detection.py``, with a
live matplotlib display and microphone input via ``sounddevice``.

The offline prototype follows Doheny et al. (2023) exactly but needs the whole
recording. This module rebuilds the same pipeline so that every step only uses
audio that has already arrived:

    offline (paper)                         real-time (this file)
    ---------------------------------------------------------------------------
    zero-phase filters on whole recording   causal filters that keep state
                                            between audio blocks
    initRR from the central 60 s            initRR re-estimated every 5 s from
                                            the last 10-60 s (same method)
    Otsu threshold, forward + backward      Otsu on trailing windows only
    0.5 s centred median smoothing          0.5 s trailing median
    5 refinement rules, re-run up to 10x    the same 5 rules as an online state
                                            machine; exhales are reported as
                                            "provisional", then later
                                            "confirmed" or "retracted"

Event timing
------------
* An exhale START is reported about 0.55 s after it begins: ~0.35 s of
  filter/smoothing delay plus the paper's 0.2 s minimum exhale length.
* An exhale END is reported about 0.35 s after it ends.
* CONFIRMATION comes later (typically 1-2 s after the end), once the
  paper's merge and minimum-gap rules can no longer change the decision.

For the first 10 s there is no breathing-rate estimate yet, so only the
0.2 s minimum-duration rule is applied (see ``RealtimeExhaleDetector._frac``).

Reported times are corrected for the filter delay, so they refer to when the
exhale actually happened, not when it was detected.

Usage
-----
    python realtime_detector.py                      # live microphone
    python realtime_detector.py --list-devices       # show audio inputs
    python realtime_detector.py --device 2 --save-recording session.wav
    python realtime_detector.py --save-plot session.png   # plot at the end
    python realtime_detector.py --file rec.wav       # replay a file live
    python realtime_detector.py --file rec.wav --headless   # fast, no plot

Requirements: numpy, scipy, matplotlib, sounddevice (microphone mode only;
it needs the PortAudio library, which pip installs automatically on Windows
and macOS; on Linux install it with e.g. ``sudo apt install libportaudio2``).
"""

from __future__ import annotations

import argparse
import copy
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import signal
from scipy.io import wavfile

from exhale_detection import Params, _otsu_threshold, load_audio, \
    rate_from_envelope


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class RTParams:
    """Real-time settings. The paper's constants live in ``base``."""

    base: Params = field(default_factory=Params)

    # Envelope stream rate. Audio is reduced to one value per ~10 ms frame.
    env_rate_hz: float = 100.0

    # DEVIATION: the offline code subtracts the recording's mean (DC offset).
    # A stream has no known mean, so a gentle 20 Hz high-pass does the job.
    highpass_hz: float = 20.0

    # DEVIATION: the paper uses an 8th-order 5 Hz low-pass (zero delay when
    # run forward and backward). Run causally, an 8th-order filter delays the
    # envelope by ~0.16 s; 4th order halves that with little difference in
    # smoothness.
    exhale_env_order: int = 4

    # initRR estimation on a rolling buffer
    default_rate_bpm: float = 15.0    # used until the first estimate
    rate_min_buffer_s: float = 10.0   # first estimate after this much audio
    warmup_timing_rules: bool = False # apply rules 1,2,4,5 before 1st estimate
    rate_update_s: float = 5.0        # then re-estimate this often
    rate_history: int = 3             # report median of last 3 estimates

    # DEVIATION: a floor under the adaptive threshold at 25 % of the typical
    # exhale peak (median of the last 5 confirmed exhales). Offline, the
    # refinement rules clean up noise detected during long pauses; online,
    # those detections would already have been reported, so this stops them
    # happening in the first place. Set to 0 to disable.
    peak_floor_frac: float = 0.25
    peak_history: int = 5

    mains_check_s: float = 5.0        # how often to check for mains hum
    stats_window_s: float = 60.0      # rate/duration averaged over this
    history_s: float = 120.0          # envelope history kept for display
    # Keep the envelope and threshold for the whole session (needed for
    # --save-plot). Roughly 35 MB per hour, so off unless asked for.
    keep_full_history: bool = False


def _event(kind: str, ex: "Exhale", now: float):
    """An event tuple holding a snapshot copy of the exhale at this moment."""
    return (kind, copy.copy(ex), now)


@dataclass
class Exhale:
    """One detected exhale. Times are seconds of signal time."""

    start: float
    end: float | None = None          # None while the exhale is ongoing
    peak: float = 0.0                 # highest envelope value reached
    status: str = "provisional"       # provisional | confirmed | retracted
    reported_at: float = 0.0          # stream time the start was reported
    confirmed_at: float = 0.0         # stream time it was confirmed

    @property
    def duration(self) -> float:
        return float("nan") if self.end is None else self.end - self.start


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class RealtimeExhaleDetector:
    """Streaming exhale detector. Feed it audio blocks with :meth:`process`.

    ``process`` returns a list of events ``(kind, exhale, stream_time)``:

    * ``"start"``   - a new exhale has lasted 0.2 s (provisional)
    * ``"resume"``  - an exhale that had ended started again within half a
                      breath, so the two are merged (paper's rule 1)
    * ``"end"``     - the current exhale ended
    * ``"confirm"`` - no rule can change this exhale any more
    * ``"retract"`` - the exhale was judged spurious (paper's rule 5)

    ``stream_time`` is seconds of audio processed so far. ``exhale.start``
    and ``exhale.end`` are delay-corrected signal times on the same clock.

    The ``exhale`` in each event is a snapshot taken when the event
    happened. The live object can change afterwards (e.g. an exhale that
    "end"s and then "resume"s within the same audio block gets its ``end``
    reset to None), so use ``det.exhales`` for the current state.
    """

    def __init__(self, fs: float, params: RTParams | None = None):
        self.p = params or RTParams()
        b = self.p.base
        self.fs = float(fs)

        # Envelope frames: one envelope value per `frame_len` audio samples.
        self.frame_len = max(int(round(fs / self.p.env_rate_hz)), 1)
        self.env_fs = self.fs / self.frame_len
        self._rate_params = replace(b, env_fs=self.env_fs)

        # --- Causal audio filters. `*_zi` holds each filter's internal
        # state, so filtering block by block gives exactly the same output
        # as filtering one long signal.
        self._hp = signal.butter(2, self.p.highpass_hz, "high", fs=fs,
                                 output="sos")
        self._hp_zi = np.zeros((self._hp.shape[0], 2))
        lp_cut = min(b.audio_lowpass_hz, 0.45 * fs)
        self._lp = signal.butter(b.filter_order, lp_cut, "low", fs=fs,
                                 output="sos")
        self._lp_zi = np.zeros((self._lp.shape[0], 2))
        self._notch = None                     # (b, a, zi) once enabled
        self._mains_buf: list[np.ndarray] = []
        self._mains_n = 0
        self.mains_notch_on = False

        # --- Envelope filters (run at env_fs)
        self._env_lp = signal.butter(self.p.exhale_env_order,
                                     b.exhale_env_lowpass_hz, "low",
                                     fs=self.env_fs, output="sos")
        self._env_zi = np.zeros((self._env_lp.shape[0], 2))
        self._med_len = int(b.median_window_s * self.env_fs) | 1
        self._med_buf: deque[float] = deque(maxlen=self._med_len)
        self._frame_acc = np.zeros(0)

        # Total delay from a sound happening to it appearing in the
        # envelope: low-pass group delay + half the median window + half a
        # frame. Subtracted from all reported times.
        bb, aa = signal.sos2tf(self._env_lp)
        _, gd = signal.group_delay((bb, aa), w=[0.3], fs=self.env_fs)
        self.delay_s = float(gd[0] / self.env_fs
                             + (self._med_len - 1) / 2 / self.env_fs
                             + self.frame_len / 2 / self.fs)

        # --- Rolling buffers
        n_rate = int(b.welch_window_s * self.env_fs)
        self._rate_buf: deque[float] = deque(maxlen=n_rate)  # raw |x| frames
        self._env_recent: deque[float] = deque(maxlen=int(30 * self.env_fs))
        n_hist = int(self.p.history_s * self.env_fs)
        self.hist_t: deque[float] = deque(maxlen=n_hist)
        self.hist_env: deque[float] = deque(maxlen=n_hist)
        self.hist_thr: deque[float] = deque(maxlen=n_hist)
        self.n_env = 0                                 # envelope samples so far
        # Whole-session log (only filled if keep_full_history is True).
        self.full_t: list[float] = []
        self.full_env: list[float] = []
        self.full_thr: list[float] = []
        # Every initRR update: (stream time, initRR in use, raw estimate).
        self.rate_log: list[tuple[float, float, float]] = []

        # --- Initial respiratory rate
        self._rate_estimates: deque[float] = deque(maxlen=self.p.rate_history)
        self.init_rr = self.p.default_rate_bpm
        self.rate_ready = False
        self.unusual_breathing = False
        self._next_rate_update = self.p.rate_min_buffer_s

        # --- Adaptive threshold
        k = max(int(round(1 / (1 - b.otsu_overlap))), 1)  # 4 windows overlap
        self._otsu_vals: deque[float] = deque(maxlen=k)
        self._next_otsu = 0
        self._peaks: deque[float] = deque(maxlen=self.p.peak_history)
        self.threshold = float("inf")

        # --- Exhale state machine
        self.exhales: list[Exhale] = []
        self._cur: Exhale | None = None     # exhale or candidate in progress
        self._cur_is_candidate = False      # True until it lasts 0.2 s
        self._cur_mult = 1.0                # threshold multiplier it began with
        self._long = False                  # rule 4 override is active

    # -- public -------------------------------------------------------------

    @property
    def init_ibi(self) -> float:
        """Expected seconds per breath, from the current initRR."""
        return 60.0 / self.init_rr

    @property
    def stream_time(self) -> float:
        """Seconds of audio turned into envelope so far."""
        return self.n_env / self.env_fs

    @property
    def exhaling(self) -> bool:
        """True while an exhale (past the 0.2 s minimum) is in progress."""
        return self._cur is not None and not self._cur_is_candidate

    def process(self, block: np.ndarray) -> list[tuple[str, Exhale, float]]:
        """Process one block of audio (mono, or 2-D frames x channels)."""
        x = np.asarray(block, dtype=np.float64)
        if x.ndim == 2:
            x = x.mean(axis=1)

        # 1. Pre-processing: remove DC, low-pass 1 kHz, optional mains notch.
        x, self._hp_zi = signal.sosfilt(self._hp, x, zi=self._hp_zi)
        x, self._lp_zi = signal.sosfilt(self._lp, x, zi=self._lp_zi)
        self._check_mains(x)
        if self._notch is not None:
            nb, na, nzi = self._notch
            x, nzi = signal.lfilter(nb, na, x, zi=nzi)
            self._notch = (nb, na, nzi)

        # 2. Full-wave rectify and average into ~10 ms frames. Leftover
        #    samples wait for the next block.
        acc = np.concatenate([self._frame_acc, np.abs(x)])
        n_frames = len(acc) // self.frame_len
        frames = acc[:n_frames * self.frame_len].reshape(
            n_frames, self.frame_len).mean(axis=1)
        self._frame_acc = acc[n_frames * self.frame_len:]
        if n_frames == 0:
            return []

        # 3. Envelope: causal 5 Hz low-pass, then trailing median per sample.
        lp, self._env_zi = signal.sosfilt(self._env_lp, frames,
                                          zi=self._env_zi)
        events: list[tuple[str, Exhale, float]] = []
        for raw, v in zip(frames, lp):
            self._rate_buf.append(raw)
            self._med_buf.append(max(v, 0.0))
            env = float(np.median(self._med_buf))
            events += self._on_envelope_sample(env)
        return events

    def stats(self) -> dict:
        """Respiratory rate and exhale duration from recent confirmed exhales.

        Same definitions as the paper's eq. (5)-(7), but over a sliding
        window of the last ``stats_window_s`` seconds.
        """
        t0 = self.stream_time - self.p.stats_window_s
        conf = [e for e in self.exhales
                if e.status == "confirmed" and e.start >= t0]
        starts = np.array([e.start for e in conf])
        rr = float(np.mean(60.0 / np.diff(starts))) if len(starts) >= 2 \
            else float("nan")
        dur = float(np.mean([e.duration for e in conf])) if conf \
            else float("nan")
        return {"rate_bpm": rr, "exhale_s": dur, "n": len(conf)}

    # -- internals ----------------------------------------------------------

    def _check_mains(self, x: np.ndarray) -> None:
        """Every few seconds, switch on the mains notch if hum is strong."""
        if self.mains_notch_on:
            return
        self._mains_buf.append(x)
        self._mains_n += len(x)
        if self._mains_n < self.p.mains_check_s * self.fs:
            return
        buf = np.concatenate(self._mains_buf)
        self._mains_buf, self._mains_n = [], 0
        b = self.p.base
        f, pxx = signal.welch(buf, fs=self.fs, nperseg=int(self.fs))
        band = (f >= b.mains_hz - 1) & (f <= b.mains_hz + 1)
        if pxx[band].sum() > b.mains_power_fraction * pxx.sum():
            nb, na = signal.iirnotch(b.mains_hz, Q=30, fs=self.fs)
            self._notch = (nb, na, np.zeros(max(len(nb), len(na)) - 1))
            self.mains_notch_on = True

    def _update_rate(self) -> None:
        """Re-estimate initRR from the last 20-60 s, exactly as offline.

        Zero-phase filtering is fine here: it only uses audio already in the
        buffer, so nothing from the future is needed.
        """
        b = self.p.base
        raw = np.asarray(self._rate_buf)
        sos = signal.butter(b.filter_order, b.rate_env_lowpass_hz, "low",
                            fs=self.env_fs, output="sos")
        env = np.maximum(signal.sosfiltfilt(sos, raw), 0.0)
        rr, unusual, _, _ = rate_from_envelope(env, self._rate_params)
        self._rate_estimates.append(rr)
        self.init_rr = float(np.median(self._rate_estimates))
        self.unusual_breathing = unusual
        self.rate_ready = True
        self.rate_log.append((self.stream_time, self.init_rr, rr))

    def _update_threshold(self) -> None:
        """Otsu on the trailing 75 % of a breath, averaged over 4 windows.

        The causal version of the paper's overlapping-window threshold: each
        new window ends "now", and the threshold is the mean of the last 4
        window results (75 % overlap means 4 windows cover each moment).
        """
        b = self.p.base
        win = max(int(b.otsu_window_frac * self.init_ibi * self.env_fs), 4)
        if len(self._env_recent) < win:
            return
        seg = np.fromiter(self._env_recent, float)[-win:]
        self._otsu_vals.append(_otsu_threshold(seg, b.otsu_bins))
        self._next_otsu = self.n_env + max(int(win * (1 - b.otsu_overlap)), 1)

    def _on_envelope_sample(self, env: float):
        self.n_env += 1
        t = self.stream_time - self.delay_s      # signal time of this sample
        self._env_recent.append(env)

        if (self.stream_time >= self._next_rate_update
                and len(self._rate_buf)
                >= self.p.rate_min_buffer_s * self.env_fs):
            self._update_rate()
            self._next_rate_update += self.p.rate_update_s
        if self.n_env >= self._next_otsu:
            self._update_threshold()

        base_thr = float(np.mean(self._otsu_vals)) if self._otsu_vals \
            else float("inf")
        if self._peaks and self.p.peak_floor_frac > 0:
            base_thr = max(base_thr,
                           self.p.peak_floor_frac * float(np.median(self._peaks)))

        events = self._step(t, env, base_thr)
        self.hist_t.append(t)
        self.hist_env.append(env)
        self.hist_thr.append(self.threshold)
        if self.p.keep_full_history:
            self.full_t.append(t)
            self.full_env.append(env)
            self.full_thr.append(self.threshold)
        return events

    def _last_exhale(self) -> Exhale | None:
        for e in reversed(self.exhales):
            if e.status != "retracted":
                return e
        return None

    def _step(self, t: float, env: float, base_thr: float):
        """Advance the exhale state machine by one envelope sample.

        The paper's five refinement rules (Fig. 2b), rewritten so they only
        look backwards in time:

        1. Merge: an exhale that starts within 0.5 x initIBI of the previous
           exhale's start continues that exhale instead of starting a new one.
        2. Missed exhale: once 1.5 x initIBI has passed since the last exhale
           started, the threshold is halved until the next exhale is found.
        3. Too short: a rise above threshold only counts once it has lasted
           0.2 s; shorter ones are ignored.
        4. Too long: past 0.6 x initIBI, the threshold rises by 50 % until
           the envelope falls back below the normal threshold.
        5. Too close: if the gap between two exhales is under 0.4 x initIBI,
           the shorter one is retracted (decided in ``_finalize``).
        """
        b = self.p.base
        ibi = self.init_ibi
        now = self.stream_time
        events = []
        last = self._last_exhale()

        # Choose the threshold multiplier.
        if self._long:                                       # rule 4
            if env < base_thr:
                self._long = False
            mult = 1.5 if self._long else self._cur_mult
        elif self._cur is not None:
            mult = self._cur_mult
        elif (last is not None and last.end is not None
              and t - last.start > self._frac('missed') * ibi):  # rule 2
            mult = 0.5
        else:
            mult = 1.0
        self.threshold = base_thr * mult
        above = env > self.threshold

        if self._cur is None:
            if above:
                if (last is not None and last.status == "provisional"
                        and last.end is not None
                        and t - last.start < self._frac('merge') * ibi):
                    # Rule 1: resume the previous exhale.
                    last.end = None
                    last.peak = max(last.peak, env)
                    self._cur, self._cur_is_candidate = last, False
                    events.append(_event("resume", last, now))
                else:
                    self._cur = Exhale(start=t, peak=env)
                    self._cur_is_candidate = True
                self._cur_mult = mult
        elif above:
            cur = self._cur
            cur.peak = max(cur.peak, env)
            if self._cur_is_candidate and t - cur.start >= b.min_exhale_s:
                self._cur_is_candidate = False              # rule 3 passed
                cur.reported_at = now
                self.exhales.append(cur)
                events.append(_event("start", cur, now))
            if (not self._cur_is_candidate and not self._long
                    and t - cur.start > self._frac('v1') * ibi):
                self._long = True                           # rule 4
        else:
            if not self._cur_is_candidate:
                self._cur.end = t
                events.append(_event("end", self._cur, now))
            self._cur = None                                # rule 3: drop
            self._cur_mult = 1.0

        events += self._finalize(t, now, ibi)
        return events

    def _finalize(self, t: float, now: float, ibi: float):
        """Confirm or retract finished exhales once the rules allow it."""
        b = self.p.base
        events = []
        # Only the most recent exhales can still be provisional, so there's
        # no need to scan the whole session's history every sample.
        live = [e for e in self.exhales[-8:] if e.status != "retracted"]
        for i, a in enumerate(live):
            if a.status != "provisional" or a.end is None:
                continue
            nxt = next((e for e in live[i + 1:] if e.status != "retracted"),
                       None)
            if nxt is None:
                # Wait until neither rule 1 (merge) nor rule 5 (a too-close
                # next exhale) can still apply, including a candidate that
                # is still under 0.2 s.
                cand_close = (self._cur is not None
                              and self._cur.start - a.end
                              < self._frac('v2') * ibi)
                if (t >= a.start + self._frac('merge') * ibi
                        and t >= a.end + self._frac('v2') * ibi
                        and not cand_close):
                    events.append(self._confirm(a, now))
                continue
            if nxt.start - a.end >= self._frac('v2') * ibi:
                events.append(self._confirm(a, now))
                continue
            # Rule 5: too close - keep the longer of the two.
            nxt_dur = (nxt.end if nxt.end is not None else t) - nxt.start
            if nxt.end is None and nxt_dur <= a.duration:
                continue                     # next one may still grow
            loser = a if nxt_dur > a.duration else nxt
            loser.status = "retracted"
            events.append(_event("retract", loser, now))
        return events

    def _frac(self, rule: str) -> float:
        """Fraction of initIBI used by a refinement rule.

        Until the first initRR estimate exists, initIBI is only a guess
        (15 bpm), and timing rules built on a wrong guess delete real
        exhales (e.g. at 30 bpm two genuine exhales look "too close"). So
        during warm-up the timing rules are switched off and only the 0.2 s
        minimum duration applies, unless ``warmup_timing_rules`` is True.
        """
        b = self.p.base
        if not self.rate_ready and not self.p.warmup_timing_rules:
            return {"merge": 0.0, "missed": np.inf, "v1": np.inf,
                    "v2": 0.0}[rule]
        return {"merge": b.merge_ibi_frac, "missed": b.missed_ibi_frac,
                "v1": b.v1_max_exhale_frac, "v2": b.v2_min_gap_frac}[rule]

    def _confirm(self, a: Exhale, now: float):
        a.status = "confirmed"
        a.confirmed_at = now
        self._peaks.append(a.peak)
        return _event("confirm", a, now)


# ---------------------------------------------------------------------------
# Audio sources. Both put blocks of samples on a queue; None means "ended".
# ---------------------------------------------------------------------------

def start_file_source(x: np.ndarray, fs: float, q: queue.Queue,
                      block_s: float, realtime: bool = True) -> threading.Thread:
    """Feed a recording into the queue block by block, paced like a mic."""
    n = int(block_s * fs)

    def run():
        t0 = time.monotonic()
        for i, s in enumerate(range(0, len(x), n)):
            if realtime:                         # wait until block "arrives"
                delay = t0 + (i + 1) * block_s - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            q.put(x[s:s + n])
        q.put(None)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th


def open_mic_stream(q: queue.Queue, fs: float, block_s: float, device=None):
    """Open a sounddevice input stream that pushes mono blocks to ``q``.

    The callback runs on the audio thread, so it only copies the data and
    returns; all processing happens in the main thread.
    """
    try:
        import sounddevice as sd
    except OSError as err:  # sounddevice is installed but PortAudio isn't
        raise SystemExit(f"Could not load the audio library ({err}). On "
                         "Linux, install PortAudio, e.g. "
                         "'sudo apt install libportaudio2'.")

    def callback(indata, frames, time_info, status):
        if status:
            print(f"[audio] {status}")
        q.put(indata.mean(axis=1).copy())

    return sd.InputStream(samplerate=fs, channels=1, dtype="float32",
                          blocksize=int(block_s * fs), device=device,
                          callback=callback)


# ---------------------------------------------------------------------------
# Live display
# ---------------------------------------------------------------------------

class LiveDisplay:
    """Scrolling matplotlib view of the envelope, threshold and exhales.

    Top panel: breath envelope (green) and adaptive threshold (orange).
    Bottom panel: exhales - light blue while provisional, dark blue once
    confirmed. The x-axis is seconds before now, so the newest data is on
    the right.
    """

    def __init__(self, det: RealtimeExhaleDetector, q: queue.Queue,
                 window_s: float = 30.0, verbose: bool = True,
                 recorder: list | None = None):
        import matplotlib.pyplot as plt

        self.det, self.q, self.window_s = det, q, window_s
        self.verbose, self.recorder = verbose, recorder
        self.finished = False
        self._ymax = 1e-3

        self.fig, (self.ax, self.ax_track) = plt.subplots(
            2, 1, sharex=True, figsize=(11, 5.5),
            gridspec_kw={"height_ratios": [4, 1]})
        self.fig.canvas.manager.set_window_title("Breath detector")
        ax = self.ax
        (self.l_env,) = ax.plot([], [], color="#2a9d4b", lw=1.4,
                                label="Breath envelope")
        (self.l_thr,) = ax.plot([], [], color="#e07b00", lw=1.0,
                                label="Adaptive threshold")
        ax.set_xlim(-window_s, 0)
        ax.set_ylim(0, self._ymax)
        ax.set_ylabel("Envelope (a.u.)")
        ax.legend(loc="upper left", fontsize=8)
        self.txt = ax.text(0.99, 0.97, "", transform=ax.transAxes,
                           ha="right", va="top", family="monospace",
                           multialignment="left", fontsize=9)
        self.state = ax.text(0.5, 0.97, "", transform=ax.transAxes,
                             ha="center", va="top", fontsize=14,
                             fontweight="bold", color="#1f5fa8")

        tr = self.ax_track
        (self.l_prov,) = tr.plot([], [], color="#8fbce6", lw=12,
                                 solid_capstyle="butt", label="Provisional")
        (self.l_conf,) = tr.plot([], [], color="#1f5fa8", lw=12,
                                 solid_capstyle="butt", label="Confirmed")
        tr.set_ylim(0, 1)
        tr.set_yticks([])
        tr.set_ylabel("Exhales")
        tr.set_xlabel("Seconds before now")
        tr.legend(loc="upper left", fontsize=8, ncol=2)
        self.fig.tight_layout()

    def update(self, _frame=None):
        """Process all audio that has arrived, then redraw."""
        while True:
            try:
                block = self.q.get_nowait()
            except queue.Empty:
                break
            if block is None:
                self.finished = True
                break
            if self.recorder is not None:
                self.recorder.append(block)
            for kind, ex, now in self.det.process(block):
                if self.verbose:
                    print_event(kind, ex, now)
        self.redraw()
        return ()

    def redraw(self):
        det = self.det
        if not det.hist_t:
            return
        now = det.hist_t[-1]
        t = np.fromiter(det.hist_t, float) - now
        keep = t >= -self.window_s - 1
        t = t[keep]
        env = np.fromiter(det.hist_env, float)[keep]
        thr = np.fromiter(det.hist_thr, float)[keep]
        thr[~np.isfinite(thr)] = np.nan
        self.l_env.set_data(t, env)
        self.l_thr.set_data(t, thr)

        # Rescale y: jump up immediately, ease down slowly.
        target = 1.15 * max(np.nanmax(env) if len(env) else 0,
                            np.nanmax(thr) if np.isfinite(thr).any() else 0,
                            1e-6)
        self._ymax = target if target > self._ymax else \
            0.97 * self._ymax + 0.03 * target
        self.ax.set_ylim(0, self._ymax)

        # Exhale bars, drawn as one line per status with NaN gaps.
        def bars(items):
            xs, ys = [], []
            for e in items:
                end = e.end if e.end is not None else now
                if end - now < -self.window_s:
                    continue
                xs += [e.start - now, end - now, np.nan]
                ys += [0.5, 0.5, np.nan]
            return xs, ys
        recent = [e for e in det.exhales if e.status != "retracted"]
        self.l_conf.set_data(*bars(e for e in recent
                                   if e.status == "confirmed"))
        self.l_prov.set_data(*bars(e for e in recent
                                   if e.status == "provisional"))

        s = det.stats()
        rate = f"{s['rate_bpm']:5.1f} bpm" if np.isfinite(s["rate_bpm"]) \
            else "   -- bpm"
        dur = f"{s['exhale_s']:4.2f} s" if np.isfinite(s["exhale_s"]) \
            else "  -- s"
        init = f"{det.init_rr:4.1f} bpm" if det.rate_ready \
            else f"warming up ({max(0, det.p.rate_min_buffer_s - det.stream_time):.0f} s)"
        lines = [f"Resp. rate   {rate}", f"Exhale dur.  {dur}",
                 f"initRR       {init}",
                 f"Delay        {det.delay_s:.2f} s"]
        if det.mains_notch_on:
            lines.append("Mains notch  on")
        self.txt.set_text("\n".join(lines))
        self.state.set_text("EXHALE" if det.exhaling else "")


def print_event(kind: str, ex: Exhale, now: float) -> None:
    """One console line per detector event."""
    if kind == "start":
        print(f"[{now:7.2f}s] exhale started at {ex.start:7.2f}s")
    elif kind == "end":
        print(f"[{now:7.2f}s] exhale ended   at {ex.end:7.2f}s "
              f"({ex.duration:.2f} s)")
    elif kind == "resume":
        print(f"[{now:7.2f}s] exhale resumed (merged with the one from "
              f"{ex.start:.2f}s)")
    elif kind == "confirm":
        print(f"[{now:7.2f}s] confirmed {ex.start:7.2f}-{ex.end:7.2f}s")
    elif kind == "retract":
        print(f"[{now:7.2f}s] retracted {ex.start:7.2f}s (too close to "
              f"another exhale)")


# ---------------------------------------------------------------------------
# Whole-session plot (--save-plot)
# ---------------------------------------------------------------------------

def session_stats(det: RealtimeExhaleDetector) -> dict:
    """Rate and exhale duration over the whole session (confirmed exhales).

    Same definitions as the paper's eq. (5)-(7): rate is the mean of
    60 / (time between consecutive exhale starts).
    """
    conf = sorted((e for e in det.exhales if e.status == "confirmed"),
                  key=lambda e: e.start)
    starts = np.array([e.start for e in conf])
    return {
        "rate_bpm": float(np.mean(60 / np.diff(starts)))
        if len(starts) >= 2 else float("nan"),
        "exhale_s": float(np.mean([e.duration for e in conf]))
        if conf else float("nan"),
        "confirmed": len(conf),
        "retracted": sum(e.status == "retracted" for e in det.exhales),
    }


def plot_session(det: RealtimeExhaleDetector, audio: np.ndarray, fs: float,
                 path: str, truth: list[tuple[float, float]] | None = None):
    """Save a figure of everything detected live during a session.

    Laid out like the offline ``plot_result`` figure so the two can be
    compared side by side, with one change: the offline middle panel shows
    the single spectrum the rate was taken from, whereas here the rate was
    re-estimated throughout, so the middle panel shows how it evolved.

    Requires the detector to have been created with
    ``RTParams(keep_full_history=True)``. ``truth`` optionally marks known
    exhale times (used by the synthetic test).
    """
    import matplotlib.pyplot as plt

    if not det.full_t:
        raise ValueError("No session history: create the detector with "
                         "RTParams(keep_full_history=True).")
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    warmup_end = det.rate_log[0][0] if det.rate_log else det.stream_time

    # 1. Raw audio. Long recordings are drawn as a min/max band per chunk,
    #    which looks the same as plotting every sample but is much faster.
    n = len(audio)
    if n > 200_000:
        chunk = int(np.ceil(n / 20_000))
        m = n // chunk * chunk
        blocks = audio[:m].reshape(-1, chunk)
        tc = (np.arange(len(blocks)) + 0.5) * chunk / fs
        ax[0].fill_between(tc, blocks.min(axis=1), blocks.max(axis=1),
                           color="0.3", lw=0)
    else:
        ax[0].plot(np.arange(n) / fs, audio, lw=0.3, color="0.3")
    ax[0].set_title("Raw audio")

    # 2. Breathing rate as it was estimated during the session.
    if det.rate_log:
        rt = [r[0] - det.delay_s for r in det.rate_log]
        ax[1].step(rt + [det.full_t[-1]],
                   [r[1] for r in det.rate_log] + [det.rate_log[-1][1]],
                   where="post", color="tab:orange",
                   label="initRR (from spectrum, updated every "
                         f"{det.p.rate_update_s:.0f} s)")
    conf = sorted((e for e in det.exhales if e.status == "confirmed"),
                  key=lambda e: e.start)
    if len(conf) >= 2:
        st = np.array([e.start for e in conf])
        ax[1].plot(st[1:], 60 / np.diff(st), "o", ms=4, color="tab:blue",
                   label="Breath-by-breath rate (60 / interval)")
    ax[1].set_ylabel("Breaths per minute")
    ax[1].set_title("Breathing rate during the session")

    # 3. Envelope, threshold and exhales, as seen live.
    t = np.asarray(det.full_t)
    env = np.asarray(det.full_env)
    thr = np.asarray(det.full_thr, dtype=float)
    thr[~np.isfinite(thr)] = np.nan
    top = max(float(env.max()), 1e-9)
    ax[2].plot(t, env, color="tab:green", lw=1, label="Envelope")
    ax[2].plot(t, thr, color="tab:orange", lw=1, label="Adaptive threshold")
    styles = {"confirmed": dict(color="tab:green", alpha=0.18),
              "retracted": dict(color="0.5", alpha=0.25, hatch="//"),
              "provisional": dict(color="tab:green", alpha=0.07)}
    names = {"confirmed": "Detected exhale (confirmed)",
             "retracted": "Retracted", "provisional":
             "Unconfirmed at end of session"}
    labelled = set()
    for e in det.exhales:
        end = e.end if e.end is not None else t[-1]
        lab = None if e.status in labelled else names[e.status]
        labelled.add(e.status)
        ax[2].axvspan(e.start, end, label=lab, lw=0, **styles[e.status])
    if truth:
        for i, (s, e) in enumerate(truth):
            ax[2].plot([s, e], [1.08 * top] * 2, color="tab:blue", lw=3,
                       label="True exhale" if i == 0 else None)
    ax[2].set_ylim(0, 1.15 * top)
    ax[2].set_xlabel("Time (s)")
    stats = session_stats(det)
    ax[2].set_title(
        f"Real-time exhale detection — RR = {stats['rate_bpm']:.2f} bpm, "
        f"mean exhale = {stats['exhale_s']:.2f} s "
        f"({stats['confirmed']} confirmed, {stats['retracted']} retracted)")
    ax[2].legend(loc="upper right", fontsize=8)

    # Shade the warm-up period (no rate estimate yet, timing rules off).
    for a in ax:
        a.axvspan(0, warmup_end - det.delay_s, color="0.85", alpha=0.5,
                  lw=0, zorder=0)
    ax[1].axvspan(0, 0, color="0.85", alpha=0.5, label="Warm-up")
    if ax[1].get_legend_handles_labels()[0]:
        ax[1].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def run_headless(x: np.ndarray, fs: float, params: RTParams | None = None,
                 block_s: float = 0.05, verbose: bool = False):
    """Run the detector over a recording as fast as possible (no display).

    Returns the detector, so its exhales and stats can be inspected.
    """
    det = RealtimeExhaleDetector(fs, params)
    n = int(block_s * fs)
    for s in range(0, len(x), n):
        for kind, ex, now in det.process(x[s:s + n]):
            if verbose:
                print_event(kind, ex, now)
    return det


def run_live(det: RealtimeExhaleDetector, q: queue.Queue, window_s: float,
             verbose: bool, recorder: list | None = None, on_close=None,
             fps: float = 10.0):
    """Open the matplotlib window and redraw it ``fps`` times per second.

    Audio is never lost if drawing is slow: each redraw first processes
    every block that has queued up since the last one.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    disp = LiveDisplay(det, q, window_s, verbose, recorder)
    anim = FuncAnimation(disp.fig, disp.update, interval=int(1000 / fps),
                         cache_frame_data=False, blit=False)
    if on_close:
        disp.fig.canvas.mpl_connect("close_event", lambda _e: on_close())
    plt.show()
    return anim


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Real-time exhale detection with a live plot.")
    ap.add_argument("--file", help="Replay this recording instead of the mic")
    ap.add_argument("--headless", action="store_true",
                    help="With --file: process as fast as possible, no plot")
    ap.add_argument("--device", default=None,
                    help="Input device index or name (see --list-devices)")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--fs", type=float, default=16000,
                    help="Microphone sample rate in Hz (default 16000)")
    ap.add_argument("--block", type=float, default=0.05,
                    help="Audio block length in seconds (default 0.05)")
    ap.add_argument("--fps", type=float, default=10,
                    help="Plot refresh rate (default 10; lower if laggy)")
    ap.add_argument("--window", type=float, default=30,
                    help="Seconds of history shown in the plot")
    ap.add_argument("--mains", type=float, default=50.0,
                    help="Mains frequency to notch if present (50 or 60)")
    ap.add_argument("--save-recording", metavar="PATH",
                    help="When the session ends, save the audio to this WAV")
    ap.add_argument("--save-plot", metavar="PATH",
                    help="When the session ends, save a plot of everything "
                         "detected in real time (e.g. session.png)")
    ap.add_argument("--quiet", action="store_true",
                    help="Don't print each event to the console")
    args = ap.parse_args()

    params = RTParams(base=Params(mains_hz=args.mains),
                      keep_full_history=bool(args.save_plot))

    if args.list_devices:
        import sounddevice as sd  # noqa: F811
        print(sd.query_devices())
        return

    # The audio that actually reached the detector is collected here when
    # either save option is on.
    keep_audio = bool(args.save_recording or args.save_plot)
    recorder: list | None = [] if keep_audio else None

    if args.file:
        x, fs = load_audio(args.file)
        if args.headless:
            det = run_headless(x, fs, params, args.block,
                               verbose=not args.quiet)
            if recorder is not None:
                recorder.append(x)
            s = session_stats(det)
            print(f"\nConfirmed exhales: {s['confirmed']}, "
                  f"retracted: {s['retracted']}, "
                  f"rate: {s['rate_bpm']:.2f} bpm, "
                  f"mean exhale: {s['exhale_s']:.2f} s, "
                  f"final initRR: {det.init_rr:.2f} bpm")
        else:
            q: queue.Queue = queue.Queue()
            start_file_source(x, fs, q, args.block, realtime=True)
            det = RealtimeExhaleDetector(fs, params)
            run_live(det, q, args.window, not args.quiet, recorder,
                     fps=args.fps)
    else:
        # Live microphone
        fs = args.fs
        device = int(args.device) if args.device and args.device.isdigit() \
            else args.device
        q = queue.Queue()
        stream = open_mic_stream(q, fs, args.block, device)
        det = RealtimeExhaleDetector(fs, params)
        print("Listening... hold the microphone ~2 cm from your mouth and "
              "nose. Close the window to stop.")
        with stream:
            run_live(det, q, args.window, not args.quiet, recorder,
                     on_close=stream.stop, fps=args.fps)

    save_outputs(det, recorder, fs, args.save_recording, args.save_plot)


def save_outputs(det: RealtimeExhaleDetector, recorder: list | None,
                 fs: float, recording_path: str | None,
                 plot_path: str | None) -> None:
    """Write the --save-recording WAV and/or --save-plot figure."""
    if not recorder:
        if recording_path or plot_path:
            print("No audio was processed, so nothing was saved.")
        return
    audio = np.concatenate(recorder).astype(np.float32)
    if recording_path:
        wavfile.write(recording_path, int(fs), audio)
        print(f"Saved {len(audio) / fs:.1f} s of audio to {recording_path}")
    if plot_path:
        plot_session(det, audio, fs, plot_path)
        print(f"Saved session plot to {plot_path}")


if __name__ == "__main__":
    main()
