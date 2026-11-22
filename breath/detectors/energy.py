"""
energy.py - the energy-envelope breath detector (formerly inside breath.py).

Pipeline per 256-sample chunk: bandpass -> 200 ms rolling RMS -> Hann-smoothed
envelope -> adaptive noise floor with on/off hysteresis -> phase onset/offset,
holds and dip/rebound splits. A speech gate suppresses detection during
speech transients. Naming each phase inhale/exhale is done by a Labeller
(AlternationLabeller by default: strict alternation plus a learned
loudness/pitch correction).

The detector is causal and uses only the audio clock: `now` is whatever the
caller passes, in seconds, and no wall clock is read.

Tuning constants live in EnergyParams (same names and defaults as the old
constants block at the top of breath.py, in lower case).
"""

from __future__ import annotations

import collections
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from core.model import (EXHALE, HOLD_IN, HOLD_OUT, INHALE, NONE, Assertion,
                        Frame, PhaseHint)


@dataclass
class EnergyParams:
    sample_rate: int = 16000
    chunk_size: int = 256               # samples per call (~16 ms)
    bandpass_low: float = 80            # Hz
    bandpass_high: float = 800          # Hz
    envelope_window_ms: float = 200     # rolling RMS window
    smooth_window_ms: float = 500       # Hann smoothing over RMS chunks
    speech_gate_enabled: bool = False     # False = never gate (speech never flagged)
    speech_gate_threshold: float = 1.0   # dRMS/dt; raise if breath trips the gate
    speech_gate_holdoff_ms: float = 800
    min_breath_duration_s: float = 1.0  # min time between two phase onsets
    startup_mute_s: float = 2.5         # ignore events during mic settling
    on_ratio: float = 2.5               # x noise floor: above = breath sound
    off_ratio: float = 1.6              # x noise floor: below = silence
    onset_confirm_ms: float = 150
    offset_confirm_ms: float = 250
    hold_min_s: float = 1.5             # silence longer than this = hold
    dip_ratio: float = 0.55
    rebound_ratio: float = 1.5
    floor_double_s: float = 15.0
    floor_min: float = 1e-7
    sync_onset_s: float = 1.0
    learn_phases: int = 6
    auto_flip: bool = True
    flip_window: int = 5
    flip_min_wrong: int = 4
    vote_margin: float = 0.5
    meter_scale: float = 0.005
    level_hz: float = 20                # rate of the diagnostic frame stream
    level_peak_alpha: float = 0.3


# ── Labeller ──────────────────────────────────────────────────────────────────

class AlternationLabeller:
    """Names phases inhale/exhale: strict alternation, plus a classifier that
    learns how this person's inhales and exhales differ and flips the labels
    when they look inverted.

    Each finished phase has features [log peak, spectral centroid in kHz].
    score = W . features; higher = more exhale-like. W starts as "exhale is
    louder" and is re-learned after a SPACE sync.

    All methods are plain synchronous calls made by the detector inside its
    own processing step.
    """

    def __init__(self, p: EnergyParams):
        self.p = p
        self.W = np.array([1.0 / np.log(1.3), 0.0]) if p.auto_flip else None
        self.hist = collections.deque(maxlen=p.flip_window + 1)  # [pid, label, feat]
        self.votes = collections.deque(maxlen=p.flip_window)     # +1 ok, -1 inverted
        self.learn: Optional[dict] = None   # {pid: [label, feat]} while learning

    @property
    def learning(self) -> bool:
        return self.learn is not None

    def label_for_new_phase(self, previous: Optional[str]) -> str:
        return EXHALE if previous == INHALE else INHALE

    def start_learning(self) -> None:
        self.learn = {}
        self.hist.clear()
        self.votes.clear()

    def phase_finished(self, pid: int, phase: str, feat: np.ndarray) -> bool:
        """Record a finished phase. Returns True if the labels should flip."""
        p = self.p
        if self.learn is not None:
            self.learn[pid] = [phase, feat]
            if len(self.learn) >= p.learn_phases:
                self._learn_finish()
            return False
        if self.hist and self.hist[-1][0] == pid:      # same phase resumed: update
            self.hist[-1][2] = feat
            return False
        self.hist.append([pid, phase, feat])
        if self.W is None or len(self.hist) < 2:
            return False
        p_pid, p_lab, p_feat = self.hist[-2]
        if p_pid != pid - 1 or p_lab == phase:
            return False
        ex, inh = (feat, p_feat) if phase == EXHALE else (p_feat, feat)
        diff = float(self.W @ (ex - inh))
        if abs(diff) >= p.vote_margin:
            self.votes.append(1 if diff > 0 else -1)
        if list(self.votes).count(-1) >= p.flip_min_wrong:
            print(f"\n[breath] labels looked inverted for {p.flip_min_wrong} breaths "
                  f"— auto-flipping", file=sys.stderr)
            return True
        return False

    def on_flip(self) -> None:
        """The detector swapped the current label: swap the history too."""
        for h in self.hist:
            h[1] = EXHALE if h[1] == INHALE else INHALE
        if self.learn:
            for v in self.learn.values():
                v[0] = EXHALE if v[0] == INHALE else INHALE
        self.votes.clear()

    def _learn_finish(self) -> None:
        samples = list(self.learn.values())
        self.learn = None
        self.hist.clear()
        self.votes.clear()
        X_in = np.array([f for lab, f in samples if lab == INHALE])
        X_ex = np.array([f for lab, f in samples if lab == EXHALE])
        if len(X_in) < 2 or len(X_ex) < 2:
            print("\n[breath] learn: not enough of both phases — keeping previous model",
                  file=sys.stderr)
            return
        d   = X_ex.mean(0) - X_in.mean(0)
        s2  = (X_ex.var(0) + X_in.var(0)) / 2 + np.array([0.01, 0.0025])
        sep = np.abs(d) / np.sqrt(s2)
        desc = f"exhale {np.exp(d[0]):.2f}x as loud, centroid {d[1] * 1000:+.0f} Hz"
        if sep.max() < 1.0:
            self.W = None
            print(f"\n[breath] learn: inhale/exhale sound too similar ({desc}) — "
                  f"auto-correct off, relying on alternation + SPACE", file=sys.stderr)
        else:
            w = d / s2
            self.W = w / float(w @ d)
            print(f"\n[breath] learn: {desc} — auto-correct on", file=sys.stderr)


# ── Detector ──────────────────────────────────────────────────────────────────

class _State:
    """Breath-sound detector state."""
    def __init__(self):
        self.floor     = None    # adaptive noise-floor estimate of the smoothed envelope
        self.active    = False   # True while breath sound is present
        self.above_n   = 0       # consecutive chunks above the on-threshold
        self.below_n   = 0       # consecutive chunks below the off-threshold
        self.phase     = None    # "inhale" | "exhale" - the phase currently in progress
        self.onset_t   = None    # when the current phase's sound was confirmed
        self.phase_from = None   # estimated true start of the current phase (signal time)
        self.offset_t  = None    # when the current phase's sound ended (None while sounding)
        self.peak      = 0.0     # loudest envelope value in the current phase
        self.in_dip    = False   # envelope has dipped well below peak
        self.dip_min   = 0.0
        self.held      = False   # hold event already emitted for this silence
        self.prev_peak = 0.0     # peak envelope of the last completed phase
        self.pid       = 0       # phase counter
        self.cen_sum   = 0.0     # energy-weighted spectral centroid accumulator
        self.cen_w     = 0.0
        self.ref_peak  = {}      # per phase: running "typical" peak -> level 1.0
        self.level_n   = 0       # chunks since last frame


class EnergyDetector:
    name = "energy"

    def __init__(self, params: Optional[EnergyParams] = None, labeller=None):
        p = self.p = params or EnergyParams()
        self.sample_rate = p.sample_rate
        self.chunk_size = p.chunk_size

        chunk_ms = p.chunk_size / p.sample_rate * 1000
        self._chunk_ms    = chunk_ms
        self._env_samps   = int(p.sample_rate * p.envelope_window_ms / 1000)
        self._smooth_n    = max(3, round(p.smooth_window_ms / chunk_ms))
        self._holdoff_n   = max(1, round(p.speech_gate_holdoff_ms / chunk_ms))
        self._onset_n     = max(1, round(p.onset_confirm_ms / chunk_ms))
        self._offset_n    = max(1, round(p.offset_confirm_ms / chunk_ms))
        self._floor_rise  = 2.0 ** (chunk_ms / 1000 / p.floor_double_s)
        self._level_n     = max(1, round(1000 / p.level_hz / chunk_ms))

        nyq = p.sample_rate / 2.0
        self._sos = butter(4, [p.bandpass_low / nyq, p.bandpass_high / nyq],
                           btype="band", output="sos")
        self._zi = sosfilt_zi(self._sos).copy()
        w = np.hanning(self._smooth_n).astype(np.float64)
        self._hann = w / w.sum()

        self._env_win    = collections.deque(maxlen=self._env_samps)
        self._rms_chunks = collections.deque(maxlen=self._smooth_n * 4)
        self._speech_hold = 0
        self._prev_rms    = 0.0
        self._last_now    = 0.0

        self._spec_win   = np.hanning(p.chunk_size)
        self._spec_freqs = np.fft.rfftfreq(p.chunk_size, 1.0 / p.sample_rate)
        self._spec_band  = (self._spec_freqs >= 80) & (self._spec_freqs <= 4000)

        self._S = _State()
        self.labeller = labeller or AlternationLabeller(p)
        self._out: list = []

        # For the console meter: (level, speech, label), updated every chunk.
        self.display = (0.0, False, "")

    # ── public ────────────────────────────────────────────────────────────────

    def describe(self) -> list[str]:
        """Lines for the startup banner."""
        p = self.p
        return [
            f"bandpass={p.bandpass_low}-{p.bandpass_high} Hz  "
            f"env_window={p.envelope_window_ms} ms ({self._env_samps} smp)  "
            f"smooth={p.smooth_window_ms} ms ({self._smooth_n} chunks)  "
            f"gate_thr={p.speech_gate_threshold if p.speech_gate_enabled else 'off'}",
            f"on/off={p.on_ratio}/{p.off_ratio}×floor  "
            f"min_phase={p.min_breath_duration_s}s  "
            f"hold_after={p.hold_min_s}s  startup_mute={p.startup_mute_s}s",
        ]

    @property
    def meter_scale(self) -> float:
        """Envelope value that fills the console meter."""
        rp = self._S.ref_peak
        return 1.5 * max(rp.values()) if rp else self.p.meter_scale

    def process(self, raw: np.ndarray, now: float) -> list:
        """Process one chunk of raw audio; `now` is the audio time in seconds."""
        self._out = []
        filt, self._zi = sosfilt(self._sos, raw, zi=self._zi)
        self._process(raw, filt.astype(np.float32), now)
        return self._out

    def command(self, cmd: str, now: float) -> list:
        """Handle a user command ("inhale" = sync, "flip")."""
        self._out = []
        p, S = self.p, self._S
        if cmd == "flip":
            print("\n[breath] manual flip", file=sys.stderr)
            self._flip(now, "manual")
        elif cmd == "inhale":
            # "I am starting an inhale": a sound that just began IS the inhale;
            # otherwise the NEXT sound will be the inhale.
            if S.active and S.onset_t is not None and now - S.onset_t <= p.sync_onset_s:
                if S.phase != INHALE:
                    self._flip(now, "sync")
            elif S.phase != EXHALE:
                if S.active:
                    self._flip(now, "sync")       # the sound playing now is the exhale
                else:
                    S.phase = EXHALE              # silent: next onset alternates to inhale
                    self._out.append(PhaseHint(now, EXHALE))
            print(f"\n[breath] SPACE sync — learning your breath for {p.learn_phases} phases",
                  file=sys.stderr)
            self.labeller.start_learning()
        return self._out

    # ── output helpers ────────────────────────────────────────────────────────

    def _assert(self, state, frm, now, kind, to=None, corrected=None, segment=None):
        self._out.append(Assertion(emitted_at=now, frm=frm, state=state, kind=kind,
                                   to=to, corrected=corrected, segment=segment))

    # ── phase bookkeeping ─────────────────────────────────────────────────────

    def _start_phase(self, now: float, level: float, frm: float) -> None:
        """New breath sound began -> advance to the next phase."""
        S = self._S
        new = self.labeller.label_for_new_phase(S.phase)
        self._assert(new, frm, now, "start")
        S.phase, S.onset_t, S.offset_t = new, now, None
        S.phase_from = frm
        S.peak, S.in_dip, S.held = level, False, False
        S.pid += 1
        S.cen_sum = S.cen_w = 0.0

    def _finish_phase(self) -> None:
        """Record the features of the phase whose sound just ended."""
        S, p = self._S, self.p
        if S.phase is None:
            return
        r = S.ref_peak.get(S.phase)
        S.ref_peak[S.phase] = S.peak if r is None else r + p.level_peak_alpha * (S.peak - r)
        cen  = S.cen_sum / S.cen_w if S.cen_w > 0 else 0.0
        feat = np.array([np.log(max(S.peak, 1e-12)), cen / 1000.0])
        if self.labeller.phase_finished(S.pid, S.phase, feat):
            self._flip(self._last_now, "auto")

    def _flip(self, now: float, reason: str) -> None:
        """Swap the current phase label and re-announce it with the right name.
        reason ("auto" | "manual" | "sync") is sent as the event's "corrected"
        field so clients can tell a correction from a new phase starting."""
        S = self._S
        if S.phase is None:
            return
        S.phase = EXHALE if S.phase == INHALE else INHALE
        S.ref_peak = {(EXHALE if k == INHALE else INHALE): v
                      for k, v in S.ref_peak.items()}
        self.labeller.on_flip()
        if S.held:
            name = HOLD_IN if S.phase == INHALE else HOLD_OUT
        else:
            name = S.phase
        # Relabel the current phase in the timeline: its sound, and (if the
        # sound has ended) the hold that followed it.
        frm = S.phase_from if S.phase_from is not None else now
        if S.active or S.offset_t is None:
            self._assert(S.phase, frm, now, "flip", corrected=reason)
        elif S.held:
            self._assert(S.phase, frm, now, "revise", to=S.offset_t)
            self._assert(name, S.offset_t, now, "flip", corrected=reason)
        else:
            self._assert(S.phase, frm, now, "flip", to=S.offset_t, corrected=reason)

    # ── per-chunk processing ──────────────────────────────────────────────────

    def _process(self, raw: np.ndarray, filt: np.ndarray, now: float) -> None:
        p, S = self.p, self._S
        self._last_now = now

        # Step 1 · Speech gate - raw RMS derivative
        raw_rms = float(np.sqrt(np.mean(raw ** 2)))
        drms    = abs(raw_rms - self._prev_rms)
        self._prev_rms = raw_rms

        if not p.speech_gate_enabled:
            self._speech_hold = 0
        elif drms > p.speech_gate_threshold:
            self._speech_hold = self._holdoff_n
        elif self._speech_hold > 0:
            self._speech_hold -= 1
        speech = self._speech_hold > 0

        # Step 2 · 200-ms rolling RMS on filtered audio
        self._env_win.extend(filt)
        env_arr  = np.array(self._env_win, dtype=np.float32)
        filt_rms = float(np.sqrt(np.mean(env_arr ** 2)))
        self._rms_chunks.append(filt_rms)

        # Step 3 · Hann-smoothed envelope
        if len(self._rms_chunks) < self._smooth_n:
            self.display = (filt_rms, speech, "")
            return
        chunk_arr = np.array(list(self._rms_chunks)[-self._smooth_n:], dtype=np.float64)
        smoothed  = float(np.dot(self._hann, chunk_arr))

        # Step 4 · Breath-sound onset / offset detector
        # A phase advances ONLY when new breath sound starts (from silence, or
        # after a clear dip in a continuous breath). When the sound fades to
        # silence the current phase is kept, and a long silence is reported as
        # a hold - so holding your breath holds the phase.
        if not speech:
            # Noise floor: follows the envelope down instantly, creeps up slowly.
            if S.floor is None:
                S.floor = smoothed
            S.floor = max(p.floor_min, min(S.floor * self._floor_rise, smoothed))
            on_thr  = S.floor * p.on_ratio
            off_thr = S.floor * p.off_ratio
            muted   = now < p.startup_mute_s
            since   = (now - S.onset_t) if S.onset_t is not None else 1e9

            if not S.active:
                S.above_n = S.above_n + 1 if smoothed > on_thr else 0
                if S.above_n >= self._onset_n and not muted:
                    S.active, S.below_n = True, 0
                    onset_est = now - p.onset_confirm_ms / 1000   # backdated start
                    if since >= p.min_breath_duration_s:
                        self._start_phase(now, smoothed, onset_est)
                    else:
                        # Too soon after the last onset: same phase resuming.
                        S.offset_t = None
                        self._assert(S.phase, onset_est, now, "resume")
                elif (S.phase and not S.held and S.offset_t is not None
                        and now - S.offset_t >= p.hold_min_s):
                    S.held = True
                    self._assert(HOLD_IN if S.phase == INHALE else HOLD_OUT,
                                 S.offset_t, now, "hold")
            else:
                S.peak = max(S.peak, smoothed)
                pw = np.abs(np.fft.rfft(raw * self._spec_win))[self._spec_band] ** 2
                if pw.sum() > 0:
                    S.cen_sum += float(pw @ self._spec_freqs[self._spec_band])
                    S.cen_w   += float(pw.sum())
                S.below_n = S.below_n + 1 if smoothed < off_thr else 0
                if S.below_n >= self._offset_n:
                    # Sound ended - phase is complete, but do NOT advance it.
                    S.active, S.above_n = False, 0
                    S.offset_t  = now - p.offset_confirm_ms / 1000
                    S.prev_peak = S.peak
                    # An auto-flip decided by the labeller (inside
                    # _finish_phase) is announced BEFORE the phase's end, so
                    # the end event already carries the corrected label.
                    self._finish_phase()
                    # Duration is left to the shared layer: end.frm - start.frm,
                    # i.e. from the estimated onset to the estimated offset.
                    self._assert(NONE, S.offset_t, now, "end",
                                 segment={"peak": S.prev_peak})
                elif smoothed < S.peak * p.dip_ratio:
                    if not S.in_dip:
                        S.in_dip, S.dip_min = True, smoothed
                    S.dip_min = min(S.dip_min, smoothed)
                elif (S.in_dip and smoothed > S.dip_min * p.rebound_ratio
                        and smoothed > on_thr and since >= p.min_breath_duration_s):
                    # Continuous breath with a clear dip: inhale turned into exhale.
                    S.prev_peak = S.peak
                    self._finish_phase()
                    # The old phase ends exactly where the new one begins.
                    self._assert(NONE, now, now, "end", segment={"peak": S.prev_peak})
                    self._start_phase(now, smoothed, now)

        if speech:
            label = ""
        elif S.phase is None:
            label = "waiting"
        elif S.active:
            label = S.phase.upper()
        elif S.held:
            label = "HOLD (" + ("full" if S.phase == INHALE else "empty") + ")"
        else:
            label = S.phase.upper() + " (pause)"
        if self.labeller.learning:
            label += " [learning]"
        self.display = (smoothed, speech, label)

        # Step 5 · Continuous diagnostic frames (~level_hz)
        # level: 0 at silence, ~1 at a typical peak for this phase (can exceed 1).
        S.level_n += 1
        if S.level_n >= self._level_n and S.floor is not None:
            S.level_n = 0
            off_thr = S.floor * p.off_ratio
            # Each phase is scaled to its own typical peak, so quiet inhales
            # still reach ~1; "amplitude" keeps the absolute loudness.
            ref = (S.ref_peak.get(S.phase)
                   or next(iter(S.ref_peak.values()), S.floor * p.on_ratio * 4))
            level = (smoothed - off_thr) / max(ref - off_thr, 1e-12)
            self._out.append(Frame(
                t=now,
                level=round(min(max(level, 0.0), 2.0), 3),
                amplitude=round(smoothed, 6),
                active=bool(S.active and not speech),
                speech=bool(speech),
                on_thr=round(S.floor * p.on_ratio, 7),
                off_thr=round(off_thr, 7),
            ))
