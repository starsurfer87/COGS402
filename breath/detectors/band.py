"""
band.py - low-latency two-band breath detector.

Per 10 ms frame it measures the energy of a low band and a high band, in dB. The
sum drives a fast-attack / slow-release envelope; an adaptive noise floor with
on/off hysteresis decides "breath sound" vs "pause". The low/high ratio says
whether a sound is an inhale (flat spectrum) or an exhale (low-heavy), so the
label does not depend on strict alternation: alternation is only a soft prior
that the spectral evidence can overrule (double inhales, double exhales).

    chunk -> two band filters -> 10 ms frames -> dB envelope (fast attack)
          -> noise floor + hysteresis -> phase onset / offset / hold
          -> spectral label (+ soft order prior), flip if the guess was wrong

Latency is the point of the design: an onset is announced after
`onset_confirm_frames` frames (80 ms by default) and backdated by that long.
Every setting that trades latency against false starts is a field of
BandParams, so `evaluation/sweep.py` can compare them on labelled recordings.

The detector is causal and uses only the audio clock (`now`). It only uses the
existing assertion kinds (start, end, hold, resume, flip), so derive.py and the
evaluation system work unchanged. See BAND_DETECTOR_DESIGN.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfilt

from core.model import (EXHALE, HOLD_IN, HOLD_OUT, INHALE, NONE, Assertion,
                        Frame)


@dataclass
class BandParams:
    sample_rate: int = 16000
    chunk_size: int = 256               # samples per call (~16 ms)
    frame_ms: float = 10.0              # analysis frame
    # bands (Hz)
    low_lo: float = 80.0
    low_hi: float = 800.0
    high_lo: float = 800.0
    high_hi: float = 4000.0
    # envelope (on the dB value of the summed band energy)
    attack_ms: float = 20.0             # rises fast ...
    release_ms: float = 60.0            # ... falls slower (offsets, frames)
    # noise floor and breath/pause hysteresis
    warmup_s: float = 0.2               # no events while the floor is set (median of this much signal)
    digital_silence_db: float = -85.0   # frames quieter than this are treated as digital zero
    floor_rise_db_per_s: float = 0.5    # how fast the floor may creep up
    on_db: float = 10.0                 # envelope this far above the floor = sound
    off_db: float = 4.0                 # ... and below this = silence
    onset_confirm_frames: int = 8       # frames above `on` before a phase starts
    offset_confirm_frames: int = 5      # frames below `off` before it ends
    onset_lead_ms: float = 0.0          # extra backdating of an onset
    offset_lead_ms: float = 0.0         # extra backdating of an offset
    # holds and dips
    hold_min_s: float = 0.5             # silence at least this long = hold
    bridge_gap_s: float = 0.15          # a gap shorter than this inside one phase is bridged (0 = off)
    # inhale / exhale labelling
    spectral_label: bool = True         # False = strict alternation only
    ratio_boundary_db: float = 12.0     # low/high ratio above this = exhale
    onset_bias_db: float = 3.0          # pull towards the expected (alternating) label at the onset,
                                        # when only a few frames of evidence exist (a strong pull
                                        # backfires: unlabelled sounds break alternation)
    prior_bias_db: float = 3.0          # the weaker pull when the label is re-checked
    pacer_bias_db: float = 3.0          # onset pull towards the pacer's label, when a pacer
                                        # prior is set (replaces onset_bias_db; re-checks
                                        # then pull towards that label with prior_bias_db)
    label_frames: int = 15              # frames after onset in which a wrong guess is flipped
    flip_margin_db: float = 3.0         # evidence must beat the current label by this
    flip_until_end: bool = True         # also re-check once, when the phase ends
    # loudness as a second cue. Once both labels have finished phases, a phase's peak
    # level is placed between the typical inhale and exhale peaks and added to the
    # spectral score. Only used while exhales are louder than inhales by at least
    # `level_min_gap_db` (so it switches itself off on a mic where that is not true),
    # and not in the first `level_min_frames` of a phase, while the level is still ramping.
    level_weight_db: float = 0.0        # score (dB) for sitting at the typical exhale level (0 = off;
                                        # see BAND_DETECTOR_DESIGN.md for what the sweeps showed)
    level_min_frames: int = 5
    level_min_gap_db: float = 6.0
    level_in_switch: bool = True        # also use the level when judging a direct switch
    # direct inhale <-> exhale switches with no silence between them
    direct_switch: bool = True
    switch_frames: int = 4              # consecutive loud frames that must look like the other phase
    switch_margin_db: float = 6.0       # ... by this much beyond the ratio boundary
    # diagnostics
    level_hz: float = 20.0
    level_peak_alpha: float = 0.3
    meter_scale: float = 0.005


def _ratio_db(lo: float, hi: float) -> float:
    return 10.0 * math.log10(lo + 1e-18) - 10.0 * math.log10(hi + 1e-18)


class BandDetector:
    name = "band"

    def __init__(self, params: Optional[BandParams] = None):
        p = self.p = params or BandParams()
        self.sample_rate = p.sample_rate
        self.chunk_size = p.chunk_size

        self._frame_len = max(1, int(round(p.sample_rate * p.frame_ms / 1000)))
        self._frame_s = self._frame_len / p.sample_rate
        nyq = p.sample_rate / 2.0
        self._sos_lo = butter(4, [p.low_lo / nyq, min(p.low_hi / nyq, 0.99)],
                              btype="band", output="sos")
        self._sos_hi = butter(4, [p.high_lo / nyq, min(p.high_hi / nyq, 0.99)],
                              btype="band", output="sos")
        # Empty filters: sosfilt_zi() would start them in the steady state of a unit
        # step, which makes a loud burst at the start of the stream.
        self._zi_lo = np.zeros((self._sos_lo.shape[0], 2))
        self._zi_hi = np.zeros((self._sos_hi.shape[0], 2))
        self._buf_lo = np.zeros(0)
        self._buf_hi = np.zeros(0)

        self._a_att = 1.0 if p.attack_ms <= 0 else 1.0 - math.exp(-p.frame_ms / p.attack_ms)
        self._a_rel = 1.0 if p.release_ms <= 0 else 1.0 - math.exp(-p.frame_ms / p.release_ms)
        self._rise = p.floor_rise_db_per_s * self._frame_s
        self._level_every = max(1, round(1.0 / p.level_hz / self._frame_s))

        # Optional prior: a function of signal time that returns the label
        # ("inhale" / "exhale") expected there, or None. breath.py sets it to the
        # pacer's (unless --no-pacer-prior); it returns None while no pacer runs,
        # which means alternation only.
        self.prior = None

        self._n = 0                    # frames processed
        self._env: Optional[float] = None      # dB, fast attack / slow release
        self._env_on: Optional[float] = None   # dB, symmetric fast (used for onsets)
        self._floor: Optional[float] = None    # dB (None during warm-up)
        self._warm: list = []                  # frame levels seen during warm-up
        self._warm_frames = max(1, round(p.warmup_s / self._frame_s))
        self._active = False
        self._above_n = 0
        self._below_n = 0
        self._acc_lo = 0.0             # band energy summed over the frames of the current / pending sound
        self._acc_hi = 0.0
        self._phase: Optional[str] = None      # label of the current / last phase
        self._last_label: Optional[str] = None  # label the previous phase ended with
        self._expected: Optional[str] = None   # what alternation expected for this phase
        self._phase_from = 0.0
        self._offset_t: Optional[float] = None  # when the last sound ended (None while sounding)
        self._held = False
        self._peak_db = -200.0
        self._frames_in_phase = 0
        self._flipped = False
        self._checked_end = False
        self._sw_n = 0                 # consecutive frames that look like the other phase
        self._sw_lo = self._sw_hi = 0.0
        self._ref_peak: dict = {}      # per label: typical peak amplitude -> level 1.0
        self._ref_db: dict = {}        # per label: typical peak level (dB), for the loudness cue
        self._out: list = []
        self.display = (0.0, False, "")

    # ── public ────────────────────────────────────────────────────────────────

    def describe(self) -> list[str]:
        p = self.p
        return [
            f"bands={p.low_lo:g}-{p.low_hi:g}/{p.high_lo:g}-{p.high_hi:g} Hz  "
            f"frame={p.frame_ms:g} ms  attack/release={p.attack_ms:g}/{p.release_ms:g} ms",
            f"on/off=+{p.on_db:g}/+{p.off_db:g} dB  confirm={p.onset_confirm_frames}/"
            f"{p.offset_confirm_frames} frames  hold_after={p.hold_min_s:g}s  "
            f"labels={'spectral' if p.spectral_label else 'alternation'}",
        ]

    @property
    def meter_scale(self) -> float:
        rp = self._ref_peak
        return 1.5 * max(rp.values()) if rp else self.p.meter_scale

    def command(self, cmd: str, now: float) -> list:
        return []        # SPACE sync / flip keys are not supported yet

    def process(self, chunk: np.ndarray, now: float) -> list:
        self._out = []
        lo, self._zi_lo = sosfilt(self._sos_lo, chunk, zi=self._zi_lo)
        hi, self._zi_hi = sosfilt(self._sos_hi, chunk, zi=self._zi_hi)
        self._buf_lo = np.concatenate([self._buf_lo, lo])
        self._buf_hi = np.concatenate([self._buf_hi, hi])
        n = self._frame_len
        while len(self._buf_lo) >= n:
            fl, self._buf_lo = self._buf_lo[:n], self._buf_lo[n:]
            fh, self._buf_hi = self._buf_hi[:n], self._buf_hi[n:]
            self._frame(float(np.mean(fl ** 2)), float(np.mean(fh ** 2)), now)
        return self._out

    # ── helpers ───────────────────────────────────────────────────────────────

    def _assert(self, state, frm, now, kind, to=None, corrected=None, segment=None):
        self._out.append(Assertion(emitted_at=now, frm=frm, state=state, kind=kind,
                                   to=to, corrected=corrected, segment=segment))

    @staticmethod
    def _other(label: str) -> str:
        return EXHALE if label == INHALE else INHALE

    def _level_score(self, level_db: Optional[float], loud_only: bool = False) -> float:
        """Loudness evidence in dB: + towards exhale, - towards inhale, 0 when it
        cannot be judged (no level given, a label not seen yet, or exhales not
        clearly louder than inhales). `loud_only` keeps just the exhale-ward part:
        while a phase is still ramping up, a low level so far proves nothing."""
        p = self.p
        if level_db is None or p.level_weight_db <= 0:
            return 0.0
        ri, re = self._ref_db.get(INHALE), self._ref_db.get(EXHALE)
        if ri is None or re is None or re - ri < p.level_min_gap_db:
            return 0.0
        mid, half = (ri + re) / 2.0, (re - ri) / 2.0
        s = p.level_weight_db * max(-2.0, min(2.0, (level_db - mid) / half))
        return max(0.0, s) if loud_only else s

    def _decide(self, lo: float, hi: float, expected: Optional[str], bias: float,
                level_db: Optional[float] = None, loud_only: bool = False):
        """(label, score): the spectral label, nudged `bias` dB towards `expected`
        (the label alternation would give) and by loudness if `level_db` is given.
        score > 0 means exhale."""
        score = (_ratio_db(lo, hi) - self.p.ratio_boundary_db
                 + self._level_score(level_db, loud_only))
        if expected == EXHALE:
            score += bias
        elif expected == INHALE:
            score -= bias
        return (EXHALE if score > 0 else INHALE), score

    # ── phase bookkeeping ─────────────────────────────────────────────────────

    def _start_phase(self, label: str, frm: float, now: float, env: float) -> None:
        self._assert(label, frm, now, "start")
        self._phase = label
        self._phase_from = frm
        self._offset_t = None
        self._held = False
        self._peak_db = env
        self._frames_in_phase = self._above_n
        self._flipped = False
        self._checked_end = False
        self._sw_n, self._sw_lo, self._sw_hi = 0, 0.0, 0.0

    def _flip(self, now: float) -> None:
        self._phase = self._other(self._phase)
        self._flipped = True
        self._assert(self._phase, self._phase_from, now, "flip", corrected="auto")

    def _check_label(self, now: float, final: bool = False) -> None:
        """Re-judge the current phase's label from the evidence so far. `final` is
        the check made when the sound has ended, when the peak level is known."""
        if not self.p.spectral_label or self._flipped:
            return
        level = self._peak_db if self._frames_in_phase >= self.p.level_min_frames else None
        label, score = self._decide(self._acc_lo, self._acc_hi, self._expected,
                                    self.p.prior_bias_db, level, loud_only=not final)
        if label != self._phase and abs(score) >= self.p.flip_margin_db:
            self._flip(now)

    def _end_phase(self, now: float, offset_t: float) -> None:
        """The sound of the current phase ended at `offset_t`."""
        if self.p.flip_until_end and not self._checked_end:
            self._checked_end = True
            self._check_label(now, final=True)   # announced before the end, so it has the right name
        offset_t = max(offset_t, self._phase_from)
        peak = 10.0 ** (self._peak_db / 20.0)
        r = self._ref_peak.get(self._phase)
        self._ref_peak[self._phase] = peak if r is None else r + self.p.level_peak_alpha * (peak - r)
        rd = self._ref_db.get(self._phase)
        self._ref_db[self._phase] = (self._peak_db if rd is None
                                     else rd + self.p.level_peak_alpha * (self._peak_db - rd))
        self._assert(NONE, offset_t, now, "end", segment={"peak": peak})
        self._last_label = self._phase
        self._active = False
        self._offset_t = offset_t
        self._above_n = self._below_n = 0
        self._acc_lo = self._acc_hi = 0.0

    # ── per frame ─────────────────────────────────────────────────────────────

    def _frame(self, lo_ms: float, hi_ms: float, now: float) -> None:
        p = self.p
        self._n += 1
        t_end = self._n * self._frame_s
        raw_db = 10.0 * math.log10(lo_ms + hi_ms + 1e-12)
        x_db = max(raw_db, p.digital_silence_db)

        if self._floor is None:
            # Warm-up: no events. The floor starts as the median level of the first
            # `warmup_s` of real signal (a recording that begins with exact zeros
            # must not start the floor there).
            if raw_db < p.digital_silence_db and not self._warm:
                self._emit_frame(None, now)
                return
            self._warm.append(x_db)
            self._env = self._env_on = x_db
            if len(self._warm) >= self._warm_frames:
                self._floor = float(np.median(self._warm))
            self._emit_frame(self._env, now)
            return

        # Two envelopes: `env_on` is symmetric (a click is gone in a few frames, so it
        # cannot pass the onset confirmation); `env` falls slowly (steady offsets).
        self._env_on += self._a_att * (x_db - self._env_on)
        a = self._a_att if x_db > self._env else self._a_rel
        self._env += a * (x_db - self._env)
        env = self._env
        self._floor = min(env, self._floor + self._rise)
        self._detect(lo_ms, hi_ms, x_db, env, self._env_on, t_end, now)
        self._emit_frame(env, now)

    def _detect(self, lo_ms, hi_ms, x_db, env, env_on, t_end, now) -> None:
        p = self.p
        on_thr, off_thr = self._floor + p.on_db, self._floor + p.off_db

        if not self._active:
            if env_on > on_thr:
                self._above_n += 1
                self._acc_lo += lo_ms
                self._acc_hi += hi_ms
            else:
                self._above_n, self._acc_lo, self._acc_hi = 0, 0.0, 0.0
            if self._above_n >= p.onset_confirm_frames:
                self._onset(env, t_end, now)
            elif (self._phase is not None and not self._held and self._offset_t is not None
                    and t_end - self._offset_t >= p.hold_min_s):
                self._held = True
                self._assert(HOLD_IN if self._phase == INHALE else HOLD_OUT,
                             self._offset_t, now, "hold")
            return

        # sound in progress
        self._peak_db = max(self._peak_db, env)
        self._acc_lo += lo_ms
        self._acc_hi += hi_ms
        self._frames_in_phase += 1
        self._below_n = self._below_n + 1 if env < off_thr else 0
        if self._below_n >= p.offset_confirm_frames:
            self._end_phase(now, t_end - p.offset_confirm_frames * self._frame_s
                            - p.offset_lead_ms / 1000.0)
            return
        if self._frames_in_phase <= p.label_frames:
            self._check_label(now)
        # a change of spectrum in the first `label_frames` is a wrong guess (a flip), not a switch
        if p.spectral_label and p.direct_switch and self._frames_in_phase > p.label_frames:
            # "loud" is judged on the raw frame: a fading envelope stays above the
            # threshold for a few frames after the sound itself has stopped
            self._check_switch(lo_ms, hi_ms, x_db, x_db > on_thr, env, t_end, now)

    def _onset(self, env: float, t_end: float, now: float) -> None:
        p = self.p
        frm = t_end - self._above_n * self._frame_s - p.onset_lead_ms / 1000.0
        self._active, self._below_n = True, 0

        # a short gap inside one phase: the same phase resumes
        if (p.bridge_gap_s > 0 and self._phase is not None and self._offset_t is not None
                and frm - self._offset_t <= p.bridge_gap_s):
            same = True
            if p.spectral_label:
                label, _ = self._decide(self._acc_lo, self._acc_hi, None, 0.0)
                same = label == self._phase
            if same:
                self._offset_t = None
                self._frames_in_phase += self._above_n
                self._peak_db = max(self._peak_db, env)
                self._assert(self._phase, frm, now, "resume")
                return

        self._expected = None if self._last_label is None else self._other(self._last_label)
        bias = p.onset_bias_db
        expected = self.prior(frm) if self.prior is not None else None
        if expected is not None:
            # the pacer's label replaces alternation's, here and in the re-checks
            self._expected, bias = expected, p.pacer_bias_db
        if p.spectral_label:
            label, _ = self._decide(self._acc_lo, self._acc_hi, self._expected, bias)
        else:
            label = self._expected or INHALE
        self._start_phase(label, frm, now, env)

    def _check_switch(self, lo_ms: float, hi_ms: float, x_db: float, loud: bool, env: float,
                      t_end: float, now: float) -> None:
        """Inhale flowing straight into exhale (or back) with no silence between.

        Judged frame by frame, and only on frames that are clearly above the floor:
        the quiet tail of a fading sound is mostly noise and says nothing about its
        spectrum. Loudness counts too: a switch to exhale needs an exhale-like level."""
        p = self.p
        d = _ratio_db(lo_ms, hi_ms) - p.ratio_boundary_db
        if p.level_in_switch:
            d += self._level_score(x_db)
        crossed = loud and ((d > p.switch_margin_db) if self._phase == INHALE
                            else (d < -p.switch_margin_db))
        if not crossed:
            self._sw_n, self._sw_lo, self._sw_hi = 0, 0.0, 0.0
            return
        self._sw_n += 1
        self._sw_lo += lo_ms
        self._sw_hi += hi_ms
        if self._sw_n < p.switch_frames:
            return
        n, lo, hi = self._sw_n, self._sw_lo, self._sw_hi
        frm = t_end - n * self._frame_s
        new = self._other(self._phase)
        self._end_phase(now, frm)
        self._active = True
        self._below_n = 0
        self._expected = new
        self._acc_lo, self._acc_hi, self._above_n = lo, hi, n
        self._start_phase(new, frm, now, env)
        self._flipped = True            # the switch was already decided from the spectrum

    # ── diagnostics ───────────────────────────────────────────────────────────

    def _emit_frame(self, env: Optional[float], now: float) -> None:
        p = self.p
        amp = 0.0 if env is None else 10.0 ** (env / 20.0)
        if self._floor is None:
            level, on_thr, off_thr = 0.0, None, None
        else:
            off_lin = 10.0 ** ((self._floor + p.off_db) / 20.0)
            on_lin = 10.0 ** ((self._floor + p.on_db) / 20.0)
            ref = (self._ref_peak.get(self._phase)
                   or next(iter(self._ref_peak.values()), on_lin * 4))
            level = (amp - off_lin) / max(ref - off_lin, 1e-12)
            on_thr, off_thr = round(on_lin, 7), round(off_lin, 7)
        level = min(max(level, 0.0), 2.0)
        if self._phase is None:
            label = "waiting"
        elif self._active:
            label = self._phase.upper()
        elif self._held:
            label = "HOLD (" + ("full" if self._phase == INHALE else "empty") + ")"
        else:
            label = self._phase.upper() + " (pause)"
        self.display = (amp, False, label)
        if self._n % self._level_every == 0:
            self._out.append(Frame(t=now, level=round(level, 3), amplitude=round(amp, 6),
                                   active=bool(self._active), speech=False,
                                   on_thr=on_thr, off_thr=off_thr))
