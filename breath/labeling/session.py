"""
session.py - the state behind the labeling server: one recording, its labels,
and (in record mode) the live recorder. No HTTP in here, so it is testable.

Audio is always read with sources.load_audio, so the time axis is exactly the
one the evaluator uses (t = 0 is the first decoded sample, duration is
len / sample rate). Recordings made here are written as 16-bit WAV and then
read back through the same path.
"""

from __future__ import annotations

import io
import os
import threading

import numpy as np

from annotations import AnnotationError, Segment
from labeling.holds import DEFAULT_HOLD_MIN, derive_holds, split_holds
from labeling.labels_io import labels_path_for, read_labels, save_labels
from labeling.marking import DEFAULT_LAG, events_to_segments
from labeling.recorder import Recorder
from sources import load_audio

BREATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RECORDINGS = os.path.join(BREATH, "data", "recordings")
MARK_LABELS = ("inhale", "exhale")                 # keys held while recording
EDIT_LABELS = ("inhale", "exhale", "ignore")       # what the editor can place
MIN_HOLD_LIMIT = 0.1                               # smallest allowed hold_min


class SessionError(Exception):
    """A problem to show the user; carries an HTTP status."""
    def __init__(self, message: str, status: int = 400, problems=None):
        super().__init__(message)
        self.status = status
        self.problems = problems or []


def _wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    from scipy.io import wavfile
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    wavfile.write(buf, sr, pcm)
    return buf.getvalue()


def compute_peaks(audio: np.ndarray, sr: int, t0: float, t1: float, bins: int
                  ) -> tuple[list[float], list[float]]:
    """Min and max sample value in each of `bins` equal slices of [t0, t1]."""
    i0 = max(0, int(t0 * sr))
    i1 = min(len(audio), int(np.ceil(t1 * sr)))
    if i1 <= i0 or bins < 1:
        return [], []
    seg = audio[i0:i1]
    edges = np.linspace(0, len(seg), bins + 1).astype(int)[:-1]
    edges = np.minimum(edges, len(seg) - 1)
    lo = np.minimum.reduceat(seg, edges)
    hi = np.maximum.reduceat(seg, edges)
    return np.round(lo, 3).tolist(), np.round(hi, 3).tolist()


class Session:
    def __init__(self, audio_path: str | None = None, record_name: str | None = None,
                 recordings_dir: str = DEFAULT_RECORDINGS, sample_rate: int = 16000,
                 device=None, hold_min: float = DEFAULT_HOLD_MIN):
        self.lock = threading.Lock()
        self.audio = np.zeros(0, dtype=np.float32)
        self.sr = sample_rate
        self.hold_min = self._check_hold_min(hold_min)
        self.audio_path: str | None = None
        self.labels_path: str | None = None
        self.segs: list[Segment] = []       # inhale / exhale / ignore (editable)
        self.holds: list[Segment] = []      # inferred from segs, never edited
        self.notice = ""
        self.problems: list[str] = []
        self._wav: bytes = b""
        self.recorder: Recorder | None = None
        self.record_path: str | None = None
        self._device = device
        self._record_rate = sample_rate
        if record_name:
            self.record_path = os.path.join(recordings_dir, record_name + ".wav")
        if audio_path:
            self.load(audio_path)

    # ---- state ---------------------------------------------------------
    @property
    def mode(self) -> str:
        return "record" if self.record_path else "edit"

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sr if self.sr else 0.0

    def load(self, path: str) -> None:
        self.audio, self.sr = load_audio(path)
        self.audio_path = path
        self.labels_path = labels_path_for(path)
        self._wav = _wav_bytes(self.audio, self.sr)
        self._read_labels_file()

    def _read_labels_file(self) -> None:
        """Load the labels file. Holds in it are not editable: they are set
        aside and re-inferred, and the user is told if that changes them."""
        segs, self.problems = read_labels(self.labels_path, self.duration)
        self.segs, in_file = split_holds(segs)
        self.holds = derive_holds(self.segs, self.hold_min)
        self.notice = ""
        if _times(in_file) != _times(self.holds):
            self.notice = (f"Holds are inferred from gaps of at least {self.hold_min:g} s "
                           "between inhales and exhales. The holds in this file are "
                           "different, and saving will replace them.")

    @staticmethod
    def _check_hold_min(value) -> float:
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise SessionError("minimum hold length must be a number")
        if value < MIN_HOLD_LIMIT:
            raise SessionError(f"minimum hold length must be at least {MIN_HOLD_LIMIT} s")
        return value

    def info(self) -> dict:
        return {
            "mode": self.mode,
            "name": os.path.basename(self.audio_path) if self.audio_path else None,
            "labels_file": os.path.basename(self.labels_path) if self.labels_path else None,
            "duration": self.duration,
            "sample_rate": self.sr,
            "recording": self.recorder is not None and self.recorder.running,
            "can_record": self.record_path is not None and self.audio_path is None,
            "default_lag": DEFAULT_LAG,
            "hold_min": self.hold_min,
        }

    def labels(self) -> dict:
        return {"segments": [s.__dict__ for s in self.segs],
                "holds": [s.__dict__ for s in self.holds],
                "problems": self.problems, "notice": self.notice}

    def wav(self) -> bytes:
        return self._wav

    def peaks(self, t0: float, t1: float, bins: int) -> dict:
        lo, hi = compute_peaks(self.audio, self.sr, t0, t1, min(max(bins, 1), 8000))
        return {"min": lo, "max": hi}

    # ---- editing -------------------------------------------------------
    @staticmethod
    def _parse_items(items) -> list[Segment]:
        """Segments from the editor. Only inhale / exhale / ignore are taken;
        holds are always re-inferred, so any sent are dropped."""
        try:
            segs = [Segment(float(i["start"]), float(i["end"]), str(i["label"]))
                    for i in items]
        except (KeyError, TypeError, ValueError) as e:
            raise SessionError(f"bad segment list: {e}")
        segs, _ = split_holds(segs)
        for s in segs:
            if s.label not in EDIT_LABELS:
                raise SessionError(f"unknown label {s.label!r}")
        return segs

    def preview_holds(self, items: list[dict], hold_min=None) -> list[dict]:
        """Holds that would be inferred for these segments (nothing is saved)."""
        hold_min = self._check_hold_min(self.hold_min if hold_min is None else hold_min)
        return [s.__dict__ for s in derive_holds(self._parse_items(items), hold_min)]

    def set_labels(self, items: list[dict], hold_min=None) -> list[dict]:
        """Validate and save the segments together with their inferred holds.
        Returns the holds."""
        if not self.labels_path:
            raise SessionError("no recording is loaded")
        hold_min = self._check_hold_min(self.hold_min if hold_min is None else hold_min)
        segs = self._parse_items(items)
        holds = derive_holds(segs, hold_min)
        try:
            save_labels(self.labels_path, segs + holds, self.duration)
        except AnnotationError as e:
            raise SessionError("labels were not saved", problems=e.problems)
        self.hold_min = hold_min
        self.segs = sorted(segs, key=lambda s: (s.start, s.end))
        self.holds = holds
        self.problems, self.notice = [], ""
        return [s.__dict__ for s in holds]

    # ---- recording -----------------------------------------------------
    def start_recording(self) -> None:
        if not self.record_path:
            raise SessionError("server was not started with --record")
        if self.audio_path is not None or os.path.exists(self.record_path):
            raise SessionError(f"{os.path.basename(self.record_path)} already exists; "
                               "choose another --record name", status=409)
        if self.recorder is not None and self.recorder.running:
            raise SessionError("already recording", status=409)
        os.makedirs(os.path.dirname(self.record_path), exist_ok=True)
        rec = Recorder(self._record_rate, self._device)
        try:
            rec.start()
        except Exception as e:                      # no mic, device busy ...
            raise SessionError(f"could not open the microphone: {e}", status=500)
        self.recorder = rec

    def mark(self, label, down: bool) -> float:
        rec = self.recorder                  # read once: stop may clear it
        if rec is None or not rec.running:
            raise SessionError("not recording", status=409)
        if label is not None and label not in MARK_LABELS:
            raise SessionError(f"unknown label {label!r}")
        return rec.mark(label, bool(down))

    def stop_recording(self, lag_start: float = DEFAULT_LAG,
                       lag_end: float = DEFAULT_LAG, hold_min=None) -> None:
        if self.recorder is None or not self.recorder.running:
            raise SessionError("not recording", status=409)
        if hold_min is not None:                     # validate before stopping
            self.hold_min = self._check_hold_min(hold_min)
        audio, events = self.recorder.stop()
        self.recorder = None
        if len(audio) == 0:
            raise SessionError("nothing was recorded", status=500)
        with open(self.record_path, "wb") as f:
            f.write(_wav_bytes(audio, self._record_rate))
        self.load(self.record_path)                  # same path as any file
        draft = events_to_segments(events, self.duration, lag_start, lag_end)
        save_labels(self.labels_path, draft + derive_holds(draft, self.hold_min),
                    self.duration)
        self._read_labels_file()


def _times(segs: list[Segment]) -> list[tuple[float, float, str]]:
    return sorted((round(s.start, 3), round(s.end, 3), s.label) for s in segs)
