"""
recorder.py - microphone capture that timestamps key events on the audio
clock (labeling/DESIGN.md, "Live marking").

Key times are counted in recorded samples, not read from the browser's or the
OS clock, so labels line up with the saved WAV. Between audio blocks the time
is interpolated with the monotonic clock, capped at one block, so the error
is at most one block (about 32 ms at the defaults). That is small next to
human reaction lag, which the reaction-lag offset removes.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from labeling.marking import KeyEvent


class Recorder:
    def __init__(self, sample_rate: int = 16000, device=None, block: int = 512):
        self.sample_rate = sample_rate
        self.device = device
        self.block = block
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._frames = 0
        self._last_cb = 0.0
        self._events: list[KeyEvent] = []
        self._stream = None

    @property
    def running(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        import sounddevice as sd            # imported late: tests don't need it
        if self._stream is not None:
            raise RuntimeError("already recording")
        self._chunks, self._frames, self._events = [], 0, []
        self._last_cb = time.monotonic()

        def callback(indata, frames, time_info, status):
            with self._lock:
                self._chunks.append(indata[:, 0].copy())
                self._frames += frames
                self._last_cb = time.monotonic()

        self._stream = sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32",
            blocksize=self.block, device=self.device, callback=callback)
        self._stream.start()

    def now(self) -> float:
        """Seconds of audio recorded so far, interpolated within a block."""
        with self._lock:
            extra = min(time.monotonic() - self._last_cb,
                        self.block / self.sample_rate)
            return self._frames / self.sample_rate + max(0.0, extra)

    def mark(self, label, down: bool) -> float:
        """Record a key event now; returns its time on the audio clock."""
        t = self.now()
        with self._lock:
            self._events.append(KeyEvent(t, label, down))
        return t

    def recent(self, seconds: float) -> tuple[np.ndarray, float]:
        """The last `seconds` of audio recorded so far (less at the start) and
        the audio time at which it ends. Used for the live waveform."""
        need = max(1, int(seconds * self.sample_rate))
        with self._lock:
            parts, got = [], 0
            for chunk in reversed(self._chunks):
                parts.append(chunk)
                got += len(chunk)
                if got >= need:
                    break
            frames = self._frames
        end = frames / self.sample_rate
        if not parts:
            return np.zeros(0, dtype=np.float32), end
        return np.concatenate(parts[::-1])[-need:], end

    def events(self) -> list[KeyEvent]:
        with self._lock:
            return list(self._events)

    def stop(self) -> tuple[np.ndarray, list[KeyEvent]]:
        """Stop capturing; return (mono float32 audio, key events)."""
        if self._stream is None:
            raise RuntimeError("not recording")
        self._stream.stop()
        self._stream.close()
        self._stream = None
        with self._lock:
            audio = (np.concatenate(self._chunks) if self._chunks
                     else np.zeros(0, dtype=np.float32))
            return audio, list(self._events)
