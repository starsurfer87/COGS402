"""
sources.py - audio input and console helpers shared by every detector.

* load_audio    read any audio file as mono float32 (WAV via scipy; .m4a,
                .mp4, .mp3 ... via ffmpeg)
* to_rate       resample to the detector's sample rate
* find_ffmpeg   locate ffmpeg, including inside an inactive conda env
* disable_quickedit   Windows console fix used by live mode
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import numpy as np


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    # A conda env keeps ffmpeg in Library/bin (Windows) or bin, which is not
    # on PATH unless the env is activated.
    for sub in (("Library", "bin"), ("bin",), ("Scripts",)):
        for name in ("ffmpeg.exe", "ffmpeg"):
            p = os.path.join(sys.prefix, *sub, name)
            if os.path.exists(p):
                return p
    raise RuntimeError("ffmpeg not found; it is needed to read non-WAV audio. "
                       "Install it (e.g. in the conda env) or convert to WAV.")


def load_audio(path: str) -> tuple[np.ndarray, int]:
    """Read an audio file; return (mono float32 samples in [-1, 1], sample rate).

    WAV files are read with scipy. Anything else (m4a, mp4, mp3, ogg ...) is
    decoded with ffmpeg, which also accepts video files and uses their first
    audio stream.
    """
    if path.lower().endswith(".wav"):
        from scipy.io import wavfile
        sr, data = wavfile.read(path)
        # Scale integer samples to +-1 *before* mixing channels down.
        if np.issubdtype(data.dtype, np.integer):
            data = data / float(np.iinfo(data.dtype).max)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return data.astype(np.float32), int(sr)

    ffmpeg = find_ffmpeg()
    # Ask ffmpeg for the native rate, then decode to raw 32-bit float mono.
    ffprobe = os.path.join(os.path.dirname(ffmpeg),
                           "ffprobe.exe" if ffmpeg.lower().endswith(".exe") else "ffprobe")
    probe = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True)
    sr = int(probe.stdout.strip().split(",")[0])
    proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", path, "-vn", "-map", "0:a:0", "-ac", "1",
         "-f", "f32le", "pipe:1"],
        capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype="<f4").copy(), sr


def to_rate(data: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """Resample mono float32 audio to target_sr (no-op if already there)."""
    if sr == target_sr:
        return data
    from scipy.signal import resample_poly
    return resample_poly(data, target_sr, sr).astype(np.float32)


def disable_quickedit():
    """Windows console: disable QuickEdit; returns a function that restores it.

    In the classic Windows console, clicking the window starts a text
    selection and every console write then BLOCKS until the selection is
    cleared, which freezes detection while the mic keeps buffering.
    """
    if sys.platform != "win32":
        return lambda: None
    try:
        import ctypes
        k32  = ctypes.windll.kernel32
        h    = k32.GetStdHandle(-10)            # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if not k32.GetConsoleMode(h, ctypes.byref(mode)):
            return lambda: None
        old = mode.value
        k32.SetConsoleMode(h, (old | 0x80) & ~0x40)   # EXTENDED_FLAGS on, QUICK_EDIT off
        return lambda: k32.SetConsoleMode(h, old)
    except Exception:
        return lambda: None
