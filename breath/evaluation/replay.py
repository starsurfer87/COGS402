#!/usr/bin/env python3
"""
replay.py - stream a recording through a detector as if it were live audio
and save everything the detector emitted.

The recording is cut into the same 256-sample chunks used live and fed to a
freshly built detector one chunk at a time; the detector never sees audio
that has not "arrived" yet. Detectors use only the audio clock, so replay can
run faster than realtime and still match live behaviour.

Usage (from the breath/ folder):
    python evaluation/replay.py --audio rec.wav --detector energy --out run.jsonl
    python evaluation/replay.py --audio rec.m4a --param hold_min_s=1.0
    python evaluation/replay.py --audio rec.wav --cmd 4.2:inhale --cmd 31.5:flip
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detectors import (load_param_file, make_detector,     # noqa: E402,F401
                       parse_overrides)
from evaluation.runlog import write_log                   # noqa: E402
from sources import load_audio, to_rate                   # noqa: E402


def load_overrides(param_file, params: dict, detectors, grid=()) -> list[dict]:
    """The settings evaluate.py and sweep.py run: --param-file, then `params`
    (from --param) over it, then each combination in `grid` over both. Raises
    ValueError, before anything is replayed, if any detector lacks any of the
    parameters or a value cannot be read."""
    base = load_param_file(param_file) if param_file else {}
    base.update(params)
    settings = [{**base, **combo} for combo in (grid or [{}])]
    for name in detectors:
        for overrides in settings:
            make_detector(name, dict(overrides))
    return settings


def replay(det, audio, commands=()):
    """Feed `audio` (mono float32 at det.sample_rate) to `det` chunk by chunk.

    commands: iterable of (file_time_s, "inhale" | "flip"), injected before
    the first chunk that starts at or after that time. Returns the list of
    detector outputs in emission order.

    Each chunk is stamped with the time at its END (audio received so far).
    """
    sr, chunk = det.sample_rate, det.chunk_size
    pending = sorted(commands)
    outputs: list = []
    for i in range(0, len(audio) - chunk + 1, chunk):
        while pending and pending[0][0] <= i / sr:
            t, cmd = pending.pop(0)
            outputs += det.command(cmd, i / sr)
        outputs += det.process(audio[i:i + chunk], (i + chunk) / sr)
    return outputs


def replay_file(audio_path, detector_name, overrides=None, commands=(),
                out_path=None, frames=True):
    """Load a recording, replay it, and (optionally) write the run log.
    Returns (outputs, meta, duration_s)."""
    det = make_detector(detector_name, overrides)
    data, file_sr = load_audio(audio_path)
    data = to_rate(data, file_sr, det.sample_rate)
    duration = len(data) / det.sample_rate
    outputs = replay(det, data, commands)
    p = getattr(det, "p", None)
    meta = {"detector": det.name, "audio": os.path.abspath(audio_path),
            "sample_rate": det.sample_rate, "chunk_size": det.chunk_size,
            "overrides": overrides or {}, "commands": [list(c) for c in commands],
            "params": dataclasses.asdict(p) if dataclasses.is_dataclass(p) else {}}
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        write_log(out_path, meta, outputs, duration, frames=frames)
    return outputs, meta, duration


def parse_commands(items):
    cmds = []
    for item in items or []:
        t, _, c = item.partition(":")
        if c not in ("inhale", "flip"):
            raise SystemExit(f"--cmd expects TIME:inhale or TIME:flip, got {item!r}")
        cmds.append((float(t), c))
    return cmds


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True, help="recording (.wav, .m4a, .mp4 ...)")
    ap.add_argument("--detector", default="band",
                    help="detector to run (default: band)")
    ap.add_argument("--out", help="run log to write (default: <audio>.<detector>.jsonl)")
    ap.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                    help="override a detector parameter (repeatable)")
    ap.add_argument("--cmd", action="append", default=[], metavar="TIME:CMD",
                    help="inject a user command at a file time (repeatable)")
    ap.add_argument("--no-frames", action="store_true",
                    help="leave the ~20 Hz diagnostic frames out of the log")
    args = ap.parse_args()
    out = args.out or f"{os.path.splitext(args.audio)[0]}.{args.detector}.jsonl"
    outputs, meta, dur = replay_file(args.audio, args.detector,
                                     parse_overrides(args.param),
                                     parse_commands(args.cmd), out,
                                     frames=not args.no_frames)
    n_assert = sum(1 for o in outputs if o.to_dict()["type"] == "assert")
    print(f"[replay] {meta['detector']}: {dur:.1f} s of audio, "
          f"{n_assert} assertions -> {out}")


if __name__ == "__main__":
    main()
