"""
runlog.py - the per-(recording, detector) JSONL log written by replay and
read by scoring.

Lines:  {"type": "meta", ...}  then the detector outputs in emission order
(`assert`, `phase`, `frame`), then {"type": "end", "duration_s": ...}.
"""

from __future__ import annotations

import json


def write_log(path: str, meta: dict, outputs: list, duration_s: float,
              frames: bool = True) -> None:
    with open(path, "w") as f:
        f.write(json.dumps({"type": "meta", **meta}) + "\n")
        for o in outputs:
            d = o.to_dict()
            if d["type"] == "frame" and not frames:
                continue
            f.write(json.dumps(d) + "\n")
        f.write(json.dumps({"type": "end", "duration_s": duration_s}) + "\n")


def read_log(path: str) -> dict:
    """Return {"meta", "assertions", "frames", "phases", "duration_s"}."""
    meta, end = {}, None
    assertions, frames, phases = [], [], []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            t = d["type"]
            if t == "meta":
                meta = d
            elif t == "assert":
                assertions.append(d)
            elif t == "frame":
                frames.append(d)
            elif t == "phase":
                phases.append(d)
            elif t == "end":
                end = d["duration_s"]
    if end is None:
        raise ValueError(f"{path}: log has no 'end' line (run was cut short?)")
    return {"meta": meta, "assertions": assertions, "frames": frames,
            "phases": phases, "duration_s": end}
