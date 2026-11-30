"""
sequences.py - load and check pacer sequences from a JSON file.

The file holds a list of sequences (see sequences.json next to this file):

    {"sequences": [
        {"id": "a52", "name": "A52", "description": "...",
         "steps": [{"state": "inhale", "s": 5}, {"state": "exhale", "s": 5},
                   {"state": "hold_out", "s": 2}]},
        ...
    ]}

`id` is how a sequence is chosen (--pacer, the WebSocket "pacer" command);
lookups ignore case. Each step's `state` is inhale, exhale, hold_in or
hold_out and `s` its length in seconds.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from core.model import EXHALE, HOLD_IN, HOLD_OUT, INHALE

STEP_STATES = (INHALE, EXHALE, HOLD_IN, HOLD_OUT)
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sequences.json")


class SequenceError(ValueError):
    pass


@dataclass(frozen=True)
class Sequence:
    id: str
    name: str
    description: str
    steps: tuple            # ((state, seconds), ...)

    @property
    def cycle_s(self) -> float:
        return sum(s for _, s in self.steps)

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "description": self.description,
                "steps": [{"state": st, "s": s} for st, s in self.steps]}


def parse_sequences(data, source: str = "<sequences>") -> dict[str, Sequence]:
    """Check the decoded JSON; return {lower-case id: Sequence} in file order."""
    if not isinstance(data, dict) or not isinstance(data.get("sequences"), list):
        raise SequenceError(f"{source}: expected an object with a \"sequences\" list")
    out: dict[str, Sequence] = {}
    for i, entry in enumerate(data["sequences"]):
        where = f"{source}: sequence #{i + 1}"
        if not isinstance(entry, dict):
            raise SequenceError(f"{where}: expected an object")
        sid = entry.get("id")
        if not isinstance(sid, str) or not sid.strip():
            raise SequenceError(f"{where}: missing \"id\"")
        sid = sid.strip()
        where = f"{source}: sequence {sid!r}"
        if sid.lower() in out:
            raise SequenceError(f"{where}: duplicate id")
        steps = entry.get("steps")
        if not isinstance(steps, list) or not steps:
            raise SequenceError(f"{where}: \"steps\" must be a non-empty list")
        parsed = []
        for j, step in enumerate(steps):
            if not isinstance(step, dict):
                raise SequenceError(f"{where}, step {j + 1}: expected an object")
            state, secs = step.get("state"), step.get("s")
            if state not in STEP_STATES:
                raise SequenceError(f"{where}, step {j + 1}: state {state!r} is not one of "
                                    f"{', '.join(STEP_STATES)}")
            if (isinstance(secs, bool) or not isinstance(secs, (int, float))
                    or not secs > 0 or secs != secs or secs == float("inf")):
                raise SequenceError(f"{where}, step {j + 1}: \"s\" must be a number > 0")
            parsed.append((state, float(secs)))
        if not any(st in (INHALE, EXHALE) for st, _ in parsed):
            raise SequenceError(f"{where}: needs at least one inhale or exhale step")
        out[sid.lower()] = Sequence(id=sid, name=str(entry.get("name", sid)),
                                    description=str(entry.get("description", "")),
                                    steps=tuple(parsed))
    if not out:
        raise SequenceError(f"{source}: no sequences")
    return out


def load_sequences(path: str | None = None) -> dict[str, Sequence]:
    path = path or DEFAULT_PATH
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except OSError as e:
        raise SequenceError(f"{path}: {e.strerror or e}") from None
    except json.JSONDecodeError as e:
        raise SequenceError(f"{path}: invalid JSON ({e})") from None
    return parse_sequences(data, source=path)


def find(sequences: dict[str, Sequence], sid: str) -> Sequence:
    try:
        return sequences[sid.strip().lower()]
    except KeyError:
        raise SequenceError(f"unknown pacer sequence {sid!r}; choices: "
                            f"{', '.join(s.id for s in sequences.values())}") from None
