"""
control.py - turns the pacer on, off and between sequences, and builds the
pacer messages (pacer_start, pacer, pacer_stop, pacer_match) that Sinks sends.

With the pacer off nothing here produces output, and `prior()` returns None,
so breath.py behaves exactly as it does without a pacer.
"""

from __future__ import annotations

import collections
import sys
from typing import Optional

from core.model import Assertion
from pacer.match import PacerMatch
from pacer.schedule import Pacer
from pacer.sequences import Sequence, SequenceError, find, load_sequences


def _r(x, nd=3):
    return None if x is None else round(x, nd)


def _run_remaining(steps, k: int) -> float:
    """Seconds of breathing left in the run of same-direction steps that step `k`
    starts or continues, counting step k itself: consecutive inhales (or exhales),
    with holds allowed between them, cycling round the sequence. For a hold it is
    the run it sits in (0 if no further step of that direction follows). Lets a
    display spread one lean over the whole run, e.g. a double inhale."""
    n = len(steps)
    direction = next((steps[(k + i) % n][0] for i in range(n)
                      if steps[(k + i) % n][0] in ("inhale", "exhale")), None)
    total = 0.0
    for i in range(n):
        state, s = steps[(k + i) % n]
        if state == direction:
            total += s
        elif state not in ("hold_in", "hold_out"):
            break
    return total


class PacerController:
    def __init__(self, t0: float = 0.0, path: Optional[str] = None, prior: bool = False,
                 grace_s: float = 0.5, settle_s: float = 2.0, window_cycles: int = 10,
                 decay: float = 0.8):
        """t0: added to event timestamps, like Derive's (wall-clock start of a
        live session, 0.0 for files). prior: whether the detector is following
        the pacer (reported on pacer_start / pacer_match)."""
        self.t0, self.path, self.prior_enabled = t0, path, prior
        self.match_opts = dict(grace_s=grace_s, settle_s=settle_s,
                               window_cycles=window_cycles, decay=decay)
        self._sequences: Optional[dict] = None
        self.pacer: Optional[Pacer] = None
        self.match: Optional[PacerMatch] = None
        self.last_id: Optional[str] = None
        # every detector assertion so far (bounded): the match metric rebuilds
        # the corrected timeline from these
        self.assertions = collections.deque(maxlen=5000)

    # ── sequences ────────────────────────────────────────────────────────────

    @property
    def sequences(self) -> dict[str, Sequence]:
        if self._sequences is None:
            self._sequences = load_sequences(self.path)
        return self._sequences

    def find(self, sid: str) -> Sequence:
        return find(self.sequences, sid)

    @property
    def active(self) -> bool:
        return self.pacer is not None

    # ── control ──────────────────────────────────────────────────────────────

    def start(self, sid: str, now: float) -> list[dict]:
        """Start sequence `sid` at `now` (a running pacer is stopped first, with
        reason "switch"). Raises SequenceError for an unknown id or bad file."""
        seq = self.find(sid)
        msgs = self.stop(now, reason="switch") if self.active else []
        self.pacer = Pacer(seq, now)
        self.match = PacerMatch(self.pacer, self.assertions, **self.match_opts)
        self.last_id = seq.id
        msgs.append({"event": "pacer_start", "timestamp": self._ts(now),
                     "sequence": seq.id, "name": seq.name,
                     "description": seq.description,
                     "steps": seq.to_dict()["steps"], "cycle_s": seq.cycle_s,
                     "prior": self.prior_enabled})
        return msgs + self.tick(now)

    def stop(self, now: float, reason: str = "stop") -> list[dict]:
        if not self.active:
            return []
        msg = {"event": "pacer_stop", "timestamp": self._ts(now),
               "sequence": self.pacer.seq.id, "reason": reason}
        self.pacer = self.match = None
        return [msg]

    def toggle(self, now: float) -> list[dict]:
        """Off -> on with the last sequence used (else the first in the file)."""
        if self.active:
            return self.stop(now)
        sid = self.last_id or next(iter(self.sequences.values())).id
        return self.start(sid, now)

    def command(self, cmd: dict, now: float) -> list[dict]:
        """A pacer command from the keyboard or a WebSocket client:
        {"cmd": "pacer", "sequence": ID} | {"cmd": "pacer_stop"} | {"cmd": "pacer_toggle"}.
        Errors (unknown id, bad file) are reported on stderr, never raised."""
        try:
            c = cmd.get("cmd")
            if c == "pacer":
                return self.start(str(cmd.get("sequence") or self.last_id
                                      or next(iter(self.sequences.values())).id), now)
            if c == "pacer_stop":
                return self.stop(now)
            if c == "pacer_toggle":
                return self.toggle(now)
        except SequenceError as e:
            print(f"\n[pacer] {e}", file=sys.stderr)
        return []

    # ── per chunk ────────────────────────────────────────────────────────────

    def observe(self, outputs: list) -> None:
        """Record the detector's assertions (always, so a pacer started later
        knows the state of the breath at its start)."""
        for o in outputs:
            if isinstance(o, Assertion):
                self.assertions.append(o.to_dict())

    def tick(self, now: float) -> list[dict]:
        """Pacer step changes due by `now`, then any cycle scores now due."""
        if not self.active:
            return []
        seq = self.pacer.seq
        msgs = [{"event": "pacer", "timestamp": self._ts(st.t), "state": st.state,
                 "duration_s": st.duration_s, "step": st.step, "cycle": st.cycle,
                 "run_remaining_s": _run_remaining(seq.steps, st.step),
                 "sequence": seq.id}
                for st in self.pacer.advance(now)]
        for res in self.match.update(now):
            msgs.append({"event": "pacer_match", "timestamp": self._ts(now),
                         "sequence": seq.id, "cycle": res["cycle"],
                         "agreement": _r(res["agreement"]),
                         "agreement_last": _r(res["agreement_last"]),
                         "lag_s": _r(res["lag_s"]), "cycles": res["cycles"],
                         "pacer_bpm": round(60.0 / seq.cycle_s, 2),
                         "prior": self.prior_enabled})
        return msgs

    def prior(self, t: float) -> Optional[str]:
        """The label the pacer expects at signal time t, for detectors that use
        a prior (None when the pacer is off or the prior is not enabled)."""
        if not self.prior_enabled or self.pacer is None:
            return None
        return self.pacer.expected_label(t)

    def _ts(self, t: float) -> float:
        return round(self.t0 + t, 3)


def parse_cmd(text: str):
    """--cmd / plain-text command -> str (detector command) or dict (pacer):
    "pacer=box", "pacer_stop", "pacer_toggle"; anything else is unchanged."""
    text = text.strip()
    if text.startswith("pacer="):
        return {"cmd": "pacer", "sequence": text.split("=", 1)[1]}
    if text in ("pacer", "pacer_stop", "pacer_toggle"):
        return {"cmd": text}
    return text
