"""
model.py - the data types detectors emit (see DESIGN_SPEC.md sections 1-2).

A detector turns audio chunks into a list of outputs:

* Assertion - "from signal time `frm`, the state is `state`" (scored)
* PhaseHint - the detector's own inhale/exhale bookkeeping changed without a
              state change (not scored; lets the derive layer stay in step)
* Frame     - ~20 Hz diagnostics for plots and the browser pages (not scored)

All times are seconds on the audio clock (0.0 = first sample).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# States a detector may assert
INHALE, EXHALE, HOLD_IN, HOLD_OUT, NONE = (
    "inhale", "exhale", "hold_in", "hold_out", "none")
STATES = (INHALE, EXHALE, HOLD_IN, HOLD_OUT, NONE)

# Assertion kinds. They tell the derive layer which legacy event, if any,
# an assertion corresponds to; scoring ignores them.
#   start   a new breath phase began            -> inhale / exhale event
#   resume  the same phase's sound resumed      -> no event
#   end     the sound ended (state becomes none)-> inhale_end / exhale_end event
#   hold    silence became a hold               -> hold_in / hold_out event
#   flip    the current label was corrected     -> event with "corrected"
#   revise  extra relabelling done by a flip    -> no event
KINDS = ("start", "resume", "end", "hold", "flip", "revise")


@dataclass
class Assertion:
    emitted_at: float            # stream time: when the detector said it
    frm: float                   # signal time the state starts
    state: str
    kind: str
    to: Optional[float] = None   # None = until a later assertion overwrites it
    corrected: Optional[str] = None   # "auto" | "manual" | "sync" for flips
    # Only on kind "end": measurements of the segment this assertion ENDS,
    # {"peak": loudest level}, optional (derive falls back to the loudest frame
    # amplitude). The duration is not a detector input: derive always computes
    # it as end.frm - start.frm, so any "duration_s" given here is ignored.
    segment: Optional[dict] = None

    def to_dict(self) -> dict:
        return {"type": "assert", "emitted_at": self.emitted_at,
                "from": self.frm, "to": self.to, "state": self.state,
                "kind": self.kind, "corrected": self.corrected,
                "segment": self.segment}


@dataclass
class PhaseHint:
    emitted_at: float
    phase: str                   # "inhale" | "exhale"

    def to_dict(self) -> dict:
        return {"type": "phase", "emitted_at": self.emitted_at,
                "phase": self.phase}


@dataclass
class Frame:
    """About 20 Hz diagnostic sample. Every detector must emit these.

    t          audio time of the sample, seconds
    amplitude  the signal the detector bases its decisions on (its own
               envelope, in its own units)
    level      0 = silence, ~1 = a typical peak for the current phase
    active     breath sound is present right now
    speech, on_thr, off_thr are optional extras.
    """
    t: float
    level: float
    amplitude: float
    active: bool
    speech: bool = False
    on_thr: Optional[float] = None
    off_thr: Optional[float] = None

    def to_dict(self) -> dict:
        return {"type": "frame", "t": self.t, "level": self.level,
                "amplitude": self.amplitude,
                "active": self.active, "speech": self.speech,
                "on_thr": self.on_thr, "off_thr": self.off_thr}
