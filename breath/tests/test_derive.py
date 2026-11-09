"""
Tests for derive.py: how detector outputs become the legacy event / level
messages, including the fallback when a detector doesn't supply `completed`.

    python -m unittest discover -s breath/tests -v
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from core.model import Assertion, Frame, PhaseHint    # noqa: E402
from derive import Derive                              # noqa: E402


def A(emitted, frm, state, kind, **kw):
    return Assertion(emitted_at=emitted, frm=frm, state=state, kind=kind, **kw)


def F(t, amp, active=True):
    return Frame(t=t, level=0.5, raw=amp, amplitude=amp, active=active, speech=False)


class TestDerive(unittest.TestCase):
    def events(self, outputs, t0=0.0):
        return [m for m in Derive(t0).feed(outputs) if m["event"] != "level"]

    def test_fallback_duration_and_peak_come_from_times_and_frames(self):
        outs = [
            A(1.1, 1.0, "inhale", "start"),
            F(1.5, 0.002), F(2.0, 0.004), F(2.5, 0.003),
            A(3.2, 3.0, "none", "end"),                    # inhale lasted 2.0 s, peak 0.004
            A(5.1, 5.0, "exhale", "start"),                # announces the inhale's stats
            F(5.5, 0.009),
            A(6.2, 6.0, "none", "end"),                    # exhale lasted 1.0 s, peak 0.009
            A(7.6, 6.0, "hold_out", "hold"),               # hold reports the exhale's stats
        ]
        ev = self.events(outs)
        self.assertEqual([e["event"] for e in ev], ["inhale", "exhale", "hold_out"])
        self.assertEqual((ev[0]["duration_s"], ev[0]["amplitude"]), (0.0, 0.0))   # nothing before it
        self.assertEqual((ev[1]["duration_s"], ev[1]["amplitude"]), (2.0, 0.004))
        self.assertEqual((ev[2]["duration_s"], ev[2]["amplitude"]), (1.0, 0.009))

    def test_continuous_breath_ends_previous_phase_at_the_new_start(self):
        outs = [A(1.0, 1.0, "inhale", "start"), F(1.5, 0.003),
                A(4.0, 4.0, "exhale", "start")]
        ev = self.events(outs)
        self.assertEqual((ev[1]["duration_s"], ev[1]["amplitude"]), (3.0, 0.003))

    def test_supplied_completed_wins_over_fallback(self):
        outs = [A(1.0, 1.0, "inhale", "start", completed={"duration_s": 9.0, "amplitude": 0.5})]
        self.assertEqual(self.events(outs)[0]["duration_s"], 9.0)

    def test_cycle_end_bpm_and_timestamps(self):
        outs = [A(1.0, 1.0, "inhale", "start"), A(3.0, 3.0, "exhale", "start"),
                A(7.0, 7.0, "inhale", "start")]
        ev = self.events(outs, t0=100.0)
        self.assertEqual([e["event"] for e in ev],
                         ["inhale", "exhale", "cycle_end", "inhale"])
        self.assertEqual(ev[0]["timestamp"], 101.0)
        self.assertEqual(ev[2]["duration_s"], 6.0)          # inhale to next inhale
        self.assertAlmostEqual(ev[3]["bpm_rolling"], 10.0)  # 60 s / 6 s

    def test_flip_and_hold_set_phase_and_held_in_level_messages(self):
        d = Derive()
        msgs = d.feed([A(1.0, 1.0, "inhale", "start"), F(1.2, 0.1),
                       A(3.0, 2.5, "none", "end"),
                       A(4.6, 2.5, "hold_in", "hold"), F(4.7, 0.0, active=False)])
        lv = [m for m in msgs if m["event"] == "level"]
        self.assertEqual((lv[0]["phase"], lv[0]["held"]), ("inhale", False))
        self.assertEqual((lv[1]["phase"], lv[1]["held"]), ("inhale", True))
        msgs = d.feed([A(5.0, 2.5, "exhale", "revise", to=2.5 + 0.5),
                       A(5.0, 3.0, "hold_out", "flip", corrected="manual"),
                       F(5.1, 0.0, active=False)])
        flip = [m for m in msgs if m["event"] == "hold_out"][0]
        self.assertEqual(flip["corrected"], "manual")
        lv = [m for m in msgs if m["event"] == "level"][0]
        self.assertEqual((lv["phase"], lv["held"]), ("exhale", True))

    def test_phase_hint_changes_phase_without_an_event(self):
        d = Derive()
        msgs = d.feed([PhaseHint(1.0, "exhale"), A(3.0, 3.0, "inhale", "start")])
        self.assertEqual([m["event"] for m in msgs], ["inhale"])   # no cycle_end: no inhale yet


if __name__ == "__main__":
    unittest.main()
