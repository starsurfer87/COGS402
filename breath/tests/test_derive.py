"""
Tests for derive.py: how detector outputs become events and level messages.
Every field on an event describes the segment (phase or hold) the event is
about; see EVENT_CHANGES.md.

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
    return Frame(t=t, level=0.5, amplitude=amp, active=active, speech=False)


def names(events):
    return [e["event"] for e in events]


class TestDerive(unittest.TestCase):
    def events(self, outputs, t0=0.0):
        return [m for m in Derive(t0).feed(outputs) if m["event"] != "level"]

    def test_start_events_carry_no_stats_and_end_events_carry_their_own(self):
        outs = [
            A(1.1, 1.0, "inhale", "start"),
            F(1.5, 0.002), F(2.0, 0.004), F(2.5, 0.003),
            A(3.2, 3.0, "none", "end"),            # no stats given: fall back to times + frames
        ]
        start, end = self.events(outs)
        self.assertEqual(start["event"], "inhale")
        self.assertNotIn("duration_s", start)
        self.assertNotIn("amplitude", start)
        self.assertEqual(end["event"], "inhale_end")
        self.assertEqual((end["duration_s"], end["amplitude"]), (2.0, 0.004))
        self.assertEqual(start["id"], end["id"])

    def test_detector_peak_wins_but_duration_is_never_overridden(self):
        outs = [A(1.0, 1.0, "inhale", "start"), F(2.0, 0.003),
                A(4.0, 3.5, "none", "end", segment={"duration_s": 9.0, "peak": 0.5})]
        end = self.events(outs)[1]
        self.assertEqual(end["amplitude"], 0.5)        # the detector's peak beats the frames'
        self.assertEqual(end["duration_s"], 2.5)       # 3.5 - 1.0, not the 9.0 it sent

    def test_hold_has_its_own_start_and_end(self):
        outs = [A(1.0, 1.0, "inhale", "start"), A(3.0, 2.8, "none", "end"),
                A(4.5, 2.8, "hold_in", "hold"),
                A(8.0, 7.9, "exhale", "start")]
        ev = self.events(outs)
        self.assertEqual(names(ev), ["inhale", "inhale_end", "hold_in", "hold_in_end", "exhale"])
        hold, hold_end = ev[2], ev[3]
        self.assertNotIn("duration_s", hold)
        self.assertAlmostEqual(hold_end["duration_s"], 7.9 - 2.8, places=3)
        self.assertNotIn("amplitude", hold_end)
        self.assertEqual(hold["id"], hold_end["id"])
        self.assertNotEqual(hold["id"], ev[0]["id"])

    def test_continuous_breath_closes_the_old_phase_before_the_new_one(self):
        outs = [A(1.0, 1.0, "inhale", "start"), F(1.5, 0.003),
                A(4.0, 4.0, "none", "end"), A(4.0, 4.0, "exhale", "start")]
        ev = self.events(outs)
        self.assertEqual(names(ev), ["inhale", "inhale_end", "exhale"])
        self.assertEqual(ev[1]["duration_s"], 3.0)

    def test_detector_that_sends_no_end_still_gets_one(self):
        outs = [A(1.0, 1.0, "inhale", "start"), F(1.5, 0.003),
                A(4.0, 4.0, "exhale", "start")]
        self.assertEqual(names(self.events(outs)), ["inhale", "inhale_end", "exhale"])

    def test_resumed_sound_resends_the_end_with_the_same_id(self):
        outs = [A(1.0, 1.0, "inhale", "start"), A(1.6, 1.4, "none", "end"),
                A(1.9, 1.7, "inhale", "resume"), A(3.5, 3.3, "none", "end")]
        ev = self.events(outs)
        self.assertEqual(names(ev), ["inhale", "inhale_end", "inhale_end"])
        self.assertEqual(ev[1]["id"], ev[2]["id"])
        self.assertAlmostEqual(ev[1]["duration_s"], 0.4, places=3)
        self.assertAlmostEqual(ev[2]["duration_s"], 2.3, places=3)

    def test_cycle_end_has_cycle_duration_peak_amplitude_and_the_cycle_start_id(self):
        outs = [A(1.0, 1.0, "inhale", "start"),
                A(2.0, 2.0, "none", "end", segment={"peak": 0.001}),
                A(3.0, 3.0, "exhale", "start"),
                A(5.0, 5.0, "none", "end", segment={"peak": 0.004}),
                A(7.0, 7.0, "inhale", "start")]
        ev = self.events(outs, t0=100.0)
        self.assertEqual(names(ev), ["inhale", "inhale_end", "exhale", "exhale_end",
                                     "cycle_end", "inhale"])
        cyc = ev[4]
        self.assertEqual(cyc["duration_s"], 6.0)           # inhale start to next inhale start
        self.assertEqual(cyc["amplitude"], 0.004)          # loudest peak in the cycle
        self.assertEqual(cyc["id"], ev[0]["id"])           # id of the inhale that began it
        self.assertEqual(ev[0]["timestamp"], 101.0)
        self.assertAlmostEqual(ev[5]["bpm_rolling"], 10.0)   # 60 s / 6 s

    def test_correction_keeps_the_phase_id_and_relabels_the_end(self):
        outs = [A(1.0, 1.0, "inhale", "start"),
                A(2.0, 2.0, "exhale", "flip", corrected="auto"),     # announced before the end
                A(2.0, 2.0, "none", "end", segment={"peak": 0.002})]
        ev = self.events(outs)
        self.assertEqual(names(ev), ["inhale", "exhale", "exhale_end"])
        self.assertEqual(ev[1]["corrected"], "auto")
        self.assertEqual({e["id"] for e in ev}, {ev[0]["id"]})

    def test_correction_after_the_end_still_points_at_the_same_phase(self):
        outs = [A(1.0, 1.0, "inhale", "start"), A(2.0, 2.0, "none", "end"),
                A(5.0, 1.0, "exhale", "flip", corrected="manual", to=2.0)]
        ev = self.events(outs)
        self.assertEqual(names(ev), ["inhale", "inhale_end", "exhale"])
        self.assertEqual(ev[2]["id"], ev[0]["id"])
        self.assertEqual(ev[2]["corrected"], "manual")

    def test_flip_of_a_held_phase_relabels_the_hold(self):
        outs = [A(1.0, 1.0, "inhale", "start"), A(2.0, 2.0, "none", "end"),
                A(3.6, 2.0, "hold_in", "hold"),
                A(5.0, 1.0, "exhale", "revise", to=2.0),
                A(5.0, 2.0, "hold_out", "flip", corrected="manual"),
                A(9.0, 8.9, "inhale", "start")]
        ev = self.events(outs)
        # The held phase is now an exhale, so the next inhale completes a cycle.
        self.assertEqual(names(ev), ["inhale", "inhale_end", "hold_in", "hold_out",
                                     "hold_out_end", "cycle_end", "inhale"])
        self.assertEqual(ev[3]["id"], ev[2]["id"])
        self.assertEqual(ev[3]["corrected"], "manual")

    def test_level_messages_track_phase_and_held(self):
        d = Derive()
        msgs = d.feed([A(1.0, 1.0, "inhale", "start"), F(1.2, 0.1),
                       A(3.0, 2.5, "none", "end"),
                       A(4.6, 2.5, "hold_in", "hold"), F(4.7, 0.0, active=False)])
        lv = [m for m in msgs if m["event"] == "level"]
        self.assertEqual((lv[0]["phase"], lv[0]["held"]), ("inhale", False))
        self.assertEqual((lv[1]["phase"], lv[1]["held"]), ("inhale", True))
        msgs = d.feed([A(5.0, 2.5, "exhale", "revise", to=3.0),
                       A(5.0, 3.0, "hold_out", "flip", corrected="manual"),
                       F(5.1, 0.0, active=False)])
        lv = [m for m in msgs if m["event"] == "level"][0]
        self.assertEqual((lv["phase"], lv["held"]), ("exhale", True))

    def test_phase_hint_changes_phase_without_an_event(self):
        d = Derive()
        msgs = d.feed([PhaseHint(1.0, "exhale"), A(3.0, 3.0, "inhale", "start")])
        self.assertEqual([m["event"] for m in msgs], ["inhale"])   # no cycle_end: no inhale yet


if __name__ == "__main__":
    unittest.main()
