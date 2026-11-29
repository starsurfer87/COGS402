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

    def test_bpm_weights_recent_cycles_more(self):
        # five 6 s cycles, then two 3 s cycles: a plain average gives ~11.7 bpm;
        # the weighted one (~16 bpm at decay 0.5) is much closer to the new 20 bpm
        starts = [0, 6, 12, 18, 24, 30, 33, 36]
        outs = []
        for t in starts:
            outs += [A(t, t, "inhale", "start"), A(t + 1, t + 1, "exhale", "start")]
        last = [e for e in self.events(outs) if e["event"] == "inhale"][-1]["bpm_rolling"]
        d = Derive.BPM_DECAY
        diffs = [6, 6, 6, 6, 6, 3, 3]                       # oldest first
        w = [d ** (len(diffs) - 1 - i) for i in range(len(diffs))]
        expect = 60 / (sum(a * b for a, b in zip(w, diffs)) / sum(w))
        self.assertAlmostEqual(last, expect, places=1)
        self.assertGreater(last, 60 / (sum(diffs) / len(diffs)) + 2)   # clearly faster than the plain mean

    def test_cycle_end_fires_when_a_hold_out_gives_way_to_an_inhale(self):
        # inhale -> exhale -> hold_out -> inhale: the hold is inside the cycle
        outs = [A(1.0, 1.0, "inhale", "start"),
                A(2.0, 2.0, "none", "end", segment={"peak": 0.001}),
                A(3.0, 3.0, "exhale", "start"),
                A(5.0, 5.0, "none", "end", segment={"peak": 0.004}),
                A(6.5, 5.0, "hold_out", "hold"),
                A(9.0, 9.0, "inhale", "start")]
        ev = self.events(outs)
        self.assertEqual(names(ev), ["inhale", "inhale_end", "exhale", "exhale_end",
                                     "hold_out", "hold_out_end", "cycle_end", "inhale"])
        cyc = ev[6]
        self.assertEqual(cyc["duration_s"], 8.0)           # 1.0 -> 9.0, the hold included
        self.assertEqual(cyc["amplitude"], 0.004)
        self.assertEqual(cyc["id"], ev[0]["id"])
        self.assertEqual(ev[5]["duration_s"], 4.0)          # the hold: 5.0 -> 9.0
        self.assertNotIn("cycle_end", names(ev[:6]))        # not before the inhale arrives

    def test_two_inhales_in_a_row_are_one_cycle(self):
        # in in out in in out in: two cycles of 6 s, each with two inhales
        outs = [A(0.0, 0.0, "inhale", "start"),
                A(1.0, 1.0, "none", "end", segment={"peak": 0.009}),   # loudest, in the first inhale
                A(1.5, 1.5, "inhale", "start"),
                A(2.5, 2.5, "none", "end", segment={"peak": 0.002}),
                A(3.0, 3.0, "exhale", "start"),
                A(5.0, 5.0, "none", "end", segment={"peak": 0.004}),
                A(6.0, 6.0, "inhale", "start"),
                A(7.0, 7.0, "none", "end", segment={"peak": 0.003}),
                A(7.5, 7.5, "inhale", "start"),
                A(8.5, 8.5, "none", "end", segment={"peak": 0.002}),
                A(9.0, 9.0, "exhale", "start"),
                A(11.0, 11.0, "none", "end", segment={"peak": 0.004}),
                A(12.0, 12.0, "inhale", "start")]
        ev = self.events(outs)
        cycles = [e for e in ev if e["event"] == "cycle_end"]
        inhales = [e for e in ev if e["event"] == "inhale"]
        self.assertEqual(len(cycles), 2)                    # one per exhale -> inhale, not per inhale
        self.assertEqual([c["duration_s"] for c in cycles], [6.0, 6.0])   # from the cycle's FIRST inhale
        self.assertEqual(cycles[0]["id"], inhales[0]["id"])
        self.assertEqual(cycles[1]["id"], inhales[2]["id"])
        self.assertEqual(cycles[0]["amplitude"], 0.009)     # the first inhale's peak is not lost
        self.assertEqual(cycles[1]["amplitude"], 0.004)
        # bpm counts cycles, not inhales: 6 s per cycle = 10 per minute
        self.assertEqual(cycles[0]["bpm_rolling"], 0.0)     # only one cycle start so far
        self.assertEqual([i["bpm_rolling"] for i in inhales], [0.0, 0.0, 10.0, 10.0, 10.0])

    def test_hold_between_two_inhales_does_not_end_the_cycle(self):
        # inhale -> hold_in -> inhale -> exhale -> hold_out -> inhale
        outs = [A(1.0, 1.0, "inhale", "start"),
                A(2.0, 2.0, "none", "end", segment={"peak": 0.005}),
                A(3.0, 2.0, "hold_in", "hold"),
                A(4.0, 4.0, "inhale", "start"),
                A(5.0, 5.0, "none", "end", segment={"peak": 0.002}),
                A(6.0, 6.0, "exhale", "start"),
                A(8.0, 8.0, "none", "end", segment={"peak": 0.003}),
                A(9.0, 8.0, "hold_out", "hold"),
                A(11.0, 11.0, "inhale", "start")]
        ev = self.events(outs)
        self.assertEqual(names(ev), ["inhale", "inhale_end", "hold_in", "hold_in_end", "inhale",
                                     "inhale_end", "exhale", "exhale_end", "hold_out",
                                     "hold_out_end", "cycle_end", "inhale"])
        cyc = ev[10]
        self.assertEqual(cyc["duration_s"], 10.0)           # 1.0 -> 11.0
        self.assertEqual(cyc["id"], ev[0]["id"])
        self.assertEqual(cyc["amplitude"], 0.005)

    def test_bpm_and_later_cycles_stay_right_after_a_flip_undoes_a_cycle_start(self):
        # inhale, exhale, then an onset guessed as an inhale at 6 s that a flip
        # at 6.2 s turns into a second exhale; the real next inhale is at 12 s
        outs = [A(0.0, 0.0, "inhale", "start"), A(1.0, 1.0, "none", "end", segment={"peak": 0.001}),
                A(3.0, 3.0, "exhale", "start"), A(5.0, 5.0, "none", "end", segment={"peak": 0.002}),
                A(6.0, 6.0, "inhale", "start"),
                A(6.2, 6.0, "exhale", "flip", corrected="auto"),
                A(8.0, 8.0, "none", "end", segment={"peak": 0.003}),
                A(12.0, 12.0, "inhale", "start")]
        ev = self.events(outs)
        cycles = [e for e in ev if e["event"] == "cycle_end"]
        first_inhale_id = ev[0]["id"]
        # the guess already sent a cycle_end at 6 s (events can't be taken back) ...
        self.assertEqual([(c["timestamp"], c["duration_s"]) for c in cycles], [(6.0, 6.0), (12.0, 12.0)])
        # ... but the later one is measured from the real cycle start and has the same id
        self.assertEqual([c["id"] for c in cycles], [first_inhale_id, first_inhale_id])
        self.assertEqual(cycles[1]["amplitude"], 0.003)
        # the corrected phase is not a cycle start: 2 starts (0 s and 12 s) = 5 per minute, not 10
        self.assertEqual(ev[-1]["event"], "inhale")
        self.assertAlmostEqual(ev[-1]["bpm_rolling"], 5.0)
        flip = [e for e in ev if e.get("corrected")][0]
        self.assertEqual(flip["bpm_rolling"], 0.0)          # already corrected on the flip event

    def test_a_flip_into_a_cycle_starting_inhale_sends_the_missed_cycle_end(self):
        # inhale, exhale, then an onset guessed as an exhale at 6 s; a flip at
        # 6.2 s says it was the next inhale
        outs = [A(0.0, 0.0, "inhale", "start"), A(1.0, 1.0, "none", "end", segment={"peak": 0.004}),
                A(3.0, 3.0, "exhale", "start"), A(5.0, 5.0, "none", "end", segment={"peak": 0.002}),
                A(6.0, 6.0, "exhale", "start"),
                A(6.2, 6.0, "inhale", "flip", corrected="auto")]
        ev = self.events(outs)
        self.assertEqual(names(ev)[-3:], ["exhale", "cycle_end", "inhale"])   # cycle_end just before the flip
        cyc, flip = ev[-2], ev[-1]
        self.assertEqual(cyc["duration_s"], 6.0)            # to when that inhale started (6.0), not the flip time
        self.assertEqual(cyc["id"], ev[0]["id"])
        self.assertEqual(cyc["amplitude"], 0.004)
        self.assertEqual(flip["corrected"], "auto")
        self.assertEqual(flip["id"], ev[-3]["id"])
        self.assertAlmostEqual(flip["bpm_rolling"], 10.0)   # cycle starts at 0 s and 6 s

    def test_a_second_flip_does_not_repeat_the_cycle_end(self):
        outs = [A(0.0, 0.0, "inhale", "start"), A(3.0, 3.0, "exhale", "start"),
                A(6.0, 6.0, "inhale", "start"),                         # cycle_end sent here
                A(6.2, 6.0, "exhale", "flip", corrected="auto"),
                A(6.5, 6.0, "inhale", "flip", corrected="manual")]      # back again
        self.assertEqual(names(self.events(outs)).count("cycle_end"), 1)

    def test_first_phase_flipped_to_exhale_is_not_a_cycle_start(self):
        outs = [A(0.0, 0.0, "inhale", "start"), A(0.2, 0.0, "exhale", "flip", corrected="auto"),
                A(1.0, 1.0, "none", "end"),
                A(3.0, 3.0, "inhale", "start"), A(4.0, 4.0, "none", "end"),
                A(6.0, 6.0, "exhale", "start"), A(7.0, 7.0, "none", "end"),
                A(9.0, 9.0, "inhale", "start")]
        ev = self.events(outs)
        cycles = [e for e in ev if e["event"] == "cycle_end"]
        self.assertEqual(len(cycles), 1)                    # none at 3 s: no earlier cycle to close
        self.assertEqual((cycles[0]["timestamp"], cycles[0]["duration_s"]), (9.0, 6.0))
        self.assertAlmostEqual(ev[-1]["bpm_rolling"], 10.0)

    def test_a_phase_hint_relabels_the_last_phase_for_cycle_purposes(self):
        # SPACE sync while silent: the phase called "inhale" was really an exhale
        outs = [A(0.0, 0.0, "inhale", "start"), A(1.0, 1.0, "none", "end"),
                PhaseHint(2.0, "exhale"),
                A(3.0, 3.0, "inhale", "start")]
        ev = self.events(outs)
        self.assertEqual(names(ev), ["inhale", "inhale_end", "inhale"])   # no cycle_end: it began the first cycle
        self.assertEqual(ev[1]["event"], "inhale_end")                    # event names are not rewritten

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
        # The held phase is now an exhale, and it was the only phase so far, so
        # no cycle has started yet: the next inhale begins the first one.
        self.assertEqual(names(ev), ["inhale", "inhale_end", "hold_in", "hold_out",
                                     "hold_out_end", "inhale"])
        self.assertEqual(ev[3]["id"], ev[2]["id"])
        self.assertEqual(ev[3]["corrected"], "manual")

    def test_flip_of_a_held_phase_still_completes_the_cycle_it_belongs_to(self):
        # a real cycle start at 0 s, then a phase that was called an inhale and held,
        # and is corrected (hold and phase) to an exhale; the next inhale closes the cycle
        outs = [A(0.0, 0.0, "inhale", "start"), A(1.0, 1.0, "none", "end", segment={"peak": 0.005}),
                A(3.0, 3.0, "exhale", "start"),
                A(4.0, 4.0, "inhale", "flip", corrected="auto"),     # a wrong correction ...
                A(5.0, 5.0, "none", "end", segment={"peak": 0.002}),
                A(6.6, 5.0, "hold_in", "hold"),
                A(7.0, 3.0, "exhale", "revise", to=5.0),             # ... undone, with the hold
                A(7.0, 5.0, "hold_out", "flip", corrected="manual"),
                A(9.0, 8.9, "inhale", "start")]
        ev = self.events(outs)
        cycles = [e for e in ev if e["event"] == "cycle_end"]
        self.assertEqual(len(cycles), 1)
        self.assertEqual((cycles[0]["timestamp"], cycles[0]["duration_s"]), (9.0, 9.0))
        self.assertEqual(cycles[0]["id"], ev[0]["id"])
        self.assertEqual(names(ev)[-3:], ["hold_out_end", "cycle_end", "inhale"])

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
