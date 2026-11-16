"""
Tests for simulate.py: the simulated breath goes through the real Derive and
must produce the same kinds of events and level messages as a real detector.

    python -m unittest discover -s breath/tests -v
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from derive import Derive          # noqa: E402
from simulate import Simulator     # noqa: E402

CYCLE = ["inhale", "inhale_end", "hold_in", "hold_in_end",
         "exhale", "exhale_end", "hold_out", "hold_out_end"]


def run(seconds, **kw):
    """Run a simulator for `seconds` into Derive; return (events, levels)."""
    sim, derive = Simulator(**kw), Derive()
    msgs = []
    for _ in range(round(seconds / 0.05)):
        msgs += derive.feed(sim.tick(0.05))
    return ([m for m in msgs if m["event"] != "level"],
            [m for m in msgs if m["event"] == "level"])


def names(events):
    return [e["event"] for e in events]


class TestSimulate(unittest.TestCase):
    def test_full_cycle_then_the_next_one_begins(self):
        ev, _ = run(30)                       # one cycle is 13 s
        self.assertEqual(names(ev)[:8], CYCLE)
        self.assertEqual(names(ev)[8:10], ["cycle_end", "inhale"])
        for e in ev:
            self.assertIn("bpm_rolling", e)
        by_name = {e["event"]: e for e in ev[:8]}
        self.assertAlmostEqual(by_name["inhale_end"]["duration_s"], 3.0, delta=0.1)
        self.assertAlmostEqual(by_name["exhale_end"]["duration_s"], 4.0, delta=0.1)
        self.assertAlmostEqual(by_name["hold_in_end"]["duration_s"], 3.0, delta=0.1)
        self.assertEqual(by_name["inhale"]["id"], by_name["inhale_end"]["id"])

    def test_bpm_follows_the_cycle_length_and_speed(self):
        slow, _ = run(40)
        fast, _ = run(40, speed=2.0)
        bpm = lambda ev: [e["bpm_rolling"] for e in ev if e["event"] == "inhale"][-1]
        self.assertAlmostEqual(bpm(slow), 60 / 13, delta=0.3)
        self.assertAlmostEqual(bpm(fast), 120 / 13, delta=0.6)

    def test_levels_are_silent_and_held_during_holds(self):
        _, lv = run(13)
        held = [m for m in lv if m["held"]]
        self.assertTrue(held)
        for m in held:
            self.assertEqual((m["level"], m["active"]), (0.0, False))
        sound = [m for m in lv if m["active"]]
        self.assertTrue(sound)
        self.assertEqual({m["phase"] for m in sound}, {"inhale", "exhale"})

    def test_peak_scales_level_and_amplitude(self):
        for peak in (0.5, 1.0, 1.5):
            ev, lv = run(8, peak=peak)
            self.assertAlmostEqual(max(m["level"] for m in lv), peak, delta=0.02)
        quiet = run(4, peak=0.5)[0][1]["amplitude"]      # inhale_end
        loud = run(4, peak=1.5)[0][1]["amplitude"]
        self.assertGreater(loud, quiet)

    def test_holds_can_be_turned_off(self):
        ev, _ = run(10, durations={"hold_in": 0.0, "hold_out": 0.0})
        self.assertEqual(names(ev)[:4], ["inhale", "inhale_end", "exhale", "exhale_end"])
        self.assertNotIn("hold_in", names(ev))

    def test_cycles_stops_after_n(self):
        sim = Simulator(cycles=2)
        for _ in range(round(60 / 0.05)):
            sim.tick(0.05)
        self.assertTrue(sim.done)
        self.assertEqual(sim.cycles_done, 2)
        self.assertEqual(sim.tick(0.05), [])


if __name__ == "__main__":
    unittest.main()
