"""
Properties of the event stream that every consumer relies on (see
EVENT_CHANGES.md): start events carry no stats, end events carry their own,
ids pair them, corrections are marked in the CSV, and durations are measured
from the estimated onset to the estimated end of the sound.

    python -m unittest discover -s breath/tests -v
"""

import csv
import io
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import run_golden                                    # noqa: E402

START_EVENTS = ("inhale", "exhale", "hold_in", "hold_out")
END_PHASE = ("inhale_end", "exhale_end")
END_HOLD = ("hold_in_end", "hold_out_end")


class TestEventShapes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(HERE, "manifest.json")) as f:
            manifest = json.load(f)
        script = run_golden.resolve(manifest["script"])
        case = next(c for c in manifest["cases"] if c["name"] == "breath_sample_1")
        lines, cls.csv_text = run_golden.run_case(case, script)
        cls.events = [m for m in map(json.loads, lines) if m["event"] != "level"]

    def test_start_and_hold_events_carry_no_stats(self):
        for m in self.events:
            if m["event"] in START_EVENTS:
                self.assertNotIn("duration_s", m)
                self.assertNotIn("amplitude", m)
                self.assertIn("id", m)

    def test_end_events_carry_their_own_stats(self):
        ends = [m for m in self.events if m["event"] in END_PHASE]
        self.assertGreater(len(ends), 3)
        for m in ends:
            self.assertGreater(m["duration_s"], 0)
            self.assertGreater(m["amplitude"], 0)
        holds = [m for m in self.events if m["event"] in END_HOLD]
        self.assertGreater(len(holds), 0)
        for m in holds:
            self.assertGreater(m["duration_s"], 0)
            self.assertNotIn("amplitude", m)

    def test_every_end_matches_an_earlier_start_with_the_same_id(self):
        # (The label may differ: a correction can relabel a phase before its end.)
        seen = set()
        for m in self.events:
            if m["event"] in START_EVENTS:
                seen.add(m["id"])
            elif m["event"] in END_PHASE + END_HOLD:
                self.assertIn(m["id"], seen, f"end without a start: {m}")

    def test_cycle_end_amplitude_is_the_loudest_phase_in_the_cycle(self):
        peaks, cycle_start = {}, None
        for m in self.events:
            if m["event"] in END_PHASE:
                peaks[m["id"]] = max(peaks.get(m["id"], 0), m["amplitude"])
            elif m["event"] == "cycle_end":
                self.assertGreaterEqual(m["amplitude"], peaks[m["id"]])   # the cycle's inhale
                cycle_start = m["id"]
        self.assertIsNotNone(cycle_start)

    def test_csv_marks_corrections_and_has_one_row_per_event(self):
        rows = list(csv.DictReader(io.StringIO(self.csv_text)))
        self.assertEqual(len(rows), len(self.events))
        self.assertEqual([r["corrected"] for r in rows if r["corrected"]],
                         [m["corrected"] for m in self.events if "corrected" in m])
        for r in rows:
            if r["event"] in START_EVENTS:
                self.assertEqual((r["duration_s"], r["amplitude"]), ("", ""))


class TestDurationDefinition(unittest.TestCase):
    """A phase's duration_s runs from the estimated onset to the estimated end
    of its sound, i.e. the assertion times, not from when the detector
    confirmed the onset."""

    def test_phase_durations_are_end_minus_start_of_the_assertions(self):
        import make_synthetic
        from derive import Derive
        from detectors import make_detector
        from evaluation.replay import replay
        from core.model import Assertion

        outputs = replay(make_detector("energy"), make_synthetic.build()[1])
        expected, start_frm = [], None
        for o in outputs:
            if isinstance(o, Assertion):
                if o.kind == "start":
                    start_frm = o.frm
                elif o.kind == "end":
                    expected.append(round(o.frm - start_frm, 3))
        got = [m["duration_s"] for m in Derive().feed(outputs)
               if m["event"] in END_PHASE]
        self.assertGreater(len(got), 5)
        self.assertEqual(got, expected)

    def test_a_normal_phase_is_the_confirmation_wait_longer_than_confirm_to_end(self):
        # A phase confirmed at emitted_at e (assertion from = e - 0.15 s) whose
        # sound ends at x lasts x - (e - 0.15): 0.15 s more than x - e.
        from core.model import Assertion
        from derive import Derive
        outs = [Assertion(emitted_at=10.15, frm=10.00, state="inhale", kind="start"),
                Assertion(emitted_at=12.50, frm=12.25, state="none", kind="end",
                          segment={"peak": 0.002})]
        end = [m for m in Derive().feed(outs) if m["event"] == "inhale_end"][0]
        self.assertEqual(end["duration_s"], 2.25)      # 12.25 - 10.00, not 12.25 - 10.15


if __name__ == "__main__":
    unittest.main()
