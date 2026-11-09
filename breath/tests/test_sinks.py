"""
Tests for sinks.py: what goes to OSC and the CSV for each kind of message.
A stand-in OSC client records the messages, so no network is used.

    python -m unittest discover -s breath/tests -v
"""

import contextlib
import csv
import io
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from core.model import Assertion, Frame     # noqa: E402
from derive import Derive                    # noqa: E402
from sinks import Sinks                      # noqa: E402


class FakeOsc:
    def __init__(self):
        self.sent = []

    def send_message(self, address, args):
        self.sent.append((address, args))


def run(outputs, levels=False):
    """Push detector outputs through derive and sinks; return (osc, csv rows)."""
    osc = FakeOsc()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "log.csv")
        sinks = Sinks(path, osc_client=osc, levels_stdout=False)
        with contextlib.redirect_stdout(io.StringIO()):
            for msg in Derive().feed(outputs):
                sinks.send(msg)
        sinks.close()
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    return osc, rows


SEQUENCE = [
    Assertion(emitted_at=1.0, frm=0.85, state="inhale", kind="start"),
    Frame(t=1.5, level=0.5, raw=0.002, amplitude=0.002, active=True, speech=False),
    Assertion(emitted_at=3.0, frm=2.75, state="none", kind="end",
              segment={"peak": 0.004}),
    Assertion(emitted_at=3.5, frm=3.0, state="exhale", kind="flip", corrected="manual"),
]


class TestOscEvents(unittest.TestCase):
    def setUp(self):
        self.osc, self.rows = run(SEQUENCE)
        self.events = [a for addr, a in self.osc.sent if addr == "/breath/event"]

    def test_every_event_has_six_arguments_with_the_id_last(self):
        self.assertEqual(len(self.events), 3)
        for args in self.events:
            self.assertEqual(len(args), 6)

    def test_start_event_sends_zero_for_stats_that_do_not_apply(self):
        name, ts, dur, amp, bpm, seg_id = self.events[0]
        self.assertEqual((name, dur, amp, bpm), ("inhale", 0.0, 0.0, 0.0))
        self.assertEqual(seg_id, 1)

    def test_end_event_sends_its_own_stats(self):
        name, ts, dur, amp, bpm, seg_id = self.events[1]
        self.assertEqual(name, "inhale_end")
        self.assertAlmostEqual(dur, 1.9, places=3)       # 2.75 - 0.85
        self.assertEqual(amp, 0.004)
        self.assertEqual(seg_id, 1)

    def test_a_correction_repeats_the_phase_id_and_does_not_send_corrected(self):
        name, ts, dur, amp, bpm, seg_id = self.events[2]
        self.assertEqual((name, seg_id), ("exhale", 1))
        self.assertNotIn("manual", self.events[2])

    def test_level_messages_keep_their_layout(self):
        levels = [a for addr, a in self.osc.sent if addr == "/breath/level"]
        self.assertEqual(len(levels), 1)
        self.assertEqual(len(levels[0]), 5)    # level, raw, active, phase, held


class TestCsv(unittest.TestCase):
    def test_columns_and_blank_fields(self):
        _, rows = run(SEQUENCE)
        self.assertEqual(list(rows[0]),
                         ["timestamp", "event", "duration_s", "amplitude",
                          "bpm_rolling", "id", "corrected"])
        self.assertEqual((rows[0]["duration_s"], rows[0]["amplitude"], rows[0]["id"]),
                         ("", "", "1"))
        self.assertEqual(rows[1]["event"], "inhale_end")
        self.assertEqual(rows[2]["corrected"], "manual")


if __name__ == "__main__":
    unittest.main()
