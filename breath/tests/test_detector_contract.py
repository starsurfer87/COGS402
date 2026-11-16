"""
Contract tests run against EVERY detector in the registry, so a new detector
is checked as soon as it is registered in detectors/__init__.py.

    python -m unittest discover -s breath/tests -v
"""

import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
BREATH = os.path.dirname(HERE)
sys.path.insert(0, BREATH)
sys.path.insert(0, HERE)

from core.model import STATES, KINDS, Assertion, Frame, PhaseHint   # noqa: E402
from detectors import DETECTORS, make_detector                       # noqa: E402
from evaluation.replay import replay                                 # noqa: E402

CUT_S = 25.0


def stamp(d):
    return d.get("emitted_at", d.get("t"))


class DetectorContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import make_synthetic
        cls.audio = make_synthetic.build()[1]
        cls.runs = {}
        for name in DETECTORS:
            det = make_detector(name)
            cls.runs[name] = (det, replay(det, cls.audio))

    def each(self):
        for name, (det, outs) in self.runs.items():
            with self.subTest(detector=name):
                yield name, det, outs

    def test_has_required_attributes(self):
        for name, det, _ in self.each():
            self.assertTrue(isinstance(det.name, str) and det.name)
            self.assertEqual(det.sample_rate, 16000)
            self.assertGreater(det.chunk_size, 0)
            self.assertTrue(callable(det.process) and callable(det.command))

    def test_outputs_are_well_formed(self):
        for name, det, outs in self.each():
            self.assertTrue(all(isinstance(o, (Assertion, PhaseHint, Frame)) for o in outs))
            last = 0.0
            for o in outs:
                if isinstance(o, Assertion):
                    self.assertIn(o.state, STATES)
                    self.assertIn(o.kind, KINDS)
                    self.assertLessEqual(o.frm, o.emitted_at + 1e-9, "assertion from the future")
                    if o.to is not None:
                        self.assertGreater(o.to, o.frm)
                        self.assertLessEqual(o.to, o.emitted_at + 1e-9)
                    self.assertGreaterEqual(o.emitted_at, last - 1e-9, "emission times went backwards")
                    last = o.emitted_at
            self.assertTrue(any(isinstance(o, Assertion) for o in outs),
                            "detector asserted nothing on a recording full of breaths")

    def test_frames_are_emitted(self):
        """Every detector must emit ~20 Hz frames with t, amplitude, level and
        active: the browser pages and the evaluation plots depend on them."""
        seconds = len(self.audio) / 16000
        for name, det, outs in self.each():
            frames = [o for o in outs if isinstance(o, Frame)]
            self.assertGreaterEqual(len(frames), 5 * seconds,
                                    "fewer than 5 frames per second of audio")
            last = 0.0
            for f in frames:
                self.assertGreaterEqual(f.t, last - 1e-9, "frame times went backwards")
                self.assertLessEqual(f.t, seconds + 1e-9)
                last = f.t
                for field in ("amplitude", "level"):
                    v = getattr(f, field)
                    self.assertTrue(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0,
                                    f"frame {field} must be a finite number >= 0, got {v!r}")
                self.assertIsInstance(f.active, bool)

    def test_causal(self):
        """Cutting the recording at T must not change anything emitted before T."""
        for name, det, outs in self.each():
            short = replay(make_detector(name), self.audio[:int(CUT_S * 16000)])
            before = lambda items: [d for d in (o.to_dict() for o in items) if stamp(d) <= CUT_S]
            self.assertEqual(before(short), before(outs))
            self.assertGreater(len(before(short)), 0)

    def test_deterministic(self):
        for name, det, outs in self.each():
            again = replay(make_detector(name), self.audio)
            self.assertEqual([o.to_dict() for o in again], [o.to_dict() for o in outs])

    def test_commands_are_accepted(self):
        for name in DETECTORS:
            with self.subTest(detector=name):
                det = make_detector(name)
                self.assertIsInstance(det.command("flip", 1.0), list)
                self.assertIsInstance(det.command("inhale", 1.0), list)


if __name__ == "__main__":
    unittest.main()
