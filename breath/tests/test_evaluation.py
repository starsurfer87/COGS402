"""
Tests for the evaluation pipeline (annotations, timelines, metrics, replay).

Run from the repo root with the project's Python:
    python -m unittest discover -s breath/tests -v

Metric tests use tiny hand-made cases whose correct answers can be worked out
on paper. The last class replays the real energy detector.
"""

import dataclasses
import math
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BREATH = os.path.dirname(HERE)
sys.path.insert(0, BREATH)
sys.path.insert(0, HERE)

from annotations import (AnnotationError, Segment, parse_labels,               # noqa: E402
                         validate)
from detectors import make_detector                                            # noqa: E402
from evaluation.score import score_arrays, score_log, warmup_seconds           # noqa: E402
from evaluation.timeline import (CODES, corrected_timeline, n_frames,          # noqa: E402
                                 strict_timeline, truth_arrays)

DT = 0.01


def A(emitted, frm, state, to=None):
    return {"type": "assert", "emitted_at": emitted, "from": frm, "to": to,
            "state": state}


def at(arr, t):
    return arr[int(round(t / DT))]


class TestAnnotations(unittest.TestCase):
    def test_parse_tabs_comments_and_extra_columns(self):
        text = "\\ audacity header\n# note\n\n1.0\t2.0\tinhale\n2.5\t4\tExhale\tmaybe\n3.9 5 ignore\n"
        segs = parse_labels(text)
        self.assertEqual([(s.start, s.end, s.label) for s in segs],
                         [(1.0, 2.0, "inhale"), (2.5, 4.0, "exhale"), (3.9, 5.0, "ignore")])

    def test_unknown_label(self):
        with self.assertRaises(AnnotationError) as cm:
            parse_labels("1\t2\tsneeze\n")
        self.assertIn("unknown label", str(cm.exception))

    def test_not_numbers_and_missing_columns(self):
        with self.assertRaises(AnnotationError) as cm:
            parse_labels("a\tb\tinhale\n1\t2\n")
        self.assertEqual(len(cm.exception.problems), 2)

    def test_overlap_reversed_and_past_end(self):
        segs = [Segment(1, 3, "inhale"), Segment(2, 4, "exhale"),
                Segment(5, 5, "hold_in"), Segment(9, 12, "exhale")]
        with self.assertRaises(AnnotationError) as cm:
            validate(segs, duration=10.0)
        msg = str(cm.exception)
        self.assertIn("overlaps", msg)
        self.assertIn("not after start", msg)
        self.assertIn("past the end", msg)

    def test_ignore_may_overlap_and_touching_is_fine(self):
        validate([Segment(1, 2, "inhale"), Segment(2, 3, "exhale"),
                  Segment(1.5, 2.5, "ignore")], duration=10.0)


class TestTimelines(unittest.TestCase):
    def setUp(self):
        # The DESIGN_SPEC.md hold example
        self.log = [A(10.15, 10.00, "inhale"),
                    A(12.50, 12.25, "none"),
                    A(14.00, 12.25, "hold_in")]
        self.n = n_frames(20.0)
        self.strict = strict_timeline(self.log, self.n)
        self.corr = corrected_timeline(self.log, self.n)

    def test_strict_waits_for_the_assertion(self):
        self.assertEqual(at(self.strict, 10.10), CODES["none"])
        self.assertEqual(at(self.strict, 10.20), CODES["inhale"])
        self.assertEqual(at(self.strict, 12.40), CODES["inhale"])
        self.assertEqual(at(self.strict, 12.60), CODES["none"])
        self.assertEqual(at(self.strict, 13.90), CODES["none"])
        self.assertEqual(at(self.strict, 14.10), CODES["hold_in"])

    def test_corrected_uses_the_backdated_times(self):
        self.assertEqual(at(self.corr, 10.05), CODES["inhale"])
        self.assertEqual(at(self.corr, 12.20), CODES["inhale"])
        self.assertEqual(at(self.corr, 12.30), CODES["hold_in"])
        self.assertEqual(at(self.corr, 19.0), CODES["hold_in"])

    def test_retroactive_flip_changes_strict_only_from_now(self):
        log = [A(5.0, 4.8, "inhale"), A(7.0, 4.8, "exhale")]   # relabel at t=7
        s = strict_timeline(log, self.n)
        c = corrected_timeline(log, self.n)
        self.assertEqual(at(s, 6.0), CODES["inhale"])    # said inhale at the time
        self.assertEqual(at(s, 7.5), CODES["exhale"])
        self.assertEqual(at(c, 6.0), CODES["exhale"])    # final belief

    def test_bounded_retraction(self):
        log = [A(5.5, 5.0, "exhale"), A(8.0, 5.0, "none", to=7.0)]
        c = corrected_timeline(log, self.n)
        self.assertEqual(at(c, 6.0), CODES["none"])
        self.assertEqual(at(c, 7.5), CODES["exhale"])    # outside the retracted span

    def test_truth_arrays(self):
        codes, ign = truth_arrays([Segment(1, 2, "inhale"), Segment(3, 4, "ignore")], self.n)
        self.assertEqual(at(codes, 1.5), CODES["inhale"])
        self.assertEqual(at(codes, 2.5), CODES["none"])
        self.assertTrue(at(ign, 3.5))
        self.assertFalse(at(ign, 1.5))


def run(truth_segs, log, duration=30.0, exclude=0.0):
    n = n_frames(duration)
    truth, ign = truth_arrays(truth_segs, n)
    return score_arrays(truth, ign, strict_timeline(log, n), corrected_timeline(log, n),
                        exclude_start=exclude)


class TestMetrics(unittest.TestCase):
    def setUp(self):
        self.truth = [Segment(2, 4, "inhale"), Segment(5, 8, "exhale"),
                      Segment(10, 12, "inhale"), Segment(13, 16, "exhale")]
        self.perfect = [A(2, 2, "inhale"), A(4, 4, "none"), A(5, 5, "exhale"),
                        A(8, 8, "none"), A(10, 10, "inhale"), A(12, 12, "none"),
                        A(13, 13, "exhale"), A(16, 16, "none")]

    def test_perfect_detector(self):
        r = run(self.truth, self.perfect)
        for tl in ("strict", "corrected"):
            fm = r[tl]["frame"]
            self.assertAlmostEqual(fm["per_label"]["inhale"]["f1"], 1.0, places=6)
            self.assertAlmostEqual(fm["per_label"]["exhale"]["f1"], 1.0, places=6)
            # holds absent from truth and prediction: undefined, left out of macro
            self.assertTrue(math.isnan(fm["per_label"]["hold_in"]["f1"]))
            self.assertAlmostEqual(fm["macro"]["f1"], 1.0, places=6)
            self.assertAlmostEqual(fm["micro"]["f1"], 1.0, places=6)
            self.assertAlmostEqual(r[tl]["segment"]["macro"]["f1"], 1.0, places=6)
        self.assertAlmostEqual(r["latency"]["inhale"]["latency_s"]["median"], 0.0, places=6)

    def test_swapped_labels_score_zero_per_label_but_perfect_as_breath(self):
        swap = {"inhale": "exhale", "exhale": "inhale", "none": "none"}
        log = [A(a["emitted_at"], a["from"], swap[a["state"]]) for a in self.perfect]
        r = run(self.truth, log)
        fm = r["corrected"]["frame"]
        self.assertEqual(fm["per_label"]["inhale"]["f1"], 0.0)
        self.assertEqual(fm["per_label"]["exhale"]["f1"], 0.0)
        self.assertAlmostEqual(r["corrected"]["merged"]["breath (inhale|exhale)"]["frame"]["f1"],
                               1.0, places=6)
        # truth inhale 2 s was reported as exhale
        conf = r["corrected"]["confusion"]
        self.assertAlmostEqual(conf[CODES["inhale"]][CODES["exhale"]], 4.0, places=1)

    def test_hold_recognised_late(self):
        truth = [Segment(20, 24, "hold_in")]
        log = [A(21.5, 20.0, "hold_in"), A(24.5, 24.0, "none")]
        r = run(truth, log)
        hs, hc = (r["strict"]["frame"]["per_label"]["hold_in"],
                  r["corrected"]["frame"]["per_label"]["hold_in"])
        # strict reports hold_in over [21.5, 24.5): 2.5 s right, 0.5 s extra, 1.5 s missed
        self.assertAlmostEqual(hs["recall"], 2.5 / 4, places=2)
        self.assertAlmostEqual(hs["precision"], 2.5 / 3, places=2)
        # corrected has the backdated start but the end is also backdated: perfect
        self.assertAlmostEqual(hc["f1"], 1.0, places=2)
        lat = r["latency"]["hold_in"]
        self.assertEqual(lat["n_missed"], 0)
        self.assertAlmostEqual(lat["latency_s"]["median"], 1.5, delta=0.02)

    def test_missed_and_spurious_holds(self):
        truth = [Segment(20, 24, "hold_in")]
        log = [A(26.0, 25.0, "hold_out"), A(28.0, 27.5, "none")]
        r = run(truth, log)
        self.assertEqual(r["latency"]["hold_in"]["n_missed"], 1)
        seg = r["strict"]["segment"]["per_label"]
        self.assertEqual(seg["hold_in"]["fn"], 1)
        self.assertEqual(seg["hold_out"]["fp"], 1)
        self.assertEqual(seg["hold_out"]["spurious"], 1)

    def test_segment_matching_needs_half_overlap(self):
        truth = [Segment(10, 14, "exhale")]
        ok = run(truth, [A(11.0, 11.0, "exhale"), A(14.5, 14.5, "none")])
        bad = run(truth, [A(13.0, 13.0, "exhale"), A(17.0, 17.0, "none")])
        self.assertEqual(ok["corrected"]["segment"]["per_label"]["exhale"]["tp"], 1)
        self.assertEqual(bad["corrected"]["segment"]["per_label"]["exhale"]["tp"], 0)
        e = ok["corrected"]["segment"]["per_label"]["exhale"]
        self.assertAlmostEqual(e["onset_err_s"]["median"], 1.0, delta=0.02)
        self.assertAlmostEqual(e["offset_err_s"]["median"], 0.5, delta=0.02)

    def test_exclude_start_drops_early_errors(self):
        truth = [Segment(2, 4, "inhale"), Segment(15, 18, "exhale")]
        log = [A(15, 15, "exhale"), A(18, 18, "none")]    # misses the early inhale
        full = run(truth, log, exclude=0.0)
        late = run(truth, log, exclude=10.0)
        self.assertEqual(full["corrected"]["frame"]["per_label"]["inhale"]["recall"], 0.0)
        self.assertTrue(math.isnan(late["corrected"]["frame"]["per_label"]["inhale"]["recall"]))
        self.assertAlmostEqual(late["corrected"]["frame"]["macro"]["f1"], 1.0, places=6)
        self.assertAlmostEqual(late["scored_s"], 20.0, places=1)

    def test_ignore_regions_are_not_scored(self):
        truth = [Segment(15, 18, "exhale"), Segment(2, 6, "ignore")]
        log = [A(3, 3, "inhale"), A(5, 5, "none"), A(15, 15, "exhale"), A(18, 18, "none")]
        r = run(truth, log)
        self.assertEqual(r["corrected"]["frame"]["per_label"]["inhale"]["fp"], 0.0)
        self.assertAlmostEqual(r["corrected"]["frame"]["macro"]["f1"], 1.0, places=6)


class TestEnergyReplay(unittest.TestCase):
    """The real detector, replayed. Needs tests/data/synthetic.wav."""

    @classmethod
    def setUpClass(cls):
        import make_synthetic
        from detectors import make_detector
        from evaluation.replay import replay
        cls.audio = make_synthetic.build()[1]
        cls.make, cls.replay = staticmethod(make_detector), staticmethod(replay)
        cls.full = [o.to_dict() for o in replay(make_detector("energy"), cls.audio)]

    def test_causal_no_peeking_ahead(self):
        """Cutting the recording at T must not change anything emitted before T."""
        cut = 25.0
        sr = 16000
        det = self.make("energy")
        short = [o.to_dict() for o in self.replay(det, self.audio[:int(cut * sr)])]
        def upto(items):
            return [d for d in items if d.get("emitted_at", d.get("t")) <= cut]
        self.assertEqual(upto(short), upto(self.full))
        self.assertGreater(len(upto(short)), 10)

    def test_deterministic(self):
        again = [o.to_dict() for o in self.replay(self.make("energy"), self.audio)]
        self.assertEqual(again, self.full)

    def test_end_to_end_scores_make_sense(self):
        from evaluation.replay import replay_file
        wav = os.path.join(HERE, "data", "synthetic.wav")
        labels = os.path.join(HERE, "data", "synthetic.labels.txt")
        if not (os.path.exists(wav) and os.path.exists(labels)):
            self.skipTest("run make_synthetic.py first")
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "run.jsonl")
            replay_file(wav, "energy", out_path=log)
            r = score_log(log, labels, exclude_start=0.0)
        self.assertGreater(r["strict"]["merged"]["breath (inhale|exhale)"]["frame"]["f1"], 0.7)
        lat = r["latency"]["hold_in"]
        self.assertEqual(lat["n_missed"], 0)
        # silence starts at 18.4 s; the detector needs ~1.5 s of silence plus
        # its confirmation wait before it dares call it a hold
        self.assertTrue(1.0 < lat["latency_s"]["median"] < 3.0, lat)

    def test_plot_is_written_and_paged(self):
        from evaluation.plot import plot_run
        from evaluation.replay import replay_file
        wav = os.path.join(HERE, "data", "synthetic.wav")
        labels = os.path.join(HERE, "data", "synthetic.labels.txt")
        if not (os.path.exists(wav) and os.path.exists(labels)):
            self.skipTest("run make_synthetic.py first")
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "run.jsonl")
            replay_file(wav, "energy", out_path=log)
            one = plot_run(log, labels, os.path.join(tmp, "a.png"), 0.0, window=0)
            self.assertEqual(len(one), 1)
            self.assertGreater(os.path.getsize(one[0]), 1000)
            paged = plot_run(log, labels, os.path.join(tmp, "b.png"), 0.0, window=10)
            self.assertGreater(len(paged), 1)
            bare = os.path.join(tmp, "bare.jsonl")
            replay_file(wav, "energy", out_path=bare, frames=False)
            # no frames in the log: the plot is still made (waveform, no envelope row)
            no_env = plot_run(bare, labels, os.path.join(tmp, "c.png"), 0.0, window=0)
            self.assertEqual(len(no_env), 1)
            self.assertTrue(os.path.exists(no_env[0]))
            # audio not found: still plots, without the waveform
            gone = plot_run(bare, labels, os.path.join(tmp, "d.png"), 0.0, window=0,
                            audio_path=os.path.join(tmp, "missing.wav"))
            self.assertTrue(os.path.exists(gone[0]))


class TestWarmupExclusion(unittest.TestCase):
    def test_each_detector_gets_its_own_warmup_time(self):
        for name, expected in (("band", 0.2), ("energy", 2.5), ("threshold", 0.0)):
            p = getattr(make_detector(name), "p")
            meta = {"detector": name, "params": dataclasses.asdict(p)}
            self.assertEqual(warmup_seconds(meta), expected, name)

    def test_an_overridden_warmup_counts_and_a_bare_log_has_none(self):
        self.assertEqual(warmup_seconds({"detector": "band", "params": {"warmup_s": 1.5}}), 1.5)
        self.assertEqual(warmup_seconds({"detector": "band"}), 0.0)


if __name__ == "__main__":
    unittest.main()
