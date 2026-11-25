"""
Tests for evaluation/sweep.py: grid expansion, setting labels and pooling.
The replay and scoring it calls are tested elsewhere (test_evaluation.py).

    python -m unittest discover -s breath/tests -v
"""

import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from evaluation import sweep                              # noqa: E402


def row(rec, tp, fp, fn, spurious, lat_in, lat_ex, starts=10, flips=1, scored=60.0, holds=None):
    labels = ("inhale", "exhale", "hold_in", "hold_out")

    def seg(t, f, n, sp):
        return {"tp": t, "fp": f, "fn": n, "spurious": sp, "n_true": t + n, "n_pred": t + f}

    z = {"tp": 0, "fp": 0, "fn": 0, "spurious": 0, "n_true": 0, "n_pred": 0}
    per = {"inhale": seg(tp, fp, fn, spurious), "exhale": seg(tp, fp, fn, spurious),
           "hold_in": dict(holds or z), "hold_out": z}
    frame = {l: {"tp": per[l]["tp"], "fp": per[l]["fp"], "fn": per[l]["fn"]} for l in labels}
    lat = {"inhale": {"lat": lat_in, "missed": 1, "n_true": tp + fn},
           "exhale": {"lat": lat_ex, "missed": 0, "n_true": tp + fn},
           "hold_in": {"lat": [], "missed": 0, "n_true": (holds or z)["n_true"]},
           "hold_out": {"lat": [], "missed": 0, "n_true": 0}}
    return {"rec": rec, "setting": "s", "scored_s": scored, "starts": starts, "flips": flips,
            "latency": lat,
            "strict": {"segment": per, "frame": frame},
            "corrected": {"segment": per, "frame": frame}}


class TestGrid(unittest.TestCase):
    def test_parse_grid_splits_values(self):
        self.assertEqual(sweep.parse_grid(["a=1,2", "b=x"]), [("a", ["1", "2"]), ("b", ["x"])])
        with self.assertRaises(SystemExit):
            sweep.parse_grid(["nonsense"])

    def test_expand_is_the_cartesian_product_over_the_fixed_params(self):
        grid = sweep.parse_grid(["a=1,2", "b=x,y"])
        got = sweep.expand(grid, {"c": "9"})
        self.assertEqual(len(got), 4)
        self.assertEqual({tuple(sorted(d.items())) for d in got},
                         {(("a", a), ("b", b), ("c", "9")) for a in "12" for b in "xy"})

    def test_no_grid_means_one_setting_called_defaults(self):
        got = sweep.expand([], {})
        self.assertEqual(got, [{}])
        self.assertEqual(sweep.setting_label({}, []), "(defaults)")

    def test_setting_label_lists_the_grid_keys_only(self):
        self.assertEqual(sweep.setting_label({"a": "1", "c": "9"}, ["a"]), "a=1")

    def test_slug_is_safe_for_a_file_name(self):
        self.assertNotIn(" ", sweep.slug("a=1 b=(x)"))
        self.assertNotIn("(", sweep.slug("a=1 b=(x)"))


class TestPool(unittest.TestCase):
    def test_counts_are_pooled_not_averaged(self):
        a = row("a", tp=8, fp=2, fn=0, spurious=1, lat_in=[0.1, 0.2], lat_ex=[0.0])
        b = row("b", tp=2, fp=0, fn=0, spurious=0, lat_in=[0.3], lat_ex=[0.1])
        s = sweep.pool([a, b])
        # phases = inhale + exhale: tp 20, fp 4, fn 0
        self.assertAlmostEqual(s["seg_f1_strict"], 2 * 20 / (2 * 20 + 4 + 0))
        self.assertEqual(s["fp_strict"], 4)
        self.assertEqual(s["spur_strict"], 2)
        self.assertAlmostEqual(s["spur_per_min"], 2 / (120 / 60))

    def test_latency_is_the_median_of_all_the_raw_values(self):
        a = row("a", 1, 0, 0, 0, lat_in=[0.1, 0.2], lat_ex=[0.0])
        b = row("b", 1, 0, 0, 0, lat_in=[0.9], lat_ex=[0.0])
        self.assertAlmostEqual(sweep.pool([a, b])["lat_inhale"], 0.2)      # median of 0.1, 0.2, 0.9

    def test_flips_are_per_100_phase_starts(self):
        s = sweep.pool([row("a", 1, 0, 0, 0, [0.1], [0.1], starts=20, flips=1),
                        row("b", 1, 0, 0, 0, [0.1], [0.1], starts=30, flips=2)])
        self.assertAlmostEqual(s["flips_per_100"], 100 * 3 / 50)

    def test_hold_scores_only_appear_when_the_recordings_have_holds(self):
        none = sweep.pool([row("a", 1, 0, 0, 0, [0.1], [0.1])])
        self.assertFalse(none["has_holds"])
        self.assertNotIn("hold_f1", none)
        holds = {"tp": 3, "fp": 1, "fn": 1, "spurious": 0, "n_true": 4, "n_pred": 4}
        some = sweep.pool([row("a", 1, 0, 0, 0, [0.1], [0.1], holds=holds)])
        self.assertTrue(some["has_holds"])
        self.assertAlmostEqual(some["hold_f1"], 2 * 3 / (2 * 3 + 1 + 1))

    def test_undefined_scores_are_nan_not_an_error(self):
        s = sweep.pool([row("a", 0, 0, 0, 0, [], [])])
        self.assertTrue(math.isnan(s["seg_f1_strict"]))
        self.assertTrue(math.isnan(s["lat_inhale"]))

    def test_table_formats_without_error(self):
        s = sweep.pool([row("a", 8, 2, 0, 1, [0.1], [0.0])])
        text = sweep.format_table("x", [("(defaults)", s), ("a=1", s)])
        self.assertIn("(defaults)", text)
        self.assertIn("segF1 str", text)


if __name__ == "__main__":
    unittest.main()
