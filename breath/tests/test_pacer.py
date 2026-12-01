"""
Tests for the pacer: sequence files, the timeline, the match metric, the
controller (on / off / switch) and band's pacer prior.

    python -m unittest discover -s breath/tests -v
"""

import contextlib
import csv
import io
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from core.model import Assertion                                       # noqa: E402
from detectors import make_detector                                    # noqa: E402
from evaluation.pacer_match import grace_alternative, match_arrays    # noqa: E402
from evaluation.replay import replay                                   # noqa: E402
from pacer.control import PacerController, parse_cmd                   # noqa: E402
from pacer.match import PacerMatch                                     # noqa: E402
from pacer.schedule import Pacer                                       # noqa: E402
from pacer.sequences import (SequenceError, find, load_sequences,      # noqa: E402
                             parse_sequences)
from simulate import Simulator                                         # noqa: E402
from sinks import Sinks                                                # noqa: E402
from test_band import scene                                            # noqa: E402

SEQS = load_sequences()
A52, BOX = SEQS["a52"], SEQS["box"]


def seq_json(*steps, sid="x"):
    return {"sequences": [{"id": sid, "steps": [{"state": s, "s": d} for s, d in steps]}]}


# ── sequences ─────────────────────────────────────────────────────────────────

class TestSequences(unittest.TestCase):
    def test_default_file_has_a52_and_box(self):
        self.assertEqual([(s, d) for s, d in A52.steps],
                         [("inhale", 5.0), ("exhale", 5.0), ("hold_out", 2.0)])
        self.assertEqual(A52.cycle_s, 12.0)
        self.assertEqual(BOX.cycle_s, 16.0)
        self.assertEqual([s for s, _ in BOX.steps], ["inhale", "hold_in", "exhale", "hold_out"])

    def test_lookup_ignores_case_and_unknown_ids_name_the_choices(self):
        self.assertIs(find(SEQS, "  A52 "), A52)
        with self.assertRaisesRegex(SequenceError, "a52, box"):
            find(SEQS, "nope")

    def test_bad_files_are_rejected_with_the_sequence_named(self):
        bad = [
            ({"sequences": {}}, "sequences"),
            (seq_json(("inhale", 4), ("sigh", 2)), "'x', step 2: state 'sigh'"),
            (seq_json(("inhale", 0)), "step 1: \"s\" must be a number > 0"),
            (seq_json(("inhale", "4")), "must be a number"),
            (seq_json(("hold_in", 4), ("hold_out", 4)), "at least one inhale or exhale"),
            ({"sequences": [{"steps": [{"state": "inhale", "s": 1}]}]}, "#1: missing \"id\""),
            ({"sequences": [{"id": "a", "steps": []}]}, "non-empty"),
            ({"sequences": [seq_json(("inhale", 1), sid="A")["sequences"][0],
                            seq_json(("exhale", 1), sid="a")["sequences"][0]]}, "duplicate"),
        ]
        for data, msg in bad:
            with self.subTest(msg=msg):
                with self.assertRaisesRegex(SequenceError, msg):
                    parse_sequences(data)

    def test_load_reports_bad_json_and_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "s.json")
            with open(p, "w") as f:
                f.write("{not json")
            with self.assertRaisesRegex(SequenceError, "invalid JSON"):
                load_sequences(p)
            with self.assertRaises(SequenceError):
                load_sequences(os.path.join(tmp, "missing.json"))


# ── timeline ──────────────────────────────────────────────────────────────────

class TestSchedule(unittest.TestCase):
    def test_state_at_steps_and_cycles(self):
        p = Pacer(A52, start=10.0)
        self.assertIsNone(p.state_at(9.9))
        cases = [(10.0, "inhale", 0, 0), (14.99, "inhale", 0, 0), (15.0, "exhale", 1, 0),
                 (20.5, "hold_out", 2, 0), (22.0, "inhale", 0, 1), (47.0, "inhale", 0, 3),
                 (52.0, "exhale", 1, 3)]
        for t, state, step, cycle in cases:
            st = p.state_at(t)
            self.assertEqual((st.state, st.step, st.cycle), (state, step, cycle), t)
        self.assertAlmostEqual(p.state_at(12.5).progress(12.5), 0.5)

    def test_advance_announces_every_step_once_in_order(self):
        p = Pacer(BOX, start=0.0)
        seen = []
        for k in range(0, 3300):                      # 33 s in 10 ms ticks
            seen += p.advance(k * 0.01)
        self.assertEqual([(s.state, s.cycle) for s in seen],
                         [("inhale", 0), ("hold_in", 0), ("exhale", 0), ("hold_out", 0),
                          ("inhale", 1), ("hold_in", 1), ("exhale", 1), ("hold_out", 1),
                          ("inhale", 2)])
        self.assertEqual([s.t for s in seen], [0, 4, 8, 12, 16, 20, 24, 28, 32])
        self.assertEqual(p.advance(32.5), [])

    def test_expected_label_during_a_hold_is_the_next_breathing_step(self):
        p = Pacer(BOX, start=0.0)
        self.assertEqual([p.expected_label(t) for t in (1, 5, 9, 13)],
                         ["inhale", "exhale", "exhale", "inhale"])
        self.assertIsNone(p.expected_label(-1))

    def test_segments_cover_the_window(self):
        segs = Pacer(A52, start=0.0).segments(3.0, 15.0)
        self.assertEqual([(s.start, s.end, s.label) for s in segs],
                         [(3.0, 5.0, "inhale"), (5.0, 10.0, "exhale"),
                          (10.0, 12.0, "hold_out"), (12.0, 15.0, "inhale")])


# ── metric ────────────────────────────────────────────────────────────────────

def codes(*runs_):
    """codes((1, 300), (2, 200)) -> 300 frames of 1 then 200 of 2."""
    return np.concatenate([np.full(n, c, dtype=np.int8) for c, n in runs_])


class TestMatchArrays(unittest.TestCase):
    PACER = codes((1, 500), (2, 500), (4, 200))       # A52 at 10 ms frames

    def test_grace_accepts_only_the_previous_step_and_only_after_the_change(self):
        alt = grace_alternative(self.PACER, 50)
        self.assertEqual(set(alt[500:550]), {1})
        self.assertEqual(set(alt[1000:1050]), {2})
        self.assertEqual(set(alt[:500]), {-1})
        self.assertEqual(set(alt[550:1000]), {-1})
        self.assertEqual(set(grace_alternative(self.PACER, 50, prev_code=4)[:50]), {4})

    def test_perfect_following_scores_one_with_no_lag(self):
        r = match_arrays(self.PACER, self.PACER.copy(), [(0, 1200)], 50)
        self.assertEqual(r["agreement"], 1.0)
        self.assertAlmostEqual(r["lag_s"], 0.0)

    def test_late_within_grace_costs_nothing_but_shows_in_lag(self):
        late = codes((4, 40), (1, 500), (2, 500), (4, 160))    # 0.4 s late throughout
        r = match_arrays(self.PACER, late, [(0, 1200)], 50, prev_code=4)
        self.assertEqual(r["agreement"], 1.0)
        self.assertAlmostEqual(r["lag_s"], 0.4)

    def test_late_beyond_grace_costs_the_excess(self):
        late = codes((4, 100), (1, 500), (2, 500), (4, 100))   # 1.0 s late
        r = match_arrays(self.PACER, late, [(0, 1200)], 50, prev_code=4)
        self.assertAlmostEqual(r["agreement"], 1 - 3 * 50 / 1200)   # 0.5 s lost at each of 3 changes
        self.assertAlmostEqual(r["lag_s"], 1.0)                     # (the cycle start is the window edge)

    def test_silence_that_is_not_a_hold_never_matches(self):
        det = codes((1, 500), (2, 500), (0, 200))
        r = match_arrays(self.PACER, det, [(0, 1200)], 50)
        self.assertAlmostEqual(r["agreement"], 1 - 200 / 1200)    # grace accepts exhale, not none

    def test_newer_cycles_weigh_more(self):
        pacer = np.concatenate([self.PACER, self.PACER])
        det = np.concatenate([np.zeros(1200, np.int8), self.PACER])  # missed cycle 0, perfect cycle 1
        r = match_arrays(pacer, det, [(0, 1200), (1200, 2400)], 50, decay=0.8)
        self.assertAlmostEqual(r["agreement"], 1 / 1.8)
        self.assertEqual(r["per_cycle_agreement"], [0.0, 1.0])
        self.assertEqual(r["agreement_last"], 1.0)
        self.assertIsNone(r["per_cycle_lag"][0])

    def test_prior_cycles_count_as_perfect(self):
        # one missed cycle, plus 9 assumed perfect older cycles at ages 1..9
        det = np.zeros(1200, np.int8)
        r = match_arrays(self.PACER, det, [(0, 1200)], 50, decay=0.8, prior_cycles=9)
        prior_w = sum(0.8 ** a for a in range(1, 10))
        self.assertAlmostEqual(r["agreement"], prior_w / (1 + prior_w))
        self.assertEqual(r["agreement_last"], 0.0)
        self.assertEqual(r["cycles"], 1)                            # real cycles only
        self.assertEqual(r["per_cycle_agreement"], [0.0])


def simulate(seq, seconds, speed=1.0, start_cycle_offset=0.0):
    """Breathe `seq` with the simulator while a PacerMatch follows; return results."""
    sim = Simulator(steps=seq.steps, speed=speed)
    assertions = []
    m = PacerMatch(Pacer(seq, start_cycle_offset), assertions)
    results = []
    for _ in range(round(seconds / 0.05)):
        assertions += [o.to_dict() for o in sim.tick(0.05) if isinstance(o, Assertion)]
        results += m.update(sim.t)
    return results


class TestLiveMatch(unittest.TestCase):
    def test_breathing_the_pacer_exactly_scores_about_one(self):
        for seq in (A52, BOX):
            with self.subTest(seq=seq.id):
                res = simulate(seq, 6 * seq.cycle_s)
                self.assertEqual([r["cycle"] for r in res], [0, 1, 2, 3, 4])
                self.assertGreater(res[-1]["agreement"], 0.97)
                self.assertAlmostEqual(res[-1]["lag_s"], 0.0, delta=0.06)

    def test_window_is_ten_cycles(self):
        res = simulate(A52, 14 * 12)
        self.assertEqual(res[-1]["cycles"], 10)

    def test_breathing_too_fast_scores_lower(self):
        on, fast = simulate(A52, 60)[-1], simulate(A52, 60, speed=1.3)[-1]
        self.assertLess(fast["agreement"], on["agreement"] - 0.2)

    def test_a_flip_relabels_the_past(self):
        # An exhale reported as an inhale, corrected later: the score uses the correction.
        p = Pacer(A52, 0.0)
        a = [Assertion(0.1, 0.0, "inhale", "start").to_dict(),
             Assertion(5.1, 5.0, "inhale", "start").to_dict(),      # wrong label
             Assertion(10.1, 10.0, "none", "end").to_dict(),
             Assertion(10.6, 10.0, "hold_in", "hold").to_dict()]
        # agreement_last: cycle 0 on its own (the weighted agreement also holds the
        # assumed perfect cycles that fill the window early in a run)
        before = PacerMatch(p, a).score(0)["agreement_last"]
        a += [Assertion(11.0, 5.0, "exhale", "revise", to=10.0).to_dict(),
              Assertion(11.0, 10.0, "hold_out", "flip", corrected="auto").to_dict()]
        after = PacerMatch(p, a).score(0)["agreement_last"]
        self.assertLess(before, 0.5)
        self.assertEqual(after, 1.0)


# ── controller and sinks ──────────────────────────────────────────────────────

def events(msgs):
    return [m["event"] for m in msgs]


class TestController(unittest.TestCase):
    def test_off_by_default_produces_nothing(self):
        c = PacerController()
        self.assertFalse(c.active)
        self.assertEqual(c.tick(100.0), [])
        self.assertEqual(c.stop(1.0), [])
        self.assertIsNone(c.prior(1.0))

    def test_start_sends_start_then_the_first_step(self):
        msgs = PacerController(t0=1000.0).start("box", 2.0)
        self.assertEqual(events(msgs), ["pacer_start", "pacer"])
        self.assertEqual(msgs[0]["steps"][1], {"state": "hold_in", "s": 4.0})
        self.assertEqual((msgs[1]["state"], msgs[1]["timestamp"]), ("inhale", 1002.0))

    def test_switching_stops_the_old_pacer_and_clears_the_match_history(self):
        c = PacerController()
        c.start("a52", 0.0)
        c.tick(40.0)
        old = c.match
        self.assertGreater(old._next, 0)
        msgs = c.command({"cmd": "pacer", "sequence": "box"}, 40.0)
        self.assertEqual(events(msgs), ["pacer_stop", "pacer_start", "pacer"])
        self.assertEqual((msgs[0]["sequence"], msgs[0]["reason"]), ("a52", "switch"))
        self.assertIsNot(c.match, old)
        self.assertEqual(c.match._next, 0)
        self.assertEqual(c.pacer.start, 40.0)

    def test_toggle_restarts_the_last_sequence(self):
        c = PacerController()
        self.assertEqual(c.toggle(0.0)[0]["sequence"], "a52")          # first in the file
        c.command({"cmd": "pacer", "sequence": "box"}, 1.0)
        self.assertEqual(events(c.toggle(2.0)), ["pacer_stop"])
        self.assertEqual(c.toggle(3.0)[0]["sequence"], "box")

    def test_bad_commands_are_reported_not_raised(self):
        c = PacerController()
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(c.command({"cmd": "pacer", "sequence": "nope"}, 0.0), [])
        self.assertIn("unknown pacer sequence", err.getvalue())
        self.assertFalse(c.active)

    def test_prior_follows_the_pacer_only_while_enabled_and_running(self):
        c = PacerController(prior=True)
        self.assertIsNone(c.prior(1.0))
        c.start("box", 0.0)
        self.assertEqual(c.prior(5.0), "exhale")
        c.stop(6.0)
        self.assertIsNone(c.prior(7.0))
        off = PacerController(prior=False)
        off.start("box", 0.0)
        self.assertIsNone(off.prior(5.0))

    def test_parse_cmd(self):
        self.assertEqual(parse_cmd("pacer=box"), {"cmd": "pacer", "sequence": "box"})
        self.assertEqual(parse_cmd("pacer_stop"), {"cmd": "pacer_stop"})
        self.assertEqual(parse_cmd("inhale"), "inhale")


class FakeOsc:
    def __init__(self):
        self.sent = []

    def send_message(self, address, args):
        self.sent.append((address, args))


class TestSinks(unittest.TestCase):
    def test_pacer_messages_go_to_their_own_csv_and_osc(self):
        c = PacerController()
        msgs = c.start("a52", 0.0) + c.tick(30.0) + c.stop(30.0)
        osc = FakeOsc()
        with tempfile.TemporaryDirectory() as tmp:
            main, pcsv = os.path.join(tmp, "b.csv"), os.path.join(tmp, "p.csv")
            s = Sinks(main, osc_client=osc, pacer_csv_path=pcsv)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                for m in msgs:
                    s.send(m)
            s.close()
            with open(main) as f:
                self.assertEqual(len(f.readlines()), 1)                 # header only
            with open(pcsv, newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual([r["event"] for r in rows], events(msgs))
        self.assertEqual(len(out.getvalue().splitlines()), len(msgs))
        addrs = {a for a, _ in osc.sent}
        self.assertEqual(addrs, {"/breath/pacer/start", "/breath/pacer",
                                 "/breath/pacer/match", "/breath/pacer/stop"})
        self.assertIn("pacer_match", events(msgs))

    def test_no_pacer_no_pacer_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            pcsv = os.path.join(tmp, "p.csv")
            Sinks(os.path.join(tmp, "b.csv"), pacer_csv_path=pcsv).close()
            self.assertFalse(os.path.exists(pcsv))


# ── band prior ────────────────────────────────────────────────────────────────

class TestBandPrior(unittest.TestCase):
    PARTS = [("ex", 1.0, 0.6), ("ex", 2.4, 0.6), ("ex", 3.8, 0.6)]

    def starts(self, prior, **params):
        det = make_detector("band", {k: str(v) for k, v in params.items()})
        det.prior = prior
        outs = replay(det, scene(self.PARTS, 5.0))
        return [o.state for o in outs if isinstance(o, Assertion) and o.kind == "start"]

    def test_no_prior_is_alternation(self):
        self.assertEqual(self.starts(None, spectral_label=False), ["inhale", "exhale", "inhale"])

    def test_prior_replaces_alternation_at_the_onset(self):
        asked = []

        def prior(t):
            asked.append(t)
            return "exhale"
        self.assertEqual(self.starts(prior, spectral_label=False), ["exhale"] * 3)
        self.assertEqual(len(asked), 3)
        for t, (_, start, _) in zip(asked, self.PARTS):
            self.assertAlmostEqual(t, start, delta=0.1)          # asked at the sound's start

    def test_prior_returning_none_falls_back_to_alternation(self):
        self.assertEqual(self.starts(lambda t: None, spectral_label=False),
                         ["inhale", "exhale", "inhale"])

    def test_strong_spectral_evidence_still_wins_over_the_prior(self):
        self.assertEqual(self.starts(lambda t: "inhale"), ["exhale"] * 3)

    def test_energy_has_no_prior(self):
        self.assertFalse(hasattr(make_detector("energy"), "prior"))


if __name__ == "__main__":
    unittest.main()
