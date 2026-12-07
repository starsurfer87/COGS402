"""
Tests for detectors/band.py on synthetic audio with known timings.

  "in"  = flat (white) noise: a flat spectrum, like an inhale
  "ex"  = noise limited to 100-400 Hz: low-heavy, like an exhale
  a little white noise runs underneath everything as the noise floor

    python -m unittest discover -s breath/tests -v
"""

import dataclasses
import os
import sys
import unittest

import numpy as np
from scipy.signal import butter, sosfilt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from core.model import Assertion                          # noqa: E402
from detectors import load_param_file, make_detector      # noqa: E402
from evaluation.replay import replay                      # noqa: E402

SR = 16000
FLOOR_RMS = 0.0003
RMS = {"in": 0.02, "ex": 0.05, "qx": 0.006}      # "qx": low-heavy like an exhale but quiet


def _noise(kind: str, dur: float, rng) -> np.ndarray:
    x = rng.standard_normal(int(dur * SR))
    if kind in ("ex", "qx"):
        x = sosfilt(butter(4, [100 / 8000, 400 / 8000], "band", output="sos"), x)
    return x / np.sqrt(np.mean(x ** 2)) * RMS[kind]


def scene(parts, total, seed=1) -> np.ndarray:
    """parts: [(kind, start_s, dur_s), ...] over `total` seconds of floor noise."""
    rng = np.random.default_rng(seed)
    audio = rng.standard_normal(int(total * SR)) * FLOOR_RMS
    for kind, start, dur in parts:
        i = int(start * SR)
        audio[i:i + int(dur * SR)] += _noise(kind, dur, rng)
    return audio.astype(np.float32)


def run(audio, **params):
    det = make_detector("band", {k: str(v) for k, v in params.items()})
    return [o for o in replay(det, audio) if isinstance(o, Assertion)]


def of(outs, kind=None, state=None):
    return [a for a in outs if (kind is None or a.kind == kind) and (state is None or a.state == state)]


class TestOnsets(unittest.TestCase):
    def test_onset_is_announced_quickly_and_backdated_to_the_real_start(self):
        outs = run(scene([("in", 1.0, 0.6)], 3.0))
        start = of(outs, "start")[0]
        self.assertEqual(start.state, "inhale")
        self.assertLess(start.emitted_at - 1.0, 0.10)        # announced within 100 ms of the sound starting
        self.assertLessEqual(start.frm, start.emitted_at)
        self.assertAlmostEqual(start.frm, 1.0, delta=0.06)   # backdated to about when it began

    def test_fewer_confirmation_frames_means_an_earlier_onset(self):
        fast = of(run(scene([("in", 1.0, 0.6)], 3.0), onset_confirm_frames=1), "start")[0]
        slow = of(run(scene([("in", 1.0, 0.6)], 3.0), onset_confirm_frames=8), "start")[0]
        self.assertLess(fast.emitted_at, slow.emitted_at)
        self.assertAlmostEqual(slow.emitted_at - fast.emitted_at, 0.07, delta=0.04)

    def test_a_click_shorter_than_the_confirmation_starts_nothing(self):
        audio = scene([], 3.0)
        audio[int(1.0 * SR):int(1.01 * SR)] += (np.random.default_rng(3).standard_normal(
            int(0.01 * SR)) * 0.004).astype(np.float32)        # a 10 ms click, about 22 dB above the floor
        self.assertEqual(of(run(audio), "start"), [])

    def test_a_long_start_in_digital_silence_does_not_trigger_anything(self):
        audio = scene([("in", 2.0, 0.6)], 4.0)
        audio[:int(1.0 * SR)] = 0.0                            # recording starts with exact zeros
        outs = run(audio)
        starts = of(outs, "start")
        self.assertEqual(len(starts), 1)
        self.assertGreater(starts[0].frm, 1.9)


class TestLabelling(unittest.TestCase):
    def test_spectrum_names_the_phase_even_when_it_breaks_alternation(self):
        # exhale first, then two inhales in a row, then two exhales in a row
        parts = [("ex", 1.0, 0.6), ("in", 2.2, 0.5), ("in", 3.4, 0.5),
                 ("ex", 4.6, 0.6), ("ex", 5.8, 0.6)]
        starts = of(run(scene(parts, 7.5)), "start")
        self.assertEqual([a.state for a in starts], ["exhale", "inhale", "inhale", "exhale", "exhale"])

    def test_alternation_mode_ignores_the_spectrum(self):
        parts = [("ex", 1.0, 0.6), ("ex", 2.4, 0.6), ("ex", 3.8, 0.6)]
        starts = of(run(scene(parts, 5.0), spectral_label=False), "start")
        self.assertEqual([a.state for a in starts], ["inhale", "exhale", "inhale"])

    def test_a_wrong_first_guess_is_flipped_once_more_audio_arrives(self):
        # 40 ms of flat noise (looks like an inhale), then a low-heavy exhale
        # (a short confirmation, so the guess is made before the exhale's character is audible;
        # with the default 80 ms the detector hears the exhale first and guesses right)
        parts = [("in", 1.0, 0.04), ("ex", 1.04, 0.7)]
        outs = run(scene(parts, 3.0), onset_confirm_frames=3)
        start = of(outs, "start")[0]
        flips = of(outs, "flip")
        self.assertEqual(start.state, "inhale")
        self.assertEqual(len(flips), 1)
        self.assertEqual((flips[0].state, flips[0].corrected), ("exhale", "auto"))
        self.assertEqual(flips[0].frm, start.frm)              # same phase, relabelled
        self.assertGreater(flips[0].emitted_at, start.emitted_at)
        self.assertLess(flips[0].emitted_at - start.emitted_at, 0.2)

    def test_inhale_flowing_straight_into_exhale_is_split_at_the_change(self):
        parts = [("in", 1.0, 0.5), ("ex", 1.5, 0.6)]            # no silence between them
        outs = run(scene(parts, 3.0))
        starts = of(outs, "start")
        self.assertEqual([a.state for a in starts], ["inhale", "exhale"])
        self.assertAlmostEqual(starts[1].frm, 1.5, delta=0.12)
        end = [a for a in of(outs, "end") if a.frm < 1.8][0]    # the inhale closed where the exhale began
        self.assertEqual(end.frm, starts[1].frm)


class TestLoudnessCue(unittest.TestCase):
    # four phases teach the typical inhale and exhale levels, then a quiet sound with an exhale's spectrum
    PARTS = [("ex", 1.0, 0.6), ("in", 2.2, 0.6), ("ex", 3.4, 0.6), ("in", 4.6, 0.6), ("qx", 6.0, 0.6)]

    @staticmethod
    def final_label(outs, frm, tol=0.15):
        """The last state announced (start or flip) for the phase that began near `frm`."""
        states = [a.state for a in outs if a.kind in ("start", "flip") and abs(a.frm - frm) < tol]
        return states[-1] if states else None

    def test_spectrum_alone_calls_a_quiet_low_heavy_sound_an_exhale(self):
        outs = run(scene(self.PARTS, 7.2))
        self.assertEqual(self.final_label(outs, 6.0), "exhale")

    def test_loudness_cue_relabels_it_inhale_once_the_peak_is_known(self):
        outs = run(scene(self.PARTS, 7.2), level_weight_db=20)
        self.assertEqual(self.final_label(outs, 6.0), "inhale")
        flip = [a for a in of(outs, "flip") if abs(a.frm - 6.0) < 0.15]
        self.assertEqual([(f.state, f.corrected) for f in flip], [("inhale", "auto")])
        end = [a for a in of(outs, "end") if abs(a.frm - 6.6) < 0.4][-1]
        self.assertLessEqual(flip[0].emitted_at, end.emitted_at)       # announced before the phase's end

    def test_loudness_cue_does_not_change_the_labels_of_the_normal_phases(self):
        a = [(x.state, x.kind) for x in run(scene(self.PARTS[:4], 6.0))]
        b = [(x.state, x.kind) for x in run(scene(self.PARTS[:4], 6.0), level_weight_db=10)]
        self.assertEqual(a, b)

    def test_loudness_cue_stays_off_until_exhales_are_clearly_louder(self):
        # the cue needs the exhale reference to exceed the inhale one by level_min_gap_db
        outs = run(scene(self.PARTS, 7.2), level_weight_db=10, level_min_gap_db=100)
        self.assertEqual(self.final_label(outs, 6.0), "exhale")


class TestHoldsAndDips(unittest.TestCase):
    def test_silence_longer_than_hold_min_becomes_a_hold_backdated_to_its_start(self):
        parts = [("in", 1.0, 0.6), ("ex", 4.0, 0.6)]
        outs = run(scene(parts, 5.0))
        hold = of(outs, "hold")
        self.assertEqual([h.state for h in hold], ["hold_in"])
        self.assertAlmostEqual(hold[0].frm, 1.6, delta=0.25)    # about when the inhale ended
        self.assertGreaterEqual(hold[0].emitted_at - hold[0].frm, 0.5 - 1e-9)   # recognised after hold_min_s
        self.assertLess(hold[0].emitted_at - hold[0].frm, 0.75)

    def test_hold_after_an_exhale_is_a_hold_out(self):
        outs = run(scene([("in", 1.0, 0.5), ("ex", 2.0, 0.6), ("in", 5.0, 0.5)], 5.6))
        self.assertEqual([h.state for h in of(outs, "hold")], ["hold_out"])

    def test_hold_min_s_is_a_parameter(self):
        parts = [("in", 1.0, 0.6), ("ex", 2.9, 0.6)]            # a 1.3 s gap
        self.assertEqual(len(of(run(scene(parts, 4.0), hold_min_s=0.5), "hold")), 1)
        self.assertEqual(of(run(scene(parts, 4.0), hold_min_s=2.0), "hold"), [])

    def test_a_pause_shorter_than_hold_min_is_not_a_hold(self):
        outs = run(scene([("in", 1.0, 0.5), ("ex", 1.9, 0.5)], 2.8))   # a 0.4 s gap
        self.assertEqual(of(outs, "hold"), [])

    def test_a_short_dip_inside_a_phase_resumes_it(self):
        audio = scene([("ex", 1.0, 1.2)], 3.0)
        audio[int(1.6 * SR):int(1.9 * SR)] = np.random.default_rng(5).standard_normal(
            int(0.3 * SR)).astype(np.float32) * FLOOR_RMS       # a 300 ms dropout
        outs = run(audio, bridge_gap_s=0.5)
        self.assertEqual(len(of(outs, "start")), 1)
        self.assertGreaterEqual(len(of(outs, "resume")), 1)
        self.assertEqual(of(outs, "resume")[0].state, "exhale")

    def test_no_bridging_when_bridge_gap_is_zero(self):
        audio = scene([("ex", 1.0, 1.2)], 3.0)
        audio[int(1.6 * SR):int(1.9 * SR)] = 0.0
        outs = run(audio, bridge_gap_s=0)
        self.assertEqual(of(outs, "resume"), [])
        self.assertGreaterEqual(len(of(outs, "start")), 2)


class TestPlumbing(unittest.TestCase):
    def test_every_assertion_is_causal_and_well_ordered(self):
        parts = [("in", 1.0, 0.5), ("ex", 1.5, 0.6), ("in", 3.5, 0.5), ("ex", 5.0, 0.7)]
        last = 0.0
        for a in run(scene(parts, 7.0)):
            self.assertLessEqual(a.frm, a.emitted_at + 1e-9)
            self.assertGreaterEqual(a.emitted_at, last - 1e-9)
            last = a.emitted_at

    def test_each_end_carries_the_phase_peak(self):
        outs = run(scene([("in", 1.0, 0.5), ("ex", 3.0, 0.6)], 5.0))
        peaks = [a.segment["peak"] for a in of(outs, "end")]
        self.assertEqual(len(peaks), 2)
        self.assertLess(peaks[0], peaks[1])                     # the exhale is louder than the inhale

    def test_every_parameter_can_be_overridden_from_the_command_line_form(self):
        det = make_detector("band", {"on_db": "10", "spectral_label": "false", "onset_confirm_frames": "2"})
        self.assertEqual((det.p.on_db, det.p.spectral_label, det.p.onset_confirm_frames), (10.0, False, 2))

    def test_saved_parameter_file_loads_and_covers_every_field(self):
        path = os.path.join(os.path.dirname(__file__), "..", "detectors",
                            "band_mouth_breathing_defaults.json")
        saved = load_param_file(path)
        det = make_detector("band", saved)
        self.assertEqual(dataclasses.asdict(det.p), saved)
        self.assertEqual(set(saved), {f.name for f in dataclasses.fields(det.p)})

    def test_float_parameters_keep_their_decimals(self):
        det = make_detector("band", {"attack_ms": "22.5", "low_lo": 90.5})
        self.assertEqual((det.p.attack_ms, det.p.low_lo), (22.5, 90.5))


if __name__ == "__main__":
    unittest.main()
