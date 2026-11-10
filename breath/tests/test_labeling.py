"""
Tests for the labeling tool (labeling/DESIGN.md): key events to segments,
label file I/O, waveform peaks, the session, and the HTTP API. The recording
pipeline is tested with a fake recorder, so no microphone is needed.

Run from the repo root:  python -m unittest discover -s breath/tests -v
"""

import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BREATH = os.path.dirname(HERE)
sys.path.insert(0, BREATH)

from annotations import AnnotationError, Segment, parse_labels, validate   # noqa: E402
from labeling import session as session_mod                                # noqa: E402
from labeling.holds import (DEFAULT_HOLD_MIN, derive_holds,               # noqa: E402
                            derive_outer_ignores, split_holds,
                            split_outer_ignores, with_holds)
from labeling.labels_io import (format_labels, labels_path_for,            # noqa: E402
                                read_labels, save_labels)
from labeling.marking import KeyEvent, events_to_segments                  # noqa: E402
from labeling.recorder import Recorder                                     # noqa: E402
from labeling.server import make_server                                    # noqa: E402
from labeling.session import Session, SessionError, compute_peaks, loud_peak   # noqa: E402

SYNTH_WAV = os.path.join(HERE, "data", "synthetic.wav")
SYNTH_LABELS = os.path.join(HERE, "data", "synthetic.labels.txt")


def down(t, label):
    return KeyEvent(t, label, True)


def up(t, label):
    return KeyEvent(t, label, False)


def tuples(segs):
    return [(s.start, s.end, s.label) for s in segs]


class TestMarking(unittest.TestCase):
    def test_hold_to_mark_with_reaction_lag(self):
        segs = events_to_segments([down(5.0, "inhale"), up(7.0, "inhale")], 20.0,
                                  lag_start=0.2, lag_end=0.1)
        self.assertEqual(tuples(segs), [(4.8, 6.9, "inhale")])

    def test_zero_lag_keeps_key_times(self):
        segs = events_to_segments([down(1.0, "exhale"), up(2.5, "exhale")], 10.0, 0, 0)
        self.assertEqual(tuples(segs), [(1.0, 2.5, "exhale")])

    def test_pressing_another_phase_closes_the_open_one(self):
        # inhale key never released before exhale is pressed
        segs = events_to_segments([down(1.0, "inhale"), down(3.0, "exhale"),
                                   up(3.1, "inhale"), up(5.0, "exhale")], 10.0, 0.2, 0.2)
        self.assertEqual(tuples(segs), [(0.8, 2.8, "inhale"), (2.8, 4.8, "exhale")])

    def test_key_autorepeat_and_stray_key_up_are_ignored(self):
        segs = events_to_segments([up(0.5, "inhale"), down(1.0, "inhale"), down(1.1, "inhale"),
                                   down(1.2, "inhale"), up(2.0, "inhale")], 10.0, 0, 0)
        self.assertEqual(tuples(segs), [(1.0, 2.0, "inhale")])

    def test_window_blur_releases_the_open_key(self):
        segs = events_to_segments([down(1.0, "inhale"), KeyEvent(2.0, None, False),
                                   up(2.5, "inhale")], 10.0, 0, 0)
        self.assertEqual(tuples(segs), [(1.0, 2.0, "inhale")])

    def test_open_key_is_closed_at_the_end_of_the_recording(self):
        segs = events_to_segments([down(8.0, "inhale")], 10.0, 0.2, 0.2)
        self.assertEqual(tuples(segs), [(7.8, 9.8, "inhale")])

    def test_both_keys_at_once_never_overlap(self):
        # exhale pressed while inhale still down, inhale released afterwards
        segs = events_to_segments([down(1.0, "inhale"), down(2.0, "exhale"),
                                   up(2.2, "inhale"), up(3.0, "exhale")], 10.0, 0, 0)
        self.assertEqual(tuples(segs), [(1.0, 2.0, "inhale"), (2.0, 3.0, "exhale")])
        validate(segs, 10.0)

    def test_clamped_to_the_recording_and_short_segments_dropped(self):
        segs = events_to_segments([down(0.1, "inhale"), up(0.5, "inhale"),       # start clamps to 0
                                   down(0.6, "exhale"), up(0.63, "exhale"),      # 30 ms: too short
                                   down(9.9, "exhale"), up(10.5, "exhale")], 10.0, 0.2, 0.2)
        self.assertEqual(tuples(segs), [(0.0, 0.3, "inhale"), (9.7, 10.0, "exhale")])

    def test_short_gap_does_not_create_overlap(self):
        # release inhale, press exhale 0.1 s later; lag_start > gap would overlap
        segs = events_to_segments([down(1.0, "inhale"), up(3.0, "inhale"),
                                   down(3.1, "exhale"), up(5.0, "exhale")], 10.0,
                                  lag_start=0.4, lag_end=0.0)
        validate(segs, 10.0)
        self.assertEqual([s.label for s in segs], ["inhale", "exhale"])
        self.assertEqual(segs[0].end, segs[1].start)

    def test_unsorted_events_are_ordered_by_time(self):
        segs = events_to_segments([up(2.0, "inhale"), down(1.0, "inhale")], 10.0, 0, 0)
        self.assertEqual(tuples(segs), [(1.0, 2.0, "inhale")])


def seg(start, end, label):
    return Segment(start, end, label)


class TestHolds(unittest.TestCase):
    def test_hold_takes_the_label_of_the_phase_before_it(self):
        segs = [seg(1, 3, "inhale"), seg(6, 8, "exhale"), seg(11, 13, "inhale")]
        self.assertEqual(tuples(derive_holds(segs, 1.5)),
                         [(3, 6, "hold_in"), (8, 11, "hold_out")])

    def test_hold_touches_both_neighbours_and_validates(self):
        segs = [seg(1, 3, "inhale"), seg(6, 8, "exhale")]
        both = segs + derive_holds(segs, 1.5)
        validate(both, 10.0)
        hold = [s for s in both if s.label == "hold_in"][0]
        self.assertEqual((hold.start, hold.end), (segs[0].end, segs[1].start))

    def test_short_gaps_are_not_holds_and_the_minimum_counts(self):
        segs = [seg(1, 3, "inhale"), seg(4.4, 6, "exhale"), seg(7.5, 9, "inhale")]
        # gaps are 1.4 s and exactly 1.5 s
        self.assertEqual(tuples(derive_holds(segs, 1.5)), [(6, 7.5, "hold_out")])
        self.assertEqual(derive_holds(segs, 2.0), [])
        self.assertEqual(len(derive_holds(segs, 1.0)), 2)

    def test_same_phase_twice_in_a_row(self):
        segs = [seg(1, 3, "exhale"), seg(6, 8, "exhale")]
        self.assertEqual(tuples(derive_holds(segs, 1.5)), [(3, 6, "hold_out")])

    def test_nothing_before_the_first_or_after_the_last_phase(self):
        self.assertEqual(derive_holds([seg(20, 22, "inhale")], 1.5), [])
        self.assertEqual(derive_holds([], 1.5), [])

    def test_touching_or_overlapping_phases_make_no_hold(self):
        self.assertEqual(derive_holds([seg(1, 3, "inhale"), seg(3, 5, "exhale")], 0.1), [])

    def test_an_ignore_region_in_the_gap_suppresses_the_hold(self):
        segs = [seg(1, 3, "inhale"), seg(8, 10, "exhale")]
        self.assertEqual(derive_holds(segs + [seg(4, 5, "ignore")], 1.5), [])
        self.assertEqual(derive_holds(segs + [seg(3.5, 9, "ignore")], 1.5), [])
        self.assertEqual(len(derive_holds(segs + [seg(11, 12, "ignore")], 1.5)), 1)   # elsewhere

    def test_with_holds_replaces_any_holds_already_present(self):
        segs = [seg(1, 3, "inhale"), seg(3, 5, "hold_out"), seg(8, 9, "exhale")]
        out = with_holds(segs, 1.5)
        self.assertEqual(tuples(out), [(1, 3, "inhale"), (3, 8, "hold_in"), (8, 9, "exhale")])
        others, holds = split_holds(out)
        self.assertEqual((len(others), len(holds)), (2, 1))


class TestOutsideIgnores(unittest.TestCase):
    def test_default_hold_minimum_is_0_3_seconds(self):
        self.assertEqual(DEFAULT_HOLD_MIN, 0.3)
        segs = [seg(1, 2, "inhale"), seg(2.35, 3, "exhale"), seg(3.2, 4, "inhale")]
        self.assertEqual(tuples(derive_holds(segs)), [(2, 2.35, "hold_in")])   # 0.35 s counts, 0.2 s doesn't

    def test_everything_before_the_first_and_after_the_last_phase(self):
        segs = [seg(4, 6, "inhale"), seg(7, 9, "exhale"), seg(12, 14, "inhale")]
        self.assertEqual(tuples(derive_outer_ignores(segs, 50.0)),
                         [(0.0, 4, "ignore"), (14, 50.0, "ignore")])

    def test_no_phases_means_nothing_to_ignore(self):
        self.assertEqual(derive_outer_ignores([], 50.0), [])
        self.assertEqual(derive_outer_ignores([seg(1, 2, "ignore")], 50.0), [])

    def test_no_sliver_when_the_breathing_reaches_the_start_or_end(self):
        segs = [seg(0.01, 2, "inhale"), seg(3, 49.99, "exhale")]
        self.assertEqual(derive_outer_ignores(segs, 50.0), [])
        self.assertEqual(tuples(derive_outer_ignores([seg(0, 2, "inhale"), seg(3, 40, "exhale")], 50.0)),
                         [(40, 50.0, "ignore")])

    def test_the_users_own_ignores_do_not_count_as_phases(self):
        segs = [seg(5, 6, "inhale"), seg(1, 2, "ignore"), seg(30, 31, "ignore")]
        self.assertEqual(tuples(derive_outer_ignores(segs, 50.0)),
                         [(0.0, 5, "ignore"), (6, 50.0, "ignore")])

    def test_split_removes_only_the_matching_ones(self):
        mine = seg(1, 2, "ignore")
        segs = [seg(4, 6, "inhale"), mine, seg(0.0, 4.0, "ignore"), seg(6.001, 50.0, "ignore"),
                seg(10, 11, "ignore")]
        rest, found = split_outer_ignores(segs, 50.0)
        self.assertEqual(len(found), 2)                       # head, and tail to within a millisecond
        self.assertEqual(tuples(rest), [(4, 6, "inhale"), (1, 2, "ignore"), (10, 11, "ignore")])

    def test_outside_ignores_never_suppress_a_hold_or_break_validation(self):
        segs = [seg(4, 5, "inhale"), seg(8, 9, "exhale")]
        everything = segs + derive_holds(segs, 0.3) + derive_outer_ignores(segs, 20.0)
        validate(everything, 20.0)
        self.assertEqual(sorted(s.label for s in everything),
                         ["exhale", "hold_in", "ignore", "ignore", "inhale"])


class TestLabelsIO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_path_is_next_to_the_audio(self):
        self.assertEqual(labels_path_for(os.path.join("a", "b", "clip.m4a")),
                         os.path.join("a", "b", "clip.labels.txt"))

    def test_round_trip_is_tab_separated_and_sorted(self):
        path = os.path.join(self.tmp, "x.labels.txt")
        save_labels(path, [Segment(5, 6.5, "exhale"), Segment(1.25, 3, "inhale"),
                           Segment(2, 2.5, "ignore")], 10.0)
        with open(path) as f:
            text = f.read()
        self.assertEqual(text, "1.250\t3.000\tinhale\n2.000\t2.500\tignore\n5.000\t6.500\texhale\n")
        segs, problems = read_labels(path, 10.0)
        self.assertEqual(problems, [])
        self.assertEqual(tuples(segs), [(1.25, 3.0, "inhale"), (2.0, 2.5, "ignore"), (5.0, 6.5, "exhale")])

    def test_invalid_labels_are_refused_and_existing_file_is_kept(self):
        path = os.path.join(self.tmp, "x.labels.txt")
        save_labels(path, [Segment(1, 2, "inhale")], 10.0)
        with self.assertRaises(AnnotationError):
            save_labels(path, [Segment(1, 3, "inhale"), Segment(2, 4, "exhale")], 10.0)   # overlap
        with self.assertRaises(AnnotationError):
            save_labels(path, [Segment(9, 11, "inhale")], 10.0)                           # past end
        with open(path) as f:
            self.assertEqual(f.read(), "1.000\t2.000\tinhale\n")
        self.assertFalse(os.path.exists(path + ".tmp"))

    def test_read_reports_problems_instead_of_raising(self):
        path = os.path.join(self.tmp, "bad.labels.txt")
        with open(path, "w") as f:
            f.write("1\t3\tinhale\n2\t4\texhale\n")
        segs, problems = read_labels(path, 10.0)
        self.assertEqual(len(segs), 2)
        self.assertTrue(problems)
        with open(path, "w") as f:
            f.write("one\ttwo\tinhale\n")
        segs, problems = read_labels(path, 10.0)
        self.assertEqual(segs, [])
        self.assertTrue(problems)

    def test_missing_file_means_no_labels(self):
        self.assertEqual(read_labels(os.path.join(self.tmp, "nope.labels.txt")), ([], []))

    def test_audacity_files_still_load(self):
        text = "\\\t100.0\t200.0\n1.000000\t2.500000\tInhale\n"
        self.assertEqual(tuples(parse_labels(text)), [(1.0, 2.5, "inhale")])


class TestPeaks(unittest.TestCase):
    def test_min_max_per_bin(self):
        audio = np.array([0, 1, -1, 0.5, -0.25, 0, 0, 0], dtype=np.float32)
        lo, hi = compute_peaks(audio, 8, 0.0, 1.0, 4)
        self.assertEqual(hi, [1.0, 0.5, 0.0, 0.0])
        self.assertEqual(lo, [0.0, -1.0, -0.25, 0.0])

    def test_range_and_edge_cases(self):
        audio = np.linspace(-1, 1, 100, dtype=np.float32)
        lo, hi = compute_peaks(audio, 100, 0.5, 5.0, 10)       # runs past the end
        self.assertEqual(len(lo), 10)
        self.assertLessEqual(hi[0], hi[-1])
        self.assertEqual(compute_peaks(audio, 100, 2.0, 3.0, 10), ([], []))
        lo, hi = compute_peaks(audio, 100, 0.0, 0.05, 200)     # more bins than samples
        self.assertEqual(len(lo), 200)


class SessionCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.wav = os.path.join(self.tmp, "synthetic.wav")
        shutil.copy(SYNTH_WAV, self.wav)
        shutil.copy(SYNTH_LABELS, os.path.join(self.tmp, "synthetic.labels.txt"))


class TestSession(SessionCase):
    def test_loads_audio_and_existing_labels_on_the_evaluator_time_base(self):
        s = Session(audio_path=self.wav)
        self.assertEqual(s.mode, "edit")
        self.assertAlmostEqual(s.duration, 50.0, places=2)
        self.assertEqual(s.problems, [])
        with open(SYNTH_LABELS) as f:
            in_file = parse_labels(f.read())
        phases, file_holds = split_holds(in_file)
        self.assertEqual(tuples(s.segs), tuples(phases))                  # editable part only
        self.assertEqual(len(file_holds), 1)
        self.assertIn((18.4, 22.6, "hold_in"), tuples(s.holds))           # the file's hold is inferred too
        self.assertEqual(s.wav()[:4], b"RIFF")

    def test_notice_when_the_files_inferred_parts_differ(self):
        # The hand-made file has no ignore before the first / after the last phase, and it
        # leaves a 2.6 s gap after an exhale (25.4-28.0) unlabelled.
        s = Session(audio_path=self.wav)
        self.assertIn((25.4, 28.0, "hold_out"), tuples(s.holds))
        self.assertIn("differ", s.notice)
        # With a 3 s minimum only the file's own hold is inferred; the ignored head and tail
        # (first phase starts at 4.0 s, last one ends at 46.0 s) are what is new.
        strict = Session(audio_path=self.wav, hold_min=3.0)
        self.assertEqual(tuples(strict.holds), [(18.4, 22.6, "hold_in")])
        self.assertEqual(tuples(strict.outer), [(0.0, 4.0, "ignore"), (46.0, 50.0, "ignore")])

    def test_save_edits_and_reload(self):
        s = Session(audio_path=self.wav)
        inferred = s.set_labels([{"start": 1, "end": 2, "label": "inhale"},
                                 {"start": 2, "end": 3.5, "label": "exhale"}])
        self.assertEqual(inferred["holds"], [])
        self.assertEqual([(o["start"], o["end"]) for o in inferred["outer"]], [(0.0, 1.0), (3.5, 50.0)])
        again = Session(audio_path=self.wav)
        self.assertEqual(tuples(again.segs), [(1.0, 2.0, "inhale"), (2.0, 3.5, "exhale")])
        self.assertEqual(again.notice, "")

    def test_saving_writes_the_inferred_holds_and_ignores_into_the_file(self):
        s = Session(audio_path=self.wav)
        inferred = s.set_labels([{"start": 1, "end": 2, "label": "inhale"},
                                 {"start": 5, "end": 6, "label": "exhale"},
                                 {"start": 9, "end": 10, "label": "inhale"}])
        self.assertEqual([(h["start"], h["end"], h["label"]) for h in inferred["holds"]],
                         [(2.0, 5.0, "hold_in"), (6.0, 9.0, "hold_out")])
        with open(os.path.join(self.tmp, "synthetic.labels.txt")) as f:
            text = f.read()
        self.assertEqual(text, "0.000\t1.000\tignore\n"
                               "1.000\t2.000\tinhale\n2.000\t5.000\thold_in\n"
                               "5.000\t6.000\texhale\n6.000\t9.000\thold_out\n"
                               "9.000\t10.000\tinhale\n"
                               "10.000\t50.000\tignore\n")
        validate(parse_labels(text), s.duration)
        again = Session(audio_path=self.wav)           # inferred parts are re-derived, not edited
        self.assertEqual(len(again.segs), 3)           # no ignore among the editable segments
        self.assertEqual(len(again.holds), 2)
        self.assertEqual(len(again.outer), 2)
        self.assertEqual(again.notice, "")

    def test_the_users_own_ignores_survive_and_are_not_confused_with_the_automatic_ones(self):
        s = Session(audio_path=self.wav)
        s.set_labels([{"start": 4, "end": 5, "label": "inhale"},
                      {"start": 1, "end": 2, "label": "ignore"},        # mine, inside the head
                      {"start": 8, "end": 9, "label": "exhale"}])
        again = Session(audio_path=self.wav)
        self.assertEqual(tuples(again.segs), [(1.0, 2.0, "ignore"), (4.0, 5.0, "inhale"), (8.0, 9.0, "exhale")])
        self.assertEqual(len(again.outer), 2)

    def test_moving_the_first_phase_moves_the_ignored_head(self):
        s = Session(audio_path=self.wav)
        s.set_labels([{"start": 4, "end": 5, "label": "inhale"}])
        s.set_labels([{"start": 6, "end": 7, "label": "inhale"}])
        with open(os.path.join(self.tmp, "synthetic.labels.txt")) as f:
            self.assertEqual(f.read(), "0.000\t6.000\tignore\n6.000\t7.000\tinhale\n7.000\t50.000\tignore\n")

    def test_outer_ignores_sent_by_a_client_are_not_doubled(self):
        s = Session(audio_path=self.wav)
        s.set_labels([{"start": 0, "end": 4, "label": "ignore"}, {"start": 4, "end": 5, "label": "inhale"}])
        self.assertEqual(len(Session(audio_path=self.wav).segs), 1)
        with open(os.path.join(self.tmp, "synthetic.labels.txt")) as f:
            self.assertEqual(f.read().count("ignore"), 2)               # head + tail, once each

    def test_hold_min_is_remembered_and_changes_the_result(self):
        s = Session(audio_path=self.wav)
        self.assertEqual(s.hold_min, 0.3)                              # the default
        items = [{"start": 1, "end": 2, "label": "inhale"}, {"start": 3, "end": 4, "label": "exhale"}]
        self.assertEqual(s.set_labels(items, hold_min=0.5)["holds"][0]["label"], "hold_in")
        self.assertEqual(s.hold_min, 0.5)
        self.assertEqual(s.set_labels(items, hold_min=2.0)["holds"], [])
        with self.assertRaises(SessionError):
            s.set_labels(items, hold_min=0)
        with self.assertRaises(SessionError):
            s.preview_holds(items, hold_min="abc")

    def test_holds_sent_by_a_client_are_ignored(self):
        s = Session(audio_path=self.wav)
        s.set_labels([{"start": 1, "end": 2, "label": "inhale"},
                      {"start": 2, "end": 3, "label": "hold_out"},      # not trusted
                      {"start": 8, "end": 9, "label": "exhale"}])
        self.assertEqual([(h.start, h.end, h.label) for h in s.holds], [(2.0, 8.0, "hold_in")])

    def test_preview_saves_nothing(self):
        s = Session(audio_path=self.wav)
        path = os.path.join(self.tmp, "synthetic.labels.txt")
        with open(path) as f:
            before = f.read()
        out = s.preview_holds([{"start": 1, "end": 2, "label": "inhale"},
                               {"start": 6, "end": 7, "label": "exhale"}])
        self.assertEqual(out["holds"][0]["label"], "hold_in")
        self.assertEqual([(o["start"], o["end"]) for o in out["outer"]], [(0.0, 1.0), (7.0, 50.0)])
        with open(path) as f:
            self.assertEqual(f.read(), before)

    def test_add_and_delete_segments_by_resaving(self):
        s = Session(audio_path=self.wav)
        items = [dict(x.__dict__) for x in s.segs]
        n = len(items)
        items.append({"start": 0.5, "end": 1.0, "label": "ignore"})       # add
        s.set_labels(items)
        self.assertEqual(len(Session(audio_path=self.wav).segs), n + 1)
        s.set_labels(items[1:])                                            # delete one
        self.assertEqual(len(Session(audio_path=self.wav).segs), n)

    def test_bad_labels_are_rejected_with_reasons(self):
        s = Session(audio_path=self.wav)
        before = [dict(x.__dict__) for x in s.segs]
        with self.assertRaises(SessionError) as cm:
            s.set_labels([{"start": 1, "end": 3, "label": "inhale"}, {"start": 2, "end": 4, "label": "exhale"}])
        self.assertTrue(cm.exception.problems)
        with self.assertRaises(SessionError):
            s.set_labels([{"start": 1, "end": 2, "label": "sigh"}])
        with self.assertRaises(SessionError):
            s.set_labels([{"start": "x"}])
        self.assertEqual([x.__dict__ for x in s.segs], before)           # unchanged

    def test_peak_level_for_scaling_the_waveform(self):
        s = Session(audio_path=self.wav)
        peak = s.info()["peak"]
        self.assertGreater(peak, 0)
        self.assertLessEqual(peak, 1.0)
        self.assertLessEqual(peak, float(np.abs(s.audio).max()) + 1e-6)
        self.assertEqual(loud_peak(np.zeros(0, dtype=np.float32)), 0.0)
        quiet_with_click = np.full(100000, 0.01, dtype=np.float32)
        quiet_with_click[500] = 0.9                   # one click must not set the scale
        self.assertAlmostEqual(loud_peak(quiet_with_click), 0.01, places=4)

    def test_peaks_endpoint_data(self):
        s = Session(audio_path=self.wav)
        p = s.peaks(0, 50, 500)
        self.assertEqual(len(p["min"]), 500)
        self.assertGreater(max(p["max"]), 0)


class TestRealRecorderBookkeeping(unittest.TestCase):
    """The real Recorder's clock and live-window logic, fed blocks directly."""

    def make(self, blocks, block=100, sr=1000):
        rec = Recorder(sample_rate=sr, block=block)
        for i in range(blocks):
            rec._chunks.append(np.full(block, i + 1, dtype=np.float32))
            rec._frames += block
        rec._last_cb = time.monotonic()
        return rec

    def test_recent_returns_the_tail_and_where_it_ends(self):
        rec = self.make(10)                                   # 1.0 s of audio: blocks 1..10
        audio, end = rec.recent(0.25)
        self.assertEqual(len(audio), 250)
        self.assertEqual(end, 1.0)
        self.assertEqual(audio[-1], 10)
        self.assertEqual(audio[0], 8)                         # 50 samples of block 8, then 9, 10

    def test_recent_with_less_audio_than_asked_for(self):
        rec = self.make(2)
        audio, end = rec.recent(5.0)
        self.assertEqual((len(audio), end), (200, 0.2))
        audio, end = Recorder(sample_rate=1000).recent(5.0)
        self.assertEqual((len(audio), end), (0, 0.0))

    def test_key_times_follow_the_sample_count_not_the_wall_clock(self):
        rec = self.make(5)                                    # 0.5 s recorded
        t = rec.mark("inhale", True)
        self.assertGreaterEqual(t, 0.5)
        self.assertLessEqual(t, 0.5 + 0.1 + 1e-6)             # at most one block ahead
        time.sleep(0.25)
        self.assertLessEqual(rec.now(), 0.6 + 1e-6)           # capped, even when no block arrived
        self.assertEqual([(e.label, e.down) for e in rec.events()], [("inhale", True)])


class FakeRecorder:
    """Stands in for the microphone: same interface as labeling.recorder.Recorder.
    Key events are stamped 1.0 s, 1.5 s, 2.0 s ... in the order they are made."""
    def __init__(self, sample_rate=16000, device=None, block=512):
        self.sample_rate = sample_rate
        self.running = False
        self._events = []

    def start(self):
        self.running = True

    def mark(self, label, down):
        t = 1.0 + 0.5 * len(self._events)
        self._events.append(KeyEvent(t, label, down))
        return t

    def events(self):
        return list(self._events)

    def now(self):
        return 2.5

    def recent(self, seconds):
        n = int(min(seconds, 2.0) * self.sample_rate)
        return (0.5 * np.sin(np.arange(n) * 0.05)).astype(np.float32), 2.4

    def stop(self):
        self.running = False
        n = self.sample_rate * 4
        audio = (0.3 * np.sin(np.arange(n) * 0.05)).astype(np.float32)
        return audio, list(self._events)


class TestRecordingPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        real = session_mod.Recorder
        session_mod.Recorder = FakeRecorder
        self.addCleanup(setattr, session_mod, "Recorder", real)

    def test_record_marks_then_draft_labels_are_saved_and_loaded(self):
        s = Session(record_name="take1", recordings_dir=self.tmp)
        self.assertTrue(s.info()["can_record"])
        s.start_recording()
        s.mark("inhale", True)      # t=1.0
        s.mark("inhale", False)     # t=1.5
        s.mark("exhale", True)      # t=2.0
        s.mark("exhale", False)     # t=2.5
        s.stop_recording(lag_start=0.2, lag_end=0.2)
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "take1.wav")))
        self.assertAlmostEqual(s.duration, 4.0, places=2)
        self.assertEqual(tuples(s.segs), [(0.8, 1.3, "inhale"), (1.8, 2.3, "exhale")])
        # everything before the first and after the last phase is ignored automatically,
        # and the 0.5 s gap between the phases is a hold (default minimum 0.3 s)
        self.assertEqual(tuples(s.outer), [(0.0, 0.8, "ignore"), (2.3, 4.0, "ignore")])
        self.assertEqual(tuples(s.holds), [(1.3, 1.8, "hold_in")])
        self.assertEqual(s.notice, "")
        with open(os.path.join(self.tmp, "take1.labels.txt")) as f:
            text = f.read()
        validate(parse_labels(text), s.duration)
        self.assertEqual(text, "0.000\t0.800\tignore\n0.800\t1.300\tinhale\n1.300\t1.800\thold_in\n"
                               "1.800\t2.300\texhale\n2.300\t4.000\tignore\n")
        self.assertFalse(s.info()["can_record"])
        self.assertFalse(s.info()["recording"])

    def test_live_view_has_the_recent_waveform_clock_and_keys_held(self):
        s = Session(record_name="live", recordings_dir=self.tmp)
        with self.assertRaises(SessionError):
            s.live()                                   # not recording yet
        s.start_recording()
        s.mark("inhale", True)                         # FakeRecorder stamps this at t=1.0 and leaves it held
        live = s.live(seconds=5, bins=50)
        self.assertEqual(len(live["min"]), 50)
        self.assertEqual(len(live["max"]), 50)
        self.assertGreater(max(live["max"]), 0.4)
        self.assertEqual(live["t"], 2.5)
        self.assertAlmostEqual(live["end"], 2.4)
        self.assertAlmostEqual(live["start"], 0.4)     # 2 s of audio ending at 2.4 s
        # the held key shows up as an open segment running to the end of the audio, with no lag
        self.assertEqual([(m["start"], m["end"], m["label"]) for m in live["marks"]],
                         [(1.0, 2.4, "inhale")])
        s.mark("inhale", False)
        self.assertEqual(s.live()["marks"][0]["end"], 1.5)
        s.stop_recording()
        with self.assertRaises(SessionError):
            s.live()

    def test_lag_defaults_to_zero(self):
        self.assertEqual(session_mod.DEFAULT_LAG, 0.0)
        s = Session(record_name="nolag", recordings_dir=self.tmp)
        self.assertEqual(s.info()["default_lag"], 0.0)
        s.start_recording()
        for label, down_ in (("inhale", True), ("inhale", False)):
            s.mark(label, down_)                       # held 1.0 - 1.5
        s.stop_recording()                             # no lag given
        self.assertEqual(tuples(s.segs), [(1.0, 1.5, "inhale")])

    def test_holds_are_inferred_from_the_gaps_between_marked_phases(self):
        s = Session(record_name="take2", recordings_dir=self.tmp, hold_min=0.4)
        s.start_recording()
        for label, down_ in (("inhale", True), ("inhale", False), ("exhale", True), ("exhale", False)):
            s.mark(label, down_)                    # phases at 0.8-1.3 and 1.8-2.3
        s.stop_recording(lag_start=0.2, lag_end=0.2)
        self.assertEqual(tuples(s.segs), [(0.8, 1.3, "inhale"), (1.8, 2.3, "exhale")])
        self.assertEqual(tuples(s.holds), [(1.3, 1.8, "hold_in")])
        with open(os.path.join(self.tmp, "take2.labels.txt")) as f:
            text = f.read()
        self.assertIn("1.300\t1.800\thold_in", text)
        self.assertEqual(s.notice, "")

    def test_stop_uses_the_pages_hold_length(self):
        s = Session(record_name="take3", recordings_dir=self.tmp)           # default 0.3 s: a 0.5 s gap is a hold
        s.start_recording()
        for label, down_ in (("inhale", True), ("inhale", False), ("exhale", True), ("exhale", False)):
            s.mark(label, down_)
        s.stop_recording(0.2, 0.2, hold_min=2.0)                            # the page asks for 2 s instead
        self.assertEqual(s.holds, [])
        self.assertEqual(s.hold_min, 2.0)

    def test_only_inhale_and_exhale_can_be_marked(self):
        s = Session(record_name="take4", recordings_dir=self.tmp)
        s.start_recording()
        for label in ("ignore", "hold_in", "x"):
            with self.assertRaises(SessionError):
                s.mark(label, True)
        s.mark("inhale", True)                       # still works
        s.mark(None, False)                          # release-all is fine

    def test_refuses_to_overwrite_an_existing_recording(self):
        open(os.path.join(self.tmp, "take1.wav"), "wb").close()
        s = Session(record_name="take1", recordings_dir=self.tmp)
        with self.assertRaises(SessionError) as cm:
            s.start_recording()
        self.assertEqual(cm.exception.status, 409)

    def test_marking_without_recording_is_an_error(self):
        s = Session(record_name="take1", recordings_dir=self.tmp)
        with self.assertRaises(SessionError):
            s.mark("inhale", True)
        with self.assertRaises(SessionError):
            s.stop_recording()

    def test_edit_mode_cannot_record(self):
        with self.assertRaises(SessionError):
            Session().start_recording()


class TestHttpApi(SessionCase):
    def setUp(self):
        super().setUp()
        self.session = Session(audio_path=self.wav)
        self.server = make_server(self.session, port=0)
        self.port = self.server.server_address[1]
        t = threading.Thread(target=self.server.serve_forever, daemon=True)
        t.start()
        self.addCleanup(t.join, 5)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def call(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.headers.get("Content-Type"), r.read()
        except urllib.error.HTTPError as e:
            try:
                return e.code, e.headers.get("Content-Type"), e.read()
            finally:
                e.close()

    def test_page_and_static_files(self):
        status, ctype, body = self.call("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"canvas", body)
        self.assertEqual(self.call("/static/editor.js")[0], 200)
        self.assertEqual(self.call("/static/../server.py")[0], 404)      # no path traversal
        self.assertEqual(self.call("/nope")[0], 404)

    def test_info_labels_audio_peaks(self):
        info = json.loads(self.call("/api/info")[2])
        self.assertEqual(info["mode"], "edit")
        self.assertAlmostEqual(info["duration"], 50.0, places=2)
        labels = json.loads(self.call("/api/labels")[2])
        self.assertEqual(len(labels["segments"]), len(self.session.segs))
        status, ctype, body = self.call("/api/audio")
        self.assertEqual((status, ctype, body[:4]), (200, "audio/wav", b"RIFF"))
        peaks = json.loads(self.call("/api/peaks?start=0&end=10&bins=100")[2])
        self.assertEqual(len(peaks["min"]), 100)

    def test_save_ok_and_validation_error(self):
        status, _, _ = self.call("/api/labels", {"segments": [{"start": 1, "end": 2, "label": "inhale"}]})
        self.assertEqual(status, 200)
        status, _, body = self.call("/api/labels", {"segments": [
            {"start": 1, "end": 3, "label": "inhale"}, {"start": 2, "end": 4, "label": "exhale"}]})
        self.assertEqual(status, 400)
        self.assertTrue(json.loads(body)["problems"])
        again = Session(audio_path=self.wav)
        self.assertEqual(tuples(again.segs), [(1.0, 2.0, "inhale")])      # the bad save changed nothing

    def test_holds_endpoints(self):
        segs = [{"start": 1, "end": 2, "label": "inhale"}, {"start": 6, "end": 7, "label": "exhale"}]
        status, _, body = self.call("/api/holds", {"segments": segs, "hold_min": 1.5})
        self.assertEqual(status, 200)
        self.assertEqual([(h["start"], h["end"], h["label"]) for h in json.loads(body)["holds"]],
                         [(2.0, 6.0, "hold_in")])
        self.assertEqual(json.loads(self.call("/api/holds", {"segments": segs, "hold_min": 5})[2])["holds"], [])
        self.assertEqual(self.call("/api/holds", {"segments": segs, "hold_min": 0})[0], 400)
        status, _, body = self.call("/api/labels", {"segments": segs, "hold_min": 1.5})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["holds"][0]["label"], "hold_in")
        self.assertEqual([(o["start"], o["end"]) for o in json.loads(body)["outer"]],
                         [(0.0, 1.0), (7.0, 50.0)])
        preview = json.loads(self.call("/api/holds", {"segments": segs})[2])      # default minimum
        self.assertEqual(len(preview["holds"]), 1)
        self.assertEqual(len(preview["outer"]), 2)
        labels = json.loads(self.call("/api/labels")[2])
        self.assertEqual(len(labels["segments"]), 2)
        self.assertEqual(len(labels["holds"]), 1)
        self.assertEqual(len(labels["outer"]), 2)
        self.assertEqual(labels["notice"], "")
        self.assertEqual(json.loads(self.call("/api/info")[2])["hold_min"], 1.5)

    def test_live_endpoint_needs_a_recording(self):
        status, _, body = self.call("/api/record/live?seconds=5&bins=100")
        self.assertEqual(status, 409)
        self.assertIn("not recording", json.loads(body)["error"])

    def test_record_endpoints_without_record_mode(self):
        self.assertEqual(self.call("/api/record/start", {})[0], 400)
        self.assertEqual(self.call("/api/record/mark", {"label": "inhale", "down": True})[0], 409)


if __name__ == "__main__":
    unittest.main()
