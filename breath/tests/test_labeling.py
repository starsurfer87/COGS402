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
import unittest
import urllib.error
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BREATH = os.path.dirname(HERE)
sys.path.insert(0, BREATH)

from annotations import AnnotationError, Segment, parse_labels, validate   # noqa: E402
from labeling import session as session_mod                                # noqa: E402
from labeling.holds import derive_holds, split_holds, with_holds           # noqa: E402
from labeling.labels_io import (format_labels, labels_path_for,            # noqa: E402
                                read_labels, save_labels)
from labeling.marking import KeyEvent, events_to_segments                  # noqa: E402
from labeling.server import make_server                                    # noqa: E402
from labeling.session import Session, SessionError, compute_peaks          # noqa: E402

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

    def test_notice_when_the_files_holds_differ_from_the_inferred_ones(self):
        # The hand-made file leaves a 2.6 s gap after an exhale (25.4-28.0) unlabelled.
        s = Session(audio_path=self.wav)
        self.assertIn((25.4, 28.0, "hold_out"), tuples(s.holds))
        self.assertIn("different", s.notice)
        # With a 3 s minimum only the file's own hold is inferred, so nothing differs.
        strict = Session(audio_path=self.wav, hold_min=3.0)
        self.assertEqual(tuples(strict.holds), [(18.4, 22.6, "hold_in")])
        self.assertEqual(strict.notice, "")

    def test_save_edits_and_reload(self):
        s = Session(audio_path=self.wav)
        holds = s.set_labels([{"start": 1, "end": 2, "label": "inhale"},
                              {"start": 2, "end": 3.5, "label": "exhale"}])
        self.assertEqual(holds, [])
        again = Session(audio_path=self.wav)
        self.assertEqual(tuples(again.segs), [(1.0, 2.0, "inhale"), (2.0, 3.5, "exhale")])
        self.assertEqual(again.notice, "")

    def test_saving_writes_the_inferred_holds_into_the_file(self):
        s = Session(audio_path=self.wav)
        holds = s.set_labels([{"start": 1, "end": 2, "label": "inhale"},
                              {"start": 5, "end": 6, "label": "exhale"},
                              {"start": 9, "end": 10, "label": "inhale"}])
        self.assertEqual([(h["start"], h["end"], h["label"]) for h in holds],
                         [(2.0, 5.0, "hold_in"), (6.0, 9.0, "hold_out")])
        with open(os.path.join(self.tmp, "synthetic.labels.txt")) as f:
            text = f.read()
        self.assertEqual(text, "1.000\t2.000\tinhale\n2.000\t5.000\thold_in\n"
                               "5.000\t6.000\texhale\n6.000\t9.000\thold_out\n"
                               "9.000\t10.000\tinhale\n")
        validate(parse_labels(text), s.duration)
        again = Session(audio_path=self.wav)                 # holds are re-derived, not edited
        self.assertEqual(len(again.segs), 3)
        self.assertEqual(len(again.holds), 2)
        self.assertEqual(again.notice, "")

    def test_hold_min_is_remembered_and_changes_the_result(self):
        s = Session(audio_path=self.wav)
        items = [{"start": 1, "end": 2, "label": "inhale"}, {"start": 3, "end": 4, "label": "exhale"}]
        self.assertEqual(s.set_labels(items, hold_min=0.5)[0]["label"], "hold_in")
        self.assertEqual(s.hold_min, 0.5)
        self.assertEqual(s.set_labels(items, hold_min=2.0), [])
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
        self.assertEqual(out[0]["label"], "hold_in")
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

    def test_peaks_endpoint_data(self):
        s = Session(audio_path=self.wav)
        p = s.peaks(0, 50, 500)
        self.assertEqual(len(p["min"]), 500)
        self.assertGreater(max(p["max"]), 0)


class FakeRecorder:
    """Stands in for the microphone: records one second of a tone."""
    def __init__(self, sample_rate=16000, device=None, block=512):
        self.sample_rate = sample_rate
        self.running = False
        self.events = []

    def start(self):
        self.running = True

    def mark(self, label, down):
        t = 1.0 + 0.5 * len(self.events)
        self.events.append(KeyEvent(t, label, down))
        return t

    def stop(self):
        self.running = False
        n = self.sample_rate * 4
        audio = (0.3 * np.sin(np.arange(n) * 0.05)).astype(np.float32)
        return audio, self.events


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
        with open(os.path.join(self.tmp, "take1.labels.txt")) as f:
            validate(parse_labels(f.read()), s.duration)
        self.assertFalse(s.info()["can_record"])
        self.assertFalse(s.info()["recording"])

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
        s = Session(record_name="take3", recordings_dir=self.tmp)           # default 1.5 s
        s.start_recording()
        for label, down_ in (("inhale", True), ("inhale", False), ("exhale", True), ("exhale", False)):
            s.mark(label, down_)
        s.stop_recording(0.2, 0.2, hold_min=0.4)
        self.assertEqual(len(s.holds), 1)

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
        labels = json.loads(self.call("/api/labels")[2])
        self.assertEqual(len(labels["segments"]), 2)
        self.assertEqual(len(labels["holds"]), 1)
        self.assertEqual(labels["notice"], "")
        self.assertEqual(json.loads(self.call("/api/info")[2])["hold_min"], 1.5)

    def test_record_endpoints_without_record_mode(self):
        self.assertEqual(self.call("/api/record/start", {})[0], 400)
        self.assertEqual(self.call("/api/record/mark", {"label": "inhale", "down": True})[0], 409)


if __name__ == "__main__":
    unittest.main()
