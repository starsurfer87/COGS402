# Breath Labeling Tool - Design

Status: first version implemented. Related: DESIGN_SPEC.md sections 6-7
(label format and how evaluation uses it) and section 9 item 3.

Differences from the first sketch below: key-event conversion lives in
`marking.py` and the testable state in `session.py` (so `recorder.py` is just
the microphone), and the page talks to the server over plain HTTP rather than
a WebSocket (key events are stamped by the recorder on arrival, so the
transport adds only milliseconds). Default port is 8770.

## Context

The evaluation system (`breath/evaluation/`) scores detector output against
ground-truth labels in Audacity label-track format:
`start<TAB>end<TAB>label`, in seconds from audio sample 0. Labels are
`inhale`, `exhale`, `hold_in`, `hold_out` and `ignore`. They are saved as
`<recording>.labels.txt` next to the audio (`breath/data/recordings/`). Time
not covered by a label is `none`. The format, parser and validator live in
`breath/annotations.py` (`parse_labels`, `validate`, `LABELS`, `Segment`).

The goal is a tool to (1) record audio while marking phases with the keyboard,
and (2) edit the label boundaries visually.

## Approach

A browser UI served by a local Python server, in the new package
`breath/labeling/` (named to avoid shadowing the standard library, as the
spec does for `io/` and `eval/`). No new dependencies: stdlib `http.server`
plus the existing `websockets`, `sounddevice`, `numpy` and `scipy`.

### Components

- `labeling/server.py`: CLI (`argparse`, `main()`, run from `breath/`).
  `--audio FILE` edits an existing recording; `--record NAME` captures live.
  Serves the page, a decoded WAV, waveform peaks, and load/save endpoints.
- `labeling/recorder.py`: `sounddevice.InputStream` capture to
  `data/recordings/<name>.wav`. Key events are timestamped in Python against
  the stream's sample clock, not browser time, so labels share the audio
  clock.
- `labeling/labels_io.py`: thin wrapper over `annotations.py`. Writes the
  tab-separated file. Saving refuses or warns when `validate()` fails.
- `labeling/static/editor.html` (plus JS): canvas waveform with zoom and pan,
  coloured label regions, draggable handles, playback, undo/redo and
  validation warnings. Peaks are precomputed in Python.
- Audio is always loaded with `sources.load_audio` and served as a decoded
  WAV, so the editor's time base matches the evaluator's (t=0 is the first
  decoded sample; duration is `len/sr`).

Logic (parsing, lag application, segment merging, validation) stays in
Python so `unittest` covers it. The JS only renders and handles interaction.

### Live marking (hold-to-mark)

Hold one key while inhaling and another while exhaling, with further keys for
`hold_in` and `hold_out`. Key-down is the start and key-up is the end. A
configurable reaction-lag offset (default about 200 ms) is applied when the
recording finishes. The recorder handles window blur (open segments are
closed), key repeat and overlapping keys. The editor then opens with the
draft labels for fine-tuning.

### Editing segments

- Add: drag on an empty part of the waveform, or press a label key
  (1-5 = inhale, exhale, hold_in, hold_out, ignore) to add one at the
  selection. New segments are clamped so scored labels never overlap
  (`ignore` may overlap anything).
- Delete: select a segment and press `Delete` or `Backspace` (also a toolbar
  button).
- Modify: drag either edge, or drag the body to shift it. A label key on a
  selected segment relabels it. `S` splits at the cursor and `M` merges with
  a neighbour. Edges snap to adjacent segments, so a hold starts exactly where
  the preceding sound ends.
- All edits go through undo/redo.

## Browser downsides and mitigations

- Key and audio sync: keys are stamped on the Python audio clock; WebSocket
  latency (milliseconds) is negligible next to human reaction lag.
- Missed key-up on focus loss: handled with blur and visibility events.
- Keyboard ghosting: only one phase key is held at a time.
- Codec and clock differences in browser playback: avoided by serving our own
  decoded WAV and timing with `AudioContext`.
- Two languages, and the JS is not covered by `unittest`: keep the logic in
  Python (see above).
- Large files: compute peaks server-side at several resolutions.

## Future improvements (not in the first version)

- Pre-fill labels from an existing detector, to correct rather than label
  from scratch.
- Run `evaluate.py` after saving and show the report in the page.
- Spectrogram or energy lane under the waveform.

## Files

- New: `labeling/server.py`, `labeling/recorder.py`, `labeling/labels_io.py`,
  `labeling/static/editor.html`, `tests/test_labeling.py`.
- Reuse: `sources.py` (`load_audio`, `to_rate`), `annotations.py`,
  `breath.py` (sounddevice capture pattern).
- Update when built: `README.md`.

## Verification

- `python -m unittest discover -s breath/tests -v`, with new tests for
  key-event to segment conversion (lag, overlaps, blur), a write/parse
  round-trip, and `validate()` on the output.
- Load `tests/data/synthetic.wav` with `synthetic.labels.txt`, check the
  labels line up with the waveform, save, and diff against the original.
- Record a short clip with live marking, adjust it in the editor, then run
  `python evaluation/evaluate.py --audio ... --labels ...` to confirm the
  saved file is accepted.
