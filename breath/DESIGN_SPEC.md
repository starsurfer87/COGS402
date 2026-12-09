# Breath detection refactor: design spec (step 1, draft for approval)

Goal: make it easy to substitute breath detection techniques and compare
them on annotated recordings, replayed as if they were live audio. Only the
accuracy of the `inhale`, `exhale`, `hold_in` and `hold_out` labels is
assessed. Everything needed lives inside `breath/`.

Nothing in this document is implemented yet.

---

## 1. Vocabulary

**States** (the only labels a detector can assert):

| State | Meaning |
|---|---|
| `inhale` | Audible/detected inhale in progress |
| `exhale` | Audible/detected exhale in progress |
| `hold_in` | Breath held with lungs full (recognised after a silence) |
| `hold_out` | Breath held with lungs empty |
| `none` | Anything else: silence/pause shorter than a hold, speech, "not sure yet", start of recording |

**Clocks.** All times are seconds on the *audio clock*: 0.0 is the first
sample of the recording, and time advances only as audio arrives. Detectors
never read the wall clock. Live mode adds the wall-clock start time only when
writing legacy event timestamps (see section 5).

- *signal time* (`from`, `to`): when something happened in the audio.
- *stream time* (`emitted_at`): how much audio the detector had received when
  it said so. Always `emitted_at >= from`.

---

## 2. Detector output

A detector is fed audio in chunks and returns **outputs**. Two kinds:

### 2.1 Assertion (scored)

```json
{"type": "assert", "emitted_at": 12.40, "from": 10.00, "to": null,
 "state": "hold_in", "kind": "hold", "corrected": null, "segment": null}
```

- Means: "for signal times in `[from, to)` the state is `state`." `to: null`
  means "from `from` onward, until a later assertion overwrites it".
- Later assertions overwrite earlier ones where they overlap.
- `from <= emitted_at`. Assertions are applied in order of `emitted_at`, ties
  in emission order.
- `kind`: which legacy event, if any, the assertion corresponds to. Scoring
  ignores it. One of `start` (new phase: inhale/exhale event), `resume` (same
  phase's sound resumed: no event), `end` (sound ended, state `none`: no
  event), `hold` (hold_in/hold_out event), `flip` (label correction: event
  with `corrected`), `revise` (extra relabelling that belongs to a flip: no
  event). A flip of a phase whose sound has ended is two assertions, one
  `revise` for the sound and one `flip` for the hold, so that each interval
  gets its own label.
- `corrected` (optional): `"auto"`, `"manual"` or `"sync"` when this
  assertion relabels something already announced (a flip). Absent for a new
  phase or hold. Used only for the legacy `corrected` field.
- `segment` (optional, only on `kind: "end"`): `{"peak": y}`, the detector's
  own measurement of the segment this assertion **ends** (its loudest level).
  If omitted, the shared layer takes the peak from the frame stream. The
  duration is never supplied by the detector: the shared layer always computes
  it as `end.frm - start.frm`, so the event's `duration_s` always agrees with
  the timeline that is scored. A `duration_s` key in `segment` is ignored.
  A phase that flows straight into the next one (no silence) still gets an
  `end` assertion, immediately before the next `start`; the later assertion
  overwrites it on the timeline.

A detector emits an assertion only when its belief changes, not every chunk.

### 2.1b Phase hint (bookkeeping, never scored)

```json
{"type": "phase", "emitted_at": 4.21, "phase": "exhale"}
```

The energy detector can change which phase it considers itself in without
any state change. A SPACE press while silent pre-sets the phase to `exhale`
so the next sound alternates to `inhale`. The hint tells the derive layer
(which uses the phase for `cycle_end` and for the `phase` field of level
messages) without putting a false state on the timeline.

### 2.2 Frame (diagnostic, never scored)

```json
{"type": "frame", "t": 12.45, "level": 0.82, "amplitude": 0.0031,
 "active": true, "speech": false, "on_thr": 0.0009, "off_thr": 0.00058}
```

About 20 Hz. Every detector must emit frames (a contract test checks it).
`t`, `amplitude`, `level` and `active` are required; `speech`, `on_thr` and
`off_thr` are optional. `amplitude` is the signal the detector bases its
decisions on, in its own units, so each detector can build its envelope its own
way. `level` is that activity normalised to 0 = silence, about 1 = a typical
peak for the current phase. They feed the browser pages and the evaluation
plots. There is no separate "raw" field. `phase` and `held` in the level
message are derived from the assertions, not supplied here.

---

## 3. The two timelines

Let `Belief_T(tau)` be the state at signal time `tau`, built by applying all
assertions with `emitted_at <= T` in order.

- **Strict realtime timeline:** `Strict(t) = Belief_t(t)`. The state the
  detector was reporting at the moment `t`. A late recognition shows up as
  `none` (or the wrong label) until the assertion arrives. Retroactive
  assertions change only the strict labels from their `emitted_at` onward.
- **Corrected timeline:** `Corrected(tau) = Belief_infinity(tau)`. The
  detector's final belief about each moment, after all revisions.

Both are sampled on the same fixed grid (10 ms) for scoring. Before the first
assertion the state is `none`.

Example (energy detector, a hold):

| Stream time | Assertion | Strict | Corrected |
|---|---|---|---|
| 10.15 | `inhale`, from 10.00 | inhale from 10.15 | inhale from 10.00 |
| 12.50 | `none`, from 12.25 (sound ended, confirmed 0.25 s later) | none from 12.50 | none from 12.25 |
| 14.00 | `hold_in`, from 12.25 | hold_in from 14.00 | hold_in from 12.25 |

The hold shows 1.75 s late in the strict timeline, and with no delay in the
corrected one. That is why hold latency is also reported separately (section 7).

---

## 4. Components

Data flows through the system like this:

```
audio source  -->  detector  -->  derive  -->  sinks
(mic or file)      (swappable)    (shared)     (stdout, CSV, WebSocket, OSC, console meter)
                       |
                       +--> assertion log  -->  scoring (evaluation only)
```

| Component | Job | Swappable? |
|---|---|---|
| Audio source | Delivers 256-sample chunks of audio from the microphone or a recording (`sources.py`; sinks are in `sinks.py`; there is deliberately no `io/` package, since it would shadow Python's built-in `io` module) | Shared |
| Detector | Takes audio chunks, returns assertions and frames | Yes. This is the part you compare |
| Labeller | Decides whether a detected phase is an inhale or an exhale. It is a helper *inside* a detector, used by the energy detector. Other detectors may do their own labelling | Yes, per detector |
| Derive | Turns assertions and frames into the current events, level messages, BPM and `cycle_end` | Shared |
| Sinks | Write or send the derived output | Shared |

### 4.1 Detector interface

Every detector provides:

- **`name`**: a short identifier, for example `energy` or `doheny`.
- **`process(chunk, stream_time)`**: receives one chunk of audio (256 samples
  at 16 kHz) and the audio time at the end of the chunk. Returns a list of
  assertions and frames, which may be empty.
- **`command(cmd, stream_time)`** (optional): receives a user command,
  `inhale` (sync) or `flip`. Returns a list like `process`. A detector that
  doesn't support commands ignores them.
- Optional members used only by `breath.py`'s live display: `describe()`
  (startup banner lines), `display` and `meter_scale` (console meter). The
  full contract and a template are in `detectors/README.md`.

Rules:
- Detectors may buffer audio internally (the Doheny detector does).
- A detector must be causal: its output at time T may depend only on audio up to T.
- Any chunk size works. Live mode and the replay harness both use 256 samples
  (about 16 ms).

### 4.2 Labeller interface (inside the energy detector)

The energy detector finds *when* breath sound starts and stops. The labeller
decides *which* phase each sound is. The detector calls the labeller as an
ordinary method call, in the same chunk and at the same points as today's
inline code, so it adds no buffering or latency.

The labeller provides:

- **`label_for_new_phase(previous_label)`**: returns the label for a phase
  that just started. The default is to alternate inhale and exhale.
- **`phase_finished(info)`**: receives `{id, label, peak, centroid}` for a
  completed phase. It may ask for a flip.
- **`command(cmd, detector_view)`**: handles `inhale` (sync) and `flip`. It may
  ask for a flip or set which label the next phase gets.

When the labeller asks for a flip, the detector applies it right away by
re-asserting the current phase with the corrected label and a `corrected`
field.

Exact signatures are fixed when the code is extracted. They must also fit the
Doheny flow (section 4.3), which has no labeller at first.

### 4.3 Doheny detector mapped onto assertions (on paper)

| Doheny event | Assertion |
|---|---|
| `start` (provisional exhale, signal start in the past) | `exhale`, `from = ex.start`, `emitted_at = now`, `to = null` |
| `end` | `none`, `from = ex.end`, `to = null` |
| `resume` (merged with previous) | `exhale`, `from = ex.start`, `to = null` (overwrites the gap) |
| `retract` | `none`, `from = ex.start`, `to = ex.end` |
| `confirm` | no assertion (nothing changes) |

Your inhale and hold additions would emit `inhale`, `hold_in`, `hold_out`
assertions in the same way. Each detector decides its own labelling.

---

## 5. Shared derive layer (events and level messages)

Builds everything the rest of the system consumes from the assertion and frame
streams, for every detector. Field-by-field description of the events and how
to migrate a consumer: [EVENT_CHANGES.md](EVENT_CHANGES.md).

**Principle: every field on an event describes the segment (phase or hold) the
event is about.**

- **Event timestamp** = `emitted_at` (plus wall-clock start in live mode).
- Each phase and each hold is a segment with an `id` (its start event, `_end`
  event and corrections share it).
- `inhale` / `exhale` (`kind: start`): a phase began. No `duration_s` /
  `amplitude`. If a hold was in progress, `hold_*_end` is sent first.
- `inhale_end` / `exhale_end` (`kind: end`, or implied by the next `start`):
  the phase's `duration_s` (always `end.frm - start.frm`) and peak
  `amplitude`, from the assertion's `segment` if given, else from the frame
  stream. A
  second `end` for the same segment (after a `resume`) re-sends it.
- `hold_in` / `hold_out` (`kind: hold`): a hold began. `hold_*_end` follows
  when the next phase starts: its `duration_s`, no `amplitude`.
- `flip` / `revise`: a label correction re-sends the segment's start event
  with the same `id` and `corrected`; `revise` relabels without an event.
- `cycle_end`: just before an `inhale` that follows an `exhale` (a hold between
  them does not matter): `duration_s` = time since the cycle's first `inhale`,
  `amplitude` = loudest phase peak in the cycle, `id` of that first inhale. A
  cycle starts at the first inhale after an exhale; an inhale that follows an
  inhale (with or without a hold) continues the cycle, so patterns with two
  inhales per cycle give one `cycle_end`.
- `bpm_rolling`: cycles per minute, from the start times of the last 10 cycles.
  Session-wide, on every event. Equal to the old inhale-based value whenever
  inhales and exhales alternate and no label is corrected. Cycles are worked
  out from a record of recent phases, so a label correction fixes the BPM and
  every later `cycle_end`; a `cycle_end` already sent is not retracted.
- Level message: frame fields plus derived `phase` (last inhale/exhale state)
  and `held` (current state is a hold). Sent only to subscribed clients.
- CSV columns: `timestamp, event, duration_s, amplitude, bpm_rolling, id,
  corrected` (the last two are new). OSC sends the old five arguments plus `id`
  (`corrected` is not sent), with 0.0
  where a field does not apply.

---

## 6. Ground truth annotations

- **Format:** a plain text file with one segment per line, tab-separated:
  `start<TAB>end<TAB>label` (times in seconds from the start of the audio).
  Lines beginning with `\` are ignored. The annotation tool is not specified:
  Audacity's label track export already produces this format, and a custom
  tool only needs to write the same three columns.
- **File:** `<recording>.labels.txt`, next to the audio in `breath/data/recordings/`.
- **Labels:** `inhale`, `exhale`, `hold_in`, `hold_out`. Time not covered is
  `none`. An extra `ignore` label marks regions excluded from scoring
  (speech, noise, unclear breathing).
- **Validator:** rejects unknown labels, overlaps, negative or reversed
  times, and labels beyond the audio length.
- **Hold start:** the moment the preceding sound stops. A causal detector
  cannot know it is a hold until silence has lasted a while, so some delay is
  unavoidable.
- **Annotation guideline for holds:** to be decided (section 9).

---

## 7. Scoring

Run on saved assertion logs, not live detectors. By default the start of the
recording is excluded for the detector's warm-up time (`startup_mute_s` for
`energy`, otherwise a `warmup_s` parameter, 0 if there is none). An
`--exclude-start SECONDS` option sets one value for every detector instead.
The value used is printed in every report.

Scored for each label separately (`inhale`, `exhale`, `hold_in`, `hold_out`),
then combined, on both the strict and corrected timelines. Regions inside
`ignore` or the excluded start are dropped from all counts.

### 7.1 Frame level (10 ms grid)

- 5x5 confusion matrix (including `none`).
- Per label: true positives, false positives and false negatives, then
  precision, recall, F1 and IoU = TP / (TP + FP + FN).
- Combined:
  - **Macro** = unweighted mean of the four per-label scores.
  - **Micro** = scores from counts pooled across the four labels (`none`
    excluded).
- A label absent from both truth and prediction is undefined and left out of
  the macro mean, with a note in the report.
- **Merged views** to separate finding a breath from naming it: `breath`
  (inhale or exhale) and `hold` (either hold), scored the same way.

### 7.2 Segment level

- A segment is a maximal run of one state. Predicted and true segments of the
  same label are matched one-to-one by IoU >= 0.5 (greedy, highest IoU first).
- Per label: precision, recall, F1 over matched / unmatched segments, with the
  same macro and micro combinations.
- For matched segments: signed onset error and offset error (predicted minus
  true), as median and spread.

### 7.3 Latency (strict timeline)

- For each true segment: time from its start to the first strict frame inside
  it that carries the correct label. Reported per label as median, spread,
  and the number of segments never detected.
- For holds this is the hold recognition delay: a slower hold detector is
  penalised here and in the strict frame-level scores. Corrected-timeline
  scores do not penalise it.
- False holds: predicted hold segments with no overlapping true segment of
  the same hold label.
- Counts are always shown next to the scores, since recordings are few.

---

## 8. Replay harness and causality

- Load audio with one shared `load_audio` (WAV via scipy; anything else
  including `.m4a` / `.mp4` via ffmpeg; mono mix). Resample once to 16 kHz.
- Feed 256-sample chunks to a freshly built detector, as fast as possible.
  Detectors use only the audio clock, so this matches realtime.
- Write one JSONL log per (recording, detector): a `meta` line (detector,
  parameters, audio, chunk size), then `assert` and `frame` lines, then an
  `end` line with the recording length.
- Causality test: truncate a recording at time T and check that the log up
  to T is unchanged.
- No user commands are sent during evaluation (fully automatic) unless a
  sync variant is chosen (section 9). `--cmd TIME:inhale|flip` can inject
  them for debugging.
- Implemented in `breath/evaluation/` (not `eval/`, to avoid the built-in
  name): `replay.py` (run a detector, write the log), `score.py` (metrics and
  report), `evaluate.py` (replay + score in one command), plus
  `timeline.py` and `runlog.py`. The label-file loader and validator,
  `breath/annotations.py`, sits at the top level next to `sources.py` because
  the labeling tool shares it. Run logs go to
  `breath/data/logs/` (git-ignored). Any detector parameter can be overridden
  with `--param key=value`, which makes threshold sweeps easy; each variant
  is labelled by its overrides in the comparison table.
- Scores are per recording. Counts (TP/FP/FN) are stored, so pooling several
  recordings later means summing counts, not averaging scores.

---

## 9. Decisions still needed (before or during the refactor)

1. **Backdated starts. DECIDED.** The energy detector confirms an onset
   150 ms after it begins and today stamps events with the confirmation time.
   It will assert `from = confirmation time - ONSET_CONFIRM_MS` and
   `emitted_at = confirmation time`. Legacy events still use `emitted_at`, so
   they do not change. The aim is that the corrected timeline reflects how
   well the detector locates the onset. The envelope's own lag (200 ms RMS
   window, 500 ms Hann smoothing) is not corrected for yet, so the onset-error
   metric will show the remainder. Estimating that lag, as the Doheny detector
   does with its `delay_s`, is a possible later improvement.
2. **Hold guideline. PROVISIONAL.** The labeling tool infers holds: a silence
   of at least 0.3 s between two breath phases, labelled `hold_in` after an
   inhale and `hold_out` after an exhale (not when it overlaps an `ignore`
   region). The length is adjustable in the tool. It also labels everything
   before the first and after the last marked inhale/exhale as `ignore`. See
   `labeling/DESIGN.md`. Whether 0.3 s is the right ground-truth definition is
   still open; note the energy detector only recognises holds after 1.5 s of
   silence, so short holds will count as missed holds for it.
3. **Annotation tool. DECIDED.** A custom browser-based tool with
   hold-to-mark key capture during recording and a visual editor for the
   boundaries; see `labeling/DESIGN.md`. Audacity files still work, since only
   the file format above matters.
   **Inaudible inhales. Still open.** How will they be annotated: skipped, marked
   `ignore`, or annotated from video or a note?
4. **Sync during evaluation.** Fully automatic only, or also a variant with a
   simulated SPACE at the first annotated inhale?

---

## 10. Deferred changes (after the refactor is verified against the golden files)

The refactor deliberately keeps today's output semantics so its result can be
diffed directly against the saved golden files. These are known improvements
to make afterwards, as a separate step with its own verification:

1. **Same-segment fields.** DONE in two steps. Events are now about one
   segment: start events carry no stats, and `inhale_end` / `exhale_end` /
   `hold_*_end` / `cycle_end` carry that segment's own `duration_s` and
   `amplitude`; see section 5 and EVENT_CHANGES.md.
   *Step 1* kept the detector's own duration measurement and was verified by
   rebuilding the old event format from the new events and comparing it with
   the pre-change output (identical on all three golden recordings).
   *Step 2* made phase durations run from the estimated onset (the
   backdated `from`) to the estimated end, as the assertion times say, instead
   of from the confirmed onset. The energy detector now supplies only `peak`
   in its `end` stats, and `derive.py` computes the duration. Verified
   against the step-1 output: the only differences were `duration_s` on phase
   `_end` events, each exactly +0.150 s (0 for a phase that began by
   dip-and-rebound). The step-1 equivalence test and its reference files were
   retired, since they stop matching by design; `tests/test_event_shapes.py`
   pins the duration definition.
2. **Offline timestamp convention.** `breath.py --wav` stamps each chunk with
   its *start* time (`i / sample_rate`), while live mode uses the *end* of the
   chunk, and the spec says end of chunk. The refactor keeps the offline
   convention so the golden files match. The evaluation harness will use the
   end-of-chunk convention (a 16 ms difference); unify later and re-record
   the golden files.
3. **Shared audio loader.** `sources.load_audio` already scales integer
   samples to +-1 *before* mixing stereo to mono. The old `--wav` code mixed
   first, so stereo integer files reached the detector unscaled. The golden
   files do not cover that case (all mono).
4. **Where filtering runs.** The bandpass now runs inside the detector on the
   main thread instead of in the audio callback. Numerically identical; the
   only difference is that audio dropped by the stall-skip logic no longer
   advances the filter state.
5. **Dip-path onsets.** A phase that starts by dip-and-rebound (continuous
   breath) asserts `from = emitted_at`, with no backdating, because the
   detector does not keep the time of the dip.
6. **Documentation.** DONE: README updated (stale gate value and stray text
   fixed, tuning constants now in `EnergyParams`, detectors, evaluation and
   tests documented) and updated for the same-segment events (item 1).
