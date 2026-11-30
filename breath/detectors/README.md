# Writing a breath detector

A detector listens to audio, one small chunk at a time, and reports what it
believes the breathing is doing. The rest of the system (scoring, the
terminal output, the browser pages) works with any detector that follows the
contract below. Background and the reasoning behind it are in
[../DESIGN_SPEC.md](../DESIGN_SPEC.md); this page is the practical how-to.

Reference implementations:

| File | Size | Use it for |
|---|---|---|
| [example_threshold.py](example_threshold.py) | about 60 lines | Start here. Shows the whole shape. Only finds exhales |
| [energy.py](energy.py) | about 400 lines | The full detector: inhale/exhale labelling, holds, corrections |
| [band.py](band.py) | about 400 lines | A low-latency detector that names phases from the spectrum and uses every assertion kind (`start`, `end`, `hold`, `resume`, `flip`); see [../BAND_DETECTOR_DESIGN.md](../BAND_DETECTOR_DESIGN.md) |

## Quick start

1. Copy `example_threshold.py` to `detectors/my_detector.py` and rename the
   classes.
2. Put your parameters in the params dataclass.
3. Fill in `process()`.
4. Register it in [__init__.py](__init__.py):
   ```python
   def _mine(overrides):
       from detectors.my_detector import MyDetector, MyParams
       return MyDetector(_apply(MyParams(), overrides))

   DETECTORS = {..., "mine": _mine}
   ```
5. Check it (from the repo root, with the project's Python):
   ```
   python -m unittest discover -s breath/tests -v
   ```
   The contract tests run on every registered detector automatically.
6. Score it (from `breath/`):
   ```
   python evaluation/evaluate.py --audio rec.m4a --labels rec.labels.txt --detector energy --detector mine
   ```

## The contract

A detector is a class with:

| Member | Meaning |
|---|---|
| `name` | Short identifier, e.g. `"mine"` |
| `sample_rate` | Audio rate it expects. Currently always 16000 |
| `chunk_size` | Samples per `process()` call. Replay and live both use 256 (about 16 ms) |
| `p` | Optional. A dataclass of tunable parameters; makes `--param key=value` work |
| `process(chunk, now)` | `chunk` is `chunk_size` mono float32 samples. `now` is the audio time in seconds at the **end** of the chunk. Returns a list of outputs (may be empty) |
| `command(cmd, now)` | Handles `"inhale"` (the user's sync key) or `"flip"`. Returns a list like `process`. Return `[]` if you don't support commands |
| `describe()` | Optional. Returns a list of strings for `breath.py`'s startup banner |
| `display` | Optional. A `(level, speech, label)` tuple, updated on every `process()` call, that drives the live console meter. No `display`, no meter |
| `meter_scale` | Optional. The level that fills the meter bar (default 0.005) |
| `prior` | Optional. Define `self.prior = None` to accept a label prior. Unless run with `--no-pacer-prior`, `breath.py` sets it to a function `prior(t) -> "inhale" \| "exhale" \| None`: the label the pacer expects at signal time `t` (None when the pacer is off). How much weight to give it is up to the detector; `band` uses it in place of alternation's expected label at each onset. Detectors without the attribute ignore the pacer |

Rules:

* **Causal.** Output at time T may depend only on audio up to T. Replay feeds
  chunks one at a time, and a test checks this by cutting the recording
  short.
* **Audio clock only.** Never read the wall clock (`time.time()`); use `now`.
  This is what makes replay identical to live.
* **Deterministic.** Same audio in, same outputs out. Seed any randomness.
* You may buffer audio internally. Chunk boundaries are not events.

## What you output

`process()` returns a list of these (from [../core/model.py](../core/model.py)):

| Type | Needed for scoring? | Purpose |
|---|---|---|
| `Assertion` | **Yes, this is all scoring uses** | A statement about the breathing state |
| `Frame` | Not for scoring, but **required** | About 20 Hz numbers that drive the browser pages and the evaluation plots |
| `PhaseHint` | No | Rare bookkeeping, see `energy.py`. Ignore at first |

### Assertions

```python
Assertion(emitted_at=now, frm=when_it_started, state=INHALE, kind="start")
```

* **`state`** is one of `inhale`, `exhale`, `hold_in`, `hold_out`, `none`.
  `none` means no breath sound: silence, a short pause, or "I don't know".
* **`emitted_at`** is when you are saying it (the `now` you were given).
* **`frm`** is the moment you believe the state *began*. It may be earlier
  than `emitted_at` (see below), never later.
* **`to`** is usually left out (`None`), meaning "from `frm` onward, until I
  say otherwise". Give it only to relabel a bounded stretch, for example
  retracting a false detection: `Assertion(now, frm=a, to=b, state=NONE, ...)`.
* A new assertion **overwrites** earlier ones over the time it covers.
* Assert only when your belief *changes*, not every chunk.

A typical breath:

```
sound starts   -> Assertion(emitted_at=now, frm=now - delay, state=INHALE,  kind="start")
sound ends     -> Assertion(emitted_at=now, frm=now - delay, state=NONE,    kind="end")
silence lasts  -> Assertion(emitted_at=now, frm=when_silence_began, state=HOLD_IN, kind="hold")
```

### Two timelines: why `frm` and `emitted_at` are separate

Scoring reads your assertions two ways:

* **Strict realtime:** the label for moment *t* is what you had asserted
  *by time t*. Saying "inhale" 0.3 s after it started means 0.3 s of wrong
  answers. So is recognising a hold late.
* **Corrected:** your final belief about each moment, after all your
  assertions have been applied. Here a backdated `frm` counts as correct.

So backdating costs nothing in the corrected score, and it is how you get
credit for knowing "it actually started 0.15 s ago". Backdate only by what
you can justify, such as a confirmation wait you know about. The corrected
score cannot tell a good estimate from a lucky one, but the strict timeline
and the latency table always show the true delay. Holds are the clearest
case: a hold is only recognisable after some silence, so `frm` is the start
of the silence and `emitted_at` is later.

### The `kind` field

`kind` only matters if the detector should also drive `breath.py`'s event
output (JSON lines, CSV, browser pages). Scoring ignores it. Use:

| `kind` | Use when | Event produced |
|---|---|---|
| `start` | a new inhale/exhale phase began | `inhale` / `exhale` (and `hold_*_end` if a hold was in progress) |
| `end` | breath sound ended (state `none`) | `inhale_end` / `exhale_end` with the phase's duration and peak |
| `hold` | silence turned into a hold | `hold_in` / `hold_out` |
| `resume` | the same phase's sound resumed after a brief gap | none (a later `end` re-sends the phase's stats) |
| `flip` | you corrected the label of the current phase | start event again, with `corrected` |
| `revise` | extra relabelling that accompanies a flip | none |

If you only care about scoring, use `start` and `end` and move on.

Every event is about one segment (a phase or a hold), so an event never
carries another segment's numbers. To report what a phase measured, put it on
the `end` assertion that closes it: `segment={"peak": loudest_level}`. This is
optional; if you leave it out, the peak is the largest frame `amplitude` seen
in the phase. You never supply the duration: the event's `duration_s` is always
`end.frm - start.frm`, from your own timestamps, so it can't disagree with the
timeline that is scored (a `duration_s` in `segment` is ignored). A phase that flows straight into the next one
should still get an `end` assertion (state `none`, `frm` = the moment of the
change) just before the next `start`. If you forget, the shared layer closes
the phase for you. See [../EVENT_CHANGES.md](../EVENT_CHANGES.md).

### Frames

**Required.** Every detector emits a frame about 20 times per second (at least
5 per second of audio; the contract tests check this). Frames are not scored.
They drive the live level stream (the mandala's motion and glow, the breath
curve) and the envelope row of the evaluation plots. How you build the
envelope is up to you, and each detector can do it differently.

```python
Frame(t=now, level=0..~1, amplitude=envelope_value, active=is_breath_sound_present,
      speech=False, on_thr=None, off_thr=None)
```

| Field | Required | Meaning |
|---|---|---|
| `t` | yes | Audio time of the sample in seconds (use `now`). Must not go backwards |
| `amplitude` | yes | The signal your detector bases its decisions on, in your own units (a finite number, 0 or more). It is what the plots draw, and the loudest value seen while `active` becomes the phase's peak on events if you don't report one |
| `level` | yes | **Normalised** activity for pacing and visuals: 0 = silence, about 1 = a typical peak for the current phase (it may go above 1). `mandala.html` sets its speed and glow from this, so don't put raw loudness here; the energy detector scales each phase to its own typical peak |
| `active` | yes | `True` while breath sound is present right now |
| `speech` | no | `True` while a speech gate is suppressing detection (default `False`) |
| `on_thr`, `off_thr` | no | Your detection thresholds in `amplitude` units, drawn on the plots if given |

There is no separate "raw" loudness field; `amplitude` is it.

## Parameters

Put every tunable number in a dataclass and keep it as `self.p`. Then
`--param name=value` works in `replay.py` and `evaluate.py`, each variant is
labelled by its overrides in the comparison table, and the values are saved
in the run log. Threshold sweeps become one command per value.

## Checking your detector

* `python -m unittest discover -s breath/tests -v` runs the contract tests on
  every registered detector. They check: required attributes, well-formed
  outputs (valid states, `frm` not after `emitted_at`, emission times not
  going backwards), frames (rate, fields, valid numbers), causality, determinism, and that `command()` returns a
  list.
* `python breath/evaluation/replay.py --audio rec.wav --detector mine` saves a
  run log you can inspect (one JSON object per line).
* `python breath/evaluation/evaluate.py ...` replays and scores in one step.

## Known limitations

* **Live and offline use.** `breath.py --detector mine` (with optional
  `--param key=value`) runs any registered detector on the microphone or on
  a file. Events and the CSV work for any detector. If you don't supply
  `segment` stats on your `end` assertions, event durations and amplitudes are
  worked out from your assertion times and your frames' `amplitude`. The browser
  pages need your frames for the level stream.
* **Not covered by tests:** live microphone mode (keyboard, WebSocket,
  console meter) can only be checked by running it.
* **Labelling.** The energy detector names phases with a separate labeller
  class (alternation plus learned correction). A new detector decides its own
  labelling; there is no shared labeller interface to implement yet.
* **Chunk size and sample rate** are fixed at 256 and 16 kHz for now.
