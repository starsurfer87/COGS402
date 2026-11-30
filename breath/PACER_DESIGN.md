# Breath Pacer: Design

A pacer is a guide rhythm (for example 5 s in, 5 s out, 2 s hold) that the
person breathes along with. `breath.py` uses it in three ways:

1. **Broadcast:** pacer steps go out over WebSocket and OSC, so visualizers can show them.
2. **Match metric:** a simple score of how well the detected breath follows the pacer.
3. **Detector prior (optional):** a detector can use the pacer to decide whether a new sound is an inhale or an exhale.

The pacer is **off by default**. While it is off, `breath.py` behaves exactly as
it did before the pacer was added. The golden-file check (`tests/run_golden.py`)
confirms this.

User-facing reference (commands, message fields): README.md, section "Pacer".

---

## 1. Sequences: `pacer/sequences.json`

All sequences live in one JSON file, as a list. To add a sequence, add an entry.

```json
{
  "sequences": [
    {"id": "a52", "name": "A52", "description": "5 s inhale, 5 s exhale, 2 s hold out",
     "steps": [{"state": "inhale", "s": 5}, {"state": "exhale", "s": 5},
               {"state": "hold_out", "s": 2}]},
    {"id": "box", "name": "Box breathing", "description": "4 s inhale, 4 s hold in, 4 s exhale, 4 s hold out",
     "steps": [{"state": "inhale", "s": 4}, {"state": "hold_in", "s": 4},
               {"state": "exhale", "s": 4}, {"state": "hold_out", "s": 4}]}
  ]
}
```

- **`id`** is how a sequence is chosen (`--pacer`, WebSocket commands) and the `sequence` field of every pacer message. Lookups ignore case.
- **The top level is an object, not a bare list**, so file-wide settings can be added later without breaking existing files.
- **The file is checked when it is loaded:**
  - ids are present and unique
  - each `state` is `inhale`, `exhale`, `hold_in` or `hold_out`
  - each `s` is a number greater than 0
  - each sequence has at least one step, and at least one inhale or exhale
- **Errors name the sequence**, by id, or by position if the id is missing.
- **`--pacer-file`** selects another file, for example a study-specific set. `--pacer-list` prints the sequences.

Possible later additions: ramps (a rate that changes over a session), cycle
counts, curve shapes for each step.

## 2. Timeline: `pacer/schedule.py`

`Pacer(sequence, start)` is a pure timeline with no I/O.

**It runs on the detector's audio clock**, the same `now` the detector gets:
- A pacer run on a recording (`--wav`) is repeatable and lines up exactly with the detected breath.
- Live, the audio clock tracks wall time.

**Step times are always computed from `start`**, never by adding up step lengths, so the pacer never drifts.

| Method | Returns |
|---|---|
| `state_at(t)` | The step in progress at `t`: state, step index, cycle, start time, duration, progress |
| `advance(now)` | The steps that began since the last call. These become `pacer` messages |
| `expected_label(t)` | The breathing phase the pacer asks for at `t`. During a hold, this is the next inhale or exhale step |
| `segments(t0, t1)` | The steps over a window, as annotation `Segment`s, for the metric |

## 3. Control and messages: `pacer/control.py`, `sinks.py`

`PacerController` turns the pacer on, off, and between sequences, and builds the messages.

| Control | Effect |
|---|---|
| `--pacer ID` | Start with `ID` running |
| **P** key (terminal) | Toggle. On = the last sequence used, else the `--pacer` one, else the first in the file |
| WebSocket `{"cmd": "pacer", "sequence": ID}` | Start, or switch to, `ID` |
| WebSocket `{"cmd": "pacer_stop"}` / `{"cmd": "pacer_toggle"}` | Stop / toggle |
| `--cmd T:pacer=ID`, `T:pacer_stop`, `T:pacer_toggle` | The same at file time `T`, in `--wav` runs (testing) |

**Starting and switching:**
- **The pacer starts immediately**, at step 0, when turned on. A countdown or a client-side trigger can be added later, because the start time is one value passed to `Pacer`.
- **Switching** sends `pacer_stop` (`"reason": "switch"`) for the old sequence, **clears the match history**, then sends `pacer_start` and the first `pacer` step of the new sequence.
- **Stopping** sends `pacer_stop` (`"reason": "stop"`) and clears the history.

**Messages** (fields are listed in README.md):

| Message | When |
|---|---|
| `pacer_start` | On start or switch. Carries the full step list, so a client can draw the sequence ahead |
| `pacer` | At each step start. Carries `duration_s`, so a client animates the step itself. There is no 20 Hz pacer stream |
| `pacer_match` | Once per pacer cycle (section 4) |
| `pacer_stop` | On stop or switch |

**Why `"event": "pacer"` + `state`** rather than reusing `inhale` / `exhale`:
existing clients would mistake those for detected breaths. Clients that don't
know the pacer events ignore them.

**Where pacer messages go:**
- stdout, WebSocket (to every client, no subscription needed), and OSC: `/breath/pacer`, `/breath/pacer/start`, `/breath/pacer/stop`, `/breath/pacer/match`.
- Their own `pacer_log.csv`. This file is created only when the first pacer message is sent, so `breath_log.csv` stays breath-only and a run without the pacer writes no extra file.

## 4. Match metric: `pacer/match.py` + `evaluation/pacer_match.py`

### What is compared

**The detected breath is the detector's corrected timeline**, built by
`evaluation.timeline.corrected_timeline`, the same function the evaluator
scores. It applies every assertion in order, so:

- **Corrections are counted.** Flips (auto / manual / sync) rewrite the stretch of time they cover.
- **Holds relabel the silence before them.** When a hold is confirmed, its `hold` assertion is dated back to the start of the silence, so the `none` stretch before confirmation becomes the hold. This is ordinary backdating, not a recorded correction (kind `hold`, no `corrected` tag).
- **Silence shorter than the detector's `hold_min_s` stays `none`** and never matches the pacer.

**The pacer is turned into frames with `timeline.truth_arrays`**, exactly like
ground-truth labels. Both use the evaluator's 10 ms grid and state codes.

### Numbers

| | Definition |
|---|---|
| `agreement` | Share of frames where the detected state equals the pacer state, with a grace window (below) |
| `lag_s` | Mean (detected start − pacer start) over pacer inhale/exhale steps paired one-to-one with a detected phase of the same label (IoU ≥ 0.5, `score.match_segments`; the same pairing as the evaluator's `onset_err_s`). Unpaired steps are left out |

**Grace window (one-sided, 0.5 s).** After each pacer step change, for 0.5 s,
a frame also counts as a match if it equals the *previous* step's state.

- **Example:** the pacer switches from inhale to exhale at t = 10.0, and the person starts exhaling at 10.4. Without grace, 10.0–10.4 is 0.4 s of mismatch for a normal reaction time. With grace it costs nothing; a switch 1.2 s late costs 0.7 s.
- **Why only after the change:** the corrected timeline already backdates onsets, so detector latency is mostly removed. What remains is human reaction time, which only makes people late.
- **Free credit is bounded.** Inside the window two states are accepted, which gives free credit of about (steps × 0.5 s) / cycle length. That is 12.5% for both A52 and box. A two-sided 0.75 s window would give about 37%, too generous.
- **Consistent lateness still shows** in `lag_s`, so agreement can stay forgiving.

### Window, weighting and timing

- **Per cycle.** Both numbers are worked out for each pacer cycle.
- **Window and weights.** The scored window is the **last 10 pacer cycles**, weighted `0.8^age` (newest = 1). At 0.8 the newest cycle carries about 22% of the weight over 10 cycles: smooth, but still responsive. (`bpm_rolling` uses 0.5, which would make this score jumpy.) Before 10 cycles have passed, the available cycles are used.
- **Settle delay.** Each `pacer_match` is sent **`settle_s` = 2 s after a pacer cycle ends**. This is longer than the energy detector's 1.5 s `hold_min_s`, so a hold at the end of a cycle is confirmed before that cycle is scored.
- **Late corrections fix older cycles.** The window is rebuilt from the corrected timeline every time, so a correction arriving later fixes the scores of the cycles it covers.
- **Extra fields.** `agreement_last` (the newest cycle alone) and `pacer_bpm` (for comparing with `bpm_rolling`) are sent too.

Parameters (`PacerController` / `PacerMatch` arguments): `grace_s=0.5`,
`settle_s=2.0`, `window_cycles=10`, `decay=0.8`.

### Sharing with the evaluator

| Shared piece | Used for |
|---|---|
| `timeline.CODES`, `corrected_timeline`, `truth_arrays`, `n_frames` | Building both timelines |
| `score.runs`, `score.match_segments` | `lag_s` |
| `annotations.Segment` | The pacer's steps |

The only new scoring code is `evaluation/pacer_match.py`: `window_arrays`,
`grace_alternative`, `match_arrays`.

**There is no separate offline scoring mode.** `breath.py --wav rec.wav --pacer ID` already computes the metric offline with the live code. Live sessions are not recorded yet; `--pacer-start` (a pacer that began partway through a recording) can be added if needed.

### Caveats

- **Quiet inhales.** Calm breathing is quiet, and a missed inhale lowers `agreement`. `lag_s` (from paired phases) is more robust.
- **No live scores on screen.** The design notes advise against showing scores during a session. The metric is sent; each visualizer decides how to use it, for example fading the pacer out once agreement stays high.
- **The prior inflates agreement.** With the prior on, the detector leans toward the pacer, which pushes `agreement` up. Every `pacer_match` (and `pacer_start`) carries `"prior"`, so the two modes are never mixed up.

## 5. Detector prior

**Detectors opt in.** A detector that supports a prior defines `self.prior = None`.

**`breath.py` sets it by default** to `PacerController.prior`, a function of
signal time that returns the pacer's `expected_label(t)`, or `None` while the
pacer is off. So a detector that supports the prior follows any running pacer.
`--no-pacer-prior` turns this off. A detector without the attribute is
unaffected. Currently **`band` uses it and `energy` ignores it.**

**How `band` labels a sound today:**
- The spectral score (low/high band ratio vs `ratio_boundary_db`) gets a dB nudge toward an expected label, `_expected`.
- `_expected` normally comes from alternation: the opposite of the last phase's final label.
- The nudge is `onset_bias_db` (3 dB) at the onset.
- It is `prior_bias_db` (3 dB) in the re-checks during the first `label_frames` and at the sound's end. Each sound can be flipped at most once.
- Direct inhale↔exhale switches with no silence between them use the spectrum only.

**What the prior changes:** only how `_expected` is set at the sound's start.
- If the prior returns a label at the onset time `frm`, it replaces alternation's.
- The onset nudge is then `pacer_bias_db` (new `BandParams` field, default 3 dB, so sweeps can tune it).
- The re-checks keep using `prior_bias_db`, but towards the same `_expected`. They agree with the onset decision instead of pulling back toward alternation.
- Without this, a double inhale (inhale, inhale) would have the onset nudged toward inhale and the re-check toward exhale.

**It is a nudge, not a rule.** Clear spectral evidence still wins. With
`spectral_label=False` (pure alternation), the prior's label is used directly.

**When the prior matters:** A52 and box already alternate inhale and exhale,
because holds don't break alternation. So for them the prior changes little.
It matters for sequences that don't alternate, such as cyclic sighing
(inhale, inhale, long exhale).

## 6. Simulator

`simulate.py --pacer ID` breathes a sequence exactly (`Simulator(steps=...)`)
and runs the pacer alongside it, through the real Derive and Sinks. Exact
breathing scores `agreement` ≈ 1 and `lag_s` ≈ 0; `--speed` makes it drift off
the pacer.

While building this, a simulator timing bug was fixed: adding up the 0.05 s
steps left each segment one frame (0.05 s) long, so box drifted 0.2 s per
cycle.

## 7. Tests

- **Golden files:** with the pacer off, the output is unchanged (`run_golden.py check`).
- **`tests/test_pacer.py`:**
  - sequence loading and validation
  - timeline boundaries and cycles, and that each step is announced once
  - `expected_label` during holds
  - grace window, weighting, `lag_s`
  - that a flip relabels the past
  - simulated exact breathing scores about 1, and too-fast breathing scores lower
  - switching sends `pacer_stop` and clears history
  - toggle, bad commands, and the prior only while enabled and running
  - pacer messages reach their own CSV and OSC, and no pacer means no pacer CSV
  - band's prior: replaces alternation at onset, `None` falls back to alternation, spectral evidence still wins, energy has no prior

## 8. Not done yet

- **Pacer in the other visualizers** (`mandala.html`, `breathcurve.html`). `wave.html` has it: the pacer drives the reeds, which are shown only while it runs. They lean toward the viewer through each inhale and away through each exhale, at a constant speed that reaches full lean at the step's end, and stay put (with their noise) on holds. P there sends `pacer_toggle`.
- **Starting later:** a lead-in delay, or a start triggered by a client or by the next detected inhale.
- **Lag-compensated agreement**, as an alternative to the grace window: shift the pacer by each person's measured lag.
- **Recording live sessions**, for replaying and re-scoring them later.
