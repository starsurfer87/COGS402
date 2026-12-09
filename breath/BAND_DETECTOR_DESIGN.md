# New breath detector: `band` (stages 1-3) plus a latency / false-start sweep tool

## Context

The `energy` detector reports phase onsets late: a 200 ms RMS window and a 500 ms Hann smooth delay the
envelope by about 250 ms, then a 150 ms onset confirmation is added. The backdating hides this in the
corrected timeline, but strict-realtime scoring and the live events pay for it. It also labels phases by
strict alternation, so one missed quiet inhale inverts everything after it.

The new detector is built from the plan worked out in this conversation (loosely based on the Doheny et al.
exhale prototype, extended to inhales): 10 ms frames, low/high-band energy in dB above a noise floor, an
on/off hysteresis for breath vs. pause, a spectral (band-ratio) inhale/exhale label with a soft order prior,
and an explicit four-state machine. The goal is the lowest onset latency that does not produce too many
false starts, and the user wants to choose that trade-off themselves from scores on their labelled recordings.

## Deliverable 0: save a copy of this design doc in the repo

First action once the plan is approved: copy this document to `breath/BAND_DETECTOR_DESIGN.md` (next to
`DESIGN_SPEC.md` and `EVENT_CHANGES.md`) and add it to the file list at the end of `breath/README.md`, so it can be
referred back to later. (Plan mode only allows editing this file, so the copy happens at the start of implementation.)

## Decisions already made

- New detector registered beside `energy` (not a replacement), so `evaluation/evaluate.py` compares them.
- No speech gate.
- `derive.py` is done and stays as it is (cycle-based BPM and `cycle_end`, late `cycle_end` on a flip).
  Assertions and the evaluation system are unchanged.
- No retraction: a false start shows up as a short phase.
- Relabelling a phase uses a `flip` assertion with `corrected="auto"` (reuses the existing string).
- One hold threshold, `hold_min_s`, default 0.5 s (matches the labeller's default), drives both the scored
  hold assertion and the `hold_in` / `hold_out` event.
- Build stages 1-3 first with no calibration step. Stage 4 (guided calibration) comes later.
- Every latency- or false-start-relevant setting is a field of the params dataclass, so a sweep can vary it.

## Priorities

- **Minimum requirement:** performing well on the three mouth-breathing recordings (`set1_fm`, `set1_mm`,
  `set1_sm`). Tuning decisions are made on these.
- **Nice to have:** `doubles_sample` (tests that the order prior is soft) and `basic-breath-sample`.
  `basic` mixes mouth and nose breathing, so loudness and spectrum vary even within inhales or exhales,
  which makes it the hardest to label correctly. It is reported separately and does not drive defaults.

## What the labelled data allows (`breath/data/recordings/`)

| Recording | Phases | Gaps between phases | Holds (>=0.5 s) | Role |
|---|---|---|---|---|
| `set1_fm` fast mouth | 52 in / 52 ex | 100 of 103 <0.1 s | 0 | primary |
| `set1_mm` medium mouth | 42 / 42 | mostly 0.1-0.3 s | 0 | primary |
| `set1_sm` slow mouth | 12 / 12 | all 1.1-1.9 s | 23 | primary |
| `doubles_sample` | 8 / 8 | every gap is a hold, 0.7-2.7 s | 15 | stage-2 check |
| `basic-breath-sample` | 22 / 22 | 17 direct (<0.1 s) | 7 | nice to have |

Order in the three primary recordings strictly alternates. `doubles_sample` is in, in, ex, ex, in, in, ex, ex...
(4 inhale->inhale and 4 exhale->exhale pairs), so it has **double exhales as well as double inhales**; the soft
prior has to tolerate both. Direct inhale->exhale switches are well covered by `fm`, `mm` and `basic`. Only mouth
breathing and `basic` are labelled (nose variants in `data/datasets.md` are not). Audio is about 16 kHz mono.

## Step 0: choose band edges (analysis before locking defaults)

Read-only analysis over the labelled recordings: per labelled inhale and exhale, compute low-band and
high-band energy and the ratio, over a few candidate band splits (the Doheny pipeline low-passes at 1 kHz;
`energy` uses 80-800 Hz). Report separation (inhale vs exhale ratio distributions) per recording and pooled
over the three primary recordings, plus `doubles_sample` and `basic` separately (so the user can see how far
`basic`'s mouth/nose mix shifts the boundary), before anything becomes a default.

## Detector design: `breath/detectors/band.py` (`BandParams`, `BandDetector`, name "band")

Follows the contract in `detectors/README.md`; pattern copied from `example_threshold.py`, with state and
helpers modelled on `energy.py` (`EnergyDetector._assert`, `_start_phase`, `_flip`, the `display` tuple and
`meter_scale`, `describe()`).

**Front end (stage 1)**
- Re-frame the 256-sample chunks into 10 ms (160-sample) frames, carrying leftover samples between calls
  (as `RealtimeExhaleDetector._frame_acc` does in the Doheny prototype).
- Two causal bandpass filters (`scipy.signal.butter` + `sosfilt` with saved state, as `energy.py` does) for the
  low and high band; per-frame mean-square energy of each; broadband energy = sum, in dB.
- Envelope: one-pole on the dB value with **fast attack, slow release** (separate coefficients). This replaces
  the 200 ms + 500 ms smoothing and is the main latency lever.
- Noise floor in dB: follows the envelope down immediately, creeps up at `floor_rise_db_per_s`.
- Hysteresis: sound ON above `floor + on_db`, OFF below `floor + off_db`.
- Confirmation: `onset_confirm_frames` (default about 3 = 30 ms) and `offset_confirm_frames`; the onset `frm`
  is backdated by the confirmation time (contract: `frm` <= `emitted_at`).
- Short warm-up (`warmup_s`) to initialise the floor; no events during it.
- Frames (about 20 Hz): `level` normalised per phase (EMA of typical peak, as `energy.py` does),
  `amplitude` = linear envelope, `active`, `on_thr` / `off_thr` converted from dB, `speech=False`.

**State machine (stage 1)**
- Four states: inhale, pause after inhale, exhale, pause after exhale; label by strict alternation at first.
- Assertions use existing kinds only: `start`, `end` (with `segment={"peak": ...}`), `hold`, `resume`, `flip`.

**Spectral labelling (stage 2)**
- Per-frame band ratio `r` = low dB - high dB, averaged over the active frames.
- The onset is announced at once with the prior's label (the opposite of the last phase). Once
  `label_frames` of evidence exist, a `flip` (`corrected="auto"`) is sent only if the evidence disagrees with
  the prior by more than `flip_margin_db`. The prior is a bias (`prior_bias_db`), not a hard rule, so it can be
  overruled for double inhales and double exhales. Goal: flips are rare, so the guess has to be reliable.
  (`doubles_sample` is the stress test: with an alternation prior every second phase starts as a wrong guess,
  so `prior_bias_db` is a trade-off between that and the primary recordings.)
- `ratio_boundary_db`: a fixed default for now, chosen from Step 0 on the three primary recordings
  (leave-one-recording-out when judging it, to avoid fitting to the evaluation data); stage 4 replaces it with
  a calibrated value.
- Direct inhale->exhale switches (no gap): while sound is active, a sustained ratio change across the
  boundary (`switch_frames`, `switch_margin_db`) ends the phase and starts the other one.

**Holds and dips (stage 3)**
- `hold` assertion after `hold_min_s` of silence, with `frm` at the start of the silence; `hold_in` after an
  inhale, `hold_out` after an exhale.
- Short dips inside a long phase are bridged with a `resume` assertion (`bridge_gap_s`).

**Not in these stages:** guided calibration (stage 4), SPACE/F commands (`command()` returns `[]` at first).

**Registration:** add `_band` factory and a `"band"` entry in `breath/detectors/__init__.py` (same shape as
`_energy`; `_apply` already casts `--param` values by field type).

## Sweep tool: `breath/evaluation/sweep.py`

`evaluate.py` handles one recording and one parameter set per run, and its log path
(`data/logs/<recording>.<detector>.jsonl`) would be overwritten between parameter values. A small new script
runs a grid and prints a comparison so the user can pick the compromise:

- Inputs: a detector name; `--grid key=v1,v2,v3` (repeatable, cartesian product); recordings default to every
  `data/recordings/*.wav` that has a `.labels.txt`; `--primary` names the recordings pooled for the headline
  numbers (default `set1_fm,set1_mm,set1_sm`); `--exclude-start` (default same as evaluate, 10 s;
  the lead-in noise-floor warm-up should be excluded; note `fm` and `mm` start breathing at 0.6 s, so this
  also drops real breaths: the user may want a smaller value for these short files); optional `--json`.
- For each setting and recording: `replay_file(...)` then `score_log(...)` (both already in
  `evaluation/replay.py` and `evaluation/score.py`), with a unique log path per setting under `data/logs/sweep/`.
- Table, per setting: a pooled row for the primary recordings and one row each for `doubles_sample` and `basic`:
  - **latency:** strict-timeline recognition latency per label (median; from `latency_metrics`);
  - **false starts:** per-label `spurious` count (predicted segments that overlap no true segment) and
    segment-level precision;
  - **accuracy:** segment F1 and frame F1;
  - **flip count:** number of `flip` assertions in the log (so flip rarity is measurable).
- It does not choose a winner; it shows the trade-off.

## Tests

- `breath/tests/test_band.py`: synthetic audio built from noise plus low-band and high-band bursts, checking
  onset latency is bounded by the confirmation time, a burst shorter than the confirmation is ignored, strict
  alternation, a `hold` assertion at `hold_min_s` with the right `frm`, `resume` after a short dip, a direct
  switch, a `flip` when the ratio disagrees with the prior, and two same-type phases in a row (double inhale,
  double exhale) being accepted. Uses the same helpers as `tests/test_detectors`.
- The existing detector contract tests (required attributes, causality by truncation, determinism, frames at
  >= 5 per second, `command()` returns a list) run on every registered detector automatically.

## Verification

1. `conda run -n cogs402 python -m unittest discover -s breath/tests` passes (the `cogs402` env is the project
   Python).
2. `python evaluation/evaluate.py --audio data/recordings/set1_mm.wav --labels data/recordings/set1_mm.labels.txt --detector energy --detector band`
   then read the comparison and the saved plot for each stage.
3. Run the sweep over onset-confirmation, attack/release and `on_db` on the labelled recordings; inspect the
   latency/spurious table with the user.
4. After stage 1, confirm `band` is at least as accurate as `energy` on the three primary recordings with lower
   strict latency; after stage 2 check flip counts are low on the primary recordings and that `doubles_sample`
   labels double inhales and exhales correctly; after stage 3 check hold recall on `set1_sm` and
   `doubles_sample` (and `basic`).

## Pending on the user

- Decide the latency / false-start compromise from the sweep results.
- Later (stage 4): guided calibration and `command()` (SPACE sync, F flip) for live use. A calibrated boundary
  would also help `basic`, whose mouth/nose mix moves the inhale/exhale ratio.

---

# As built (stages 1-3 implemented)

Files: `detectors/band.py` (registered as `band`), `evaluation/sweep.py`, `tests/test_band.py`,
`tests/test_sweep.py`. All stages are in one detector; `spectral_label=false` gives the stage-1
(alternation only) behaviour, `direct_switch` and `bridge_gap_s` switch the later parts on and off.

## What differs from the plan above

- **Two envelopes.** `env_on` (symmetric, fast) decides onsets; `env` (fast attack, slow release,
  `release_ms=60`) decides offsets, holds and the frames. With one slow-release envelope a 10 ms click stayed
  above threshold long enough to pass the onset confirmation, and a 150 ms release made loud phases end
  about 0.3 s late.
- **Floor initialisation.** The floor starts as the median level of the first `warmup_s` (0.2 s) of real signal,
  and frames below `digital_silence_db` (-85) are ignored until then. The labelled recordings start with
  0.3-0.6 s of exact zeros, which otherwise started the floor about 30 dB too low. The band filters also start
  empty (not in the unit-step steady state, which made a loud burst at the start).
- **Band edges** (from the Step 0 analysis): low 80-800 Hz, high 800-4000 Hz. On the three primary recordings
  the low/high ratio separates inhales (mean about 0 dB) from exhales (about +21 dB) with 100% accuracy per
  labelled phase, also when the boundary is fitted on two recordings and tested on the third. The best boundary
  differs per recording (8.6, 15.8 and 10.7 dB for fast, medium and slow mouth breathing), so the default
  `ratio_boundary_db = 12` is a compromise and calibration (stage 4) would remove the guesswork.
- **Direct switches** are judged per frame (not on a window), only on loud frames, and only after
  `label_frames`: the quiet tail of a fading sound looks "inhale-like" and caused false switches.
- **Two prior strengths:** `onset_bias_db` (3) when the label is first chosen from about 30 ms of evidence, and
  `prior_bias_db` (3) when it is re-checked. A strong prior was worse on the primary recordings (flips per 100
  phases rose from 2.6 to 7.7 as it went from 6 to 25 dB), because unlabelled sounds break alternation.
- **Later change:** `sweep.py` and `evaluate.py` now both exclude the detector's warm-up time by
  default (`band` 0.2 s) plus `ignore` regions. The numbers in this file were measured before that.
- **Sweep tool defaults (at the time):** `--exclude-start` was 3 s (evaluate.py uses 10 s, which is most of a 32 s file), and
  the table also reports hold F1 on the corrected timeline, since a hold can only be recognised after
  `hold_min_s` of silence, so the strict hold score is bounded by that.

## Results at the default settings (`python evaluation/sweep.py --detector band --per-recording`)

Segment-level F1 (strict / corrected), false starts, median recognition latency, flips per 100 phases.

| Recording | seg F1 strict / corrected | spurious | latency in / ex (s) | flips/100 |
|---|---|---|---|---|
| **primary pooled** | 0.72 / 0.88 | 27 (10.4/min) | 0.06 / 0.06 | 3.4 |
| `set1_fm` fast | 0.59 / 0.85 | 3 | 0.05 / 0.08 | 0.0 |
| `set1_mm` medium | 0.88 / 0.95 | 5 | 0.13 / 0.00 | 2.3 |
| `set1_sm` slow (holds) | 0.71 / 0.78 | 19 | 0.07 / 0.03 | 15.0 |
| `doubles_sample` | 0.91 / 0.94 | 3 | 0.02 / 0.02 | 6.2 |
| `basic-breath-sample` | 0.66 / 0.70 | 13 | 0.08 / 0.05 | 3.6 |

`energy` on the same recordings (defaults): primary corrected F1 0.11, `doubles_sample` 0.07.
`spectral_label=false` (alternation only) on the doubles clip: 0.39.

## Known limits and the main open lever

- **Unlabelled puffs in `set1_sm`.** After every slow inhale there is a low-heavy burst of about 0.3 s
  (at about the loudness of an inhale, so 20-30 dB quieter than a real exhale there). It looks like an
  exhale onset, is not in the labels, and so counts as a false start and gives the following hold the wrong
  name (`hold_out` instead of `hold_in`). Even `onset_confirm_frames=8` (80 ms) does not remove it; only
  a confirmation of more than 0.3 s would, at a large latency cost. Possible fixes not built: require an
  exhale to beat the preceding inhale's peak by some margin before announcing it, or decide labelling from level
  as well as spectrum.
- **Holds:** corrected hold F1 is about 0.48 on `set1_sm` (strict 0, by definition); the puffs above are the
  main cause. `hold_min_s` is 0.5 s and drives both the assertion and the event.
- **Flips:** 3.5 per 100 phases pooled on the primary set; `onset_confirm_frames` of 5-8 brings it to
  about 1-3 at some cost in latency.
- **Not done:** guided calibration (stage 4), SPACE / `F` keys (`command()` returns `[]`), and the labels for
  the nose recordings. `basic` is the hardest recording (mouth/nose mix).

## Trade-off grid (primary pooled): `--grid onset_confirm_frames=... --grid on_db=...`

A few rows from `python evaluation/sweep.py --detector band --grid onset_confirm_frames=1,2,3,5,8 --grid on_db=6,8,10,12`
(corrected = final belief; latency = median seconds from the true start to the first correct report):

| onset_confirm_frames | on_db | seg F1 strict | seg F1 corr | spurious | lat in / ex | flips/100 |
|---|---|---|---|---|---|---|
| 1 | 8 | 0.661 | 0.867 | 34 | 0.060 / 0.050 | 5.5 |
| 3 (default) | 8 | 0.678 | 0.877 | 25 | 0.060 / 0.060 | 3.5 |
| 5 | 8 | 0.668 | 0.877 | 25 | 0.060 / 0.070 | 3.1 |
| 8 | 8 | 0.652 | 0.886 | 20 | 0.070 / 0.070 | 1.3 |
| 8 | 10 | 0.595 | 0.872 | 16 | 0.090 / 0.090 | 0.9 |
| 8 | 12 | 0.529 | 0.844 | 15 | 0.100 / 0.090 | 0.9 |

The latency changes little because confirmation is counted in 10 ms frames; most of the remaining latency is
the time the envelope takes to cross the threshold. A higher `on_db` costs strict F1 (quiet inhales are found
later or missed).

**Chosen by the user:** the bottom row, `onset_confirm_frames=8` and `on_db=12`, are now the defaults
(`level_weight_db` stays 0). The "Results at the default settings" table above and the first four grid rows
were measured with the earlier defaults (3 frames, 8 dB) and have not been re-run.

**Later change:** `on_db` is now 10 (`onset_confirm_frames` stays 8). On the three primary recordings, with
`off_db=4`:

| on_db | seg F1 strict | seg F1 corr | spurious | missed | lat in / ex | flips/100 |
|---|---|---|---|---|---|---|
| 10 (default) | 0.673 | 0.882 | 18 | 1 | 0.070 / 0.070 | 0.9 |
| 12 | 0.596 | 0.856 | 16 | 4 | 0.085 / 0.080 | 0.9 |

## Loudness as a second cue (`level_weight_db`, off by default)

Added after the first results, so the label does not rest on the spectrum alone. Once both labels have finished
phases, a phase's peak level is placed between the typical inhale and exhale peaks (learned online, in dB) and added
to the spectral score with weight `level_weight_db`. It switches itself off unless exhales are louder than
inhales by `level_min_gap_db` (6 dB). It is not used in the first `level_min_frames` (5) of a phase. During the live
re-check only loudness pointing towards exhale counts (a ramping phase looks quiet at first, which proves
nothing); the full two-sided evidence is used in the final check when the sound ends, and in the direct-switch
test (`level_in_switch`). A fix made along the way: "is this frame loud" for the switch test now uses the raw frame
level, because a fading envelope stayed above the threshold after the sound had stopped and caused false switches
(strict primary F1 0.678 -> 0.721 by itself).

Sweep `--grid level_weight_db=0,5,10,20` (primary pooled; other recordings in brackets, corrected F1):

| weight | seg F1 strict / corr | spurious | flips/100 | hold F1 corr | `set1_fm` strict | `basic` corr | `set1_mm` corr |
|---|---|---|---|---|---|---|---|
| 0 (default) | 0.721 / 0.877 | 27 | 3.4 | 0.44 | 0.59 | 0.70 | 0.95 |
| 5 | 0.597 / 0.861 | 21 | 4.3 | 0.61 | 0.39 | 0.92 | 0.98 |
| 10 | 0.576 / 0.836 | 23 | 7.0 | 0.74 | 0.35 | 0.89 | 0.93 |
| 20 | 0.597 / 0.749 | 38 | 9.3 | 0.57 | 0.52 | 0.74 | 0.78 |

What it does: a small weight clearly helps recordings where the spectrum is ambiguous or phases are slow
(`basic` 0.70 -> 0.92, `set1_mm` 0.95 -> 0.98, hold F1 0.44 -> 0.61 / 0.74), and removes some false starts. It
costs strict F1 on `set1_fm` (0.59 -> 0.39): in fast breathing the direct switches carry most of the phases, and a
new exhale ramps up from quiet, so its first frames look inhale-like and the switch is delayed. Flips rise from 3.4
to 4.3-7.0 per 100. Weights of 20 or more hurt everywhere. Using the level only in the label check (no
`level_in_switch`) changes almost nothing on the primary recordings.

The unlabelled puffs in `set1_sm` are not removed at weights of 10 or less: they have a more extreme spectrum than
a real exhale (+27 dB against +21 dB), so a loudness score has to outweigh that. A ramping real exhale and a quiet
puff look the same for the first moments, which is the underlying tension. Default left at 0; 5 is the suggested
value if hold accuracy and mixed mouth/nose breathing matter more than strict F1 on very fast breathing.
