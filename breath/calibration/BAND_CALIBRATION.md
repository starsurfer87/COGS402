# Band detector calibration

How to calibrate the `band` detector on any set of labelled recordings (for example mouth breathing,
nose breathing, or a new microphone or person). It follows the process used for the original
mouth-breathing tuning (see `BAND_DETECTOR_DESIGN.md`): measure from the labelled audio, fix
specific failures by hand, then sweep a grid and choose the trade-off.

Status: proposed flow. Nothing has been run yet.

## Files

Everything edited or produced by a calibration lives in `calibration/`, except the final parameter
file, which sits next to the other parameter files in `detectors/` (step 5).

```
calibration/
    BAND_CALIBRATION.md      this document
    band_analysis.py         step 1 analysis
    results/<name>/          one folder per calibration: reports, sweep results, working.json
```

## Terms used below

| Term | Meaning | Example |
|---|---|---|
| `<name>` | Short name for the calibration, used in file names | `nose` |
| `<rec1>,<rec2>,...` | The recordings tuned on (the tuning set) | `set1_fn,set1_mn,set1_sn` |
| `<start file>` | The parameter file the calibration starts from | `detectors/band_mouth_breathing_defaults.json` |
| `<working file>` | The parameter file updated as choices are made | `calibration/results/<name>/working.json` |
| `<out dir>` | Where results for this calibration are saved | `calibration/results/<name>/` |

## Inputs

1. **Recordings:** each is a `.wav` in `data/recordings/` with a finished `.labels.txt` beside it.
   A recording with no labels yet, or only some, must not be in the tuning set.
2. **Tuning set summary**, filled in before starting. It shows how much each recording counts:

   | Recording | Description | Length | Inhales / exhales | Holds (in / out) |
   |---|---|---|---|---|
   | | | | | |

   A recording with many phases dominates the pooled numbers, and only recordings with holds can
   test hold behaviour. So every decision is checked per recording as well as pooled.
3. **Start file:** normally the current best parameters for the closest existing condition.

## Flow

```
0. Baseline        run the start file on the tuning set
        |
1. Measure         band edges and inhale/exhale boundary from labelled audio
        |          GATE: does the band ratio separate inhales from exhales?
        |
2. Diagnose        look at each recording's errors, fix specific failures
        |
3. Sweep           grids; you choose each trade-off
        |
4. Re-check        confirm earlier choices still hold; back to 2 if not
        |
5. Save and report parameter file, results, write-up
```

All commands run from `breath/` in the `cogs402` environment.

## 0. Baseline

1. Spot-check the labels of the tuning set in the labelling tool. Every later step trusts them.
2. Copy the start file to `<working file>`.
3. Run it on the tuning set:

```
python evaluation/sweep.py --param-file <start file> --primary <rec1>,<rec2>,... \
    --per-recording --results-dir <out dir>/0_baseline
```

**Output:** the starting scores that every later change is compared with.

`sweep.py` also replays every other labelled recording in the folder and prints a table for each.
Only the PRIMARY table and the per-recording tables of the tuning set count here.

## 1. Measure from the labelled audio

For each labelled inhale and exhale, compute low-band energy, high-band energy and their difference
in dB. This is `calibration/band_analysis.py`, a read-only analysis that accepts any list of
recordings:

```
python calibration/band_analysis.py --recordings <rec1>,<rec2>,... --original --edges \
    --out <out dir>/1_bands.txt
```

1. Try several band splits, including the current one.
2. For each split, report the inhale and exhale ratio distributions, per recording and pooled.
3. Fit `ratio_boundary_db` for each recording and for the pooled set.
4. Leave one recording out: fit on the others, test on the one left out, for every recording. (This
   needs at least two recordings; with one, split it in time and say so.)

**Choose:** `low_lo`, `low_hi`, `high_lo`, `high_hi`, `ratio_boundary_db`.

**Gate:** the spectral label only works if the ratio separates inhales from exhales. For the mouth
recordings it classified every labelled phase correctly, also when left out.

| Held-out result | Next step |
|---|---|
| Close to every phase correct | Continue |
| Good with other band edges | Adopt them, continue |
| Poor with every split | Stop and decide: rely on loudness (`level_weight_db`), on alternation (`spectral_label=false`), or change the detector |

The thresholds for "close" and "poor" are your call once the numbers are visible.

## 2. Diagnose and fix by hand

Run each recording with the values from step 1 and read the report and plot:

```
python evaluation/evaluate.py --audio data/recordings/<rec>.wav \
    --labels data/recordings/<rec>.labels.txt --detector band \
    --param-file <working file>
```

| Symptom | Look at |
|---|---|
| Quiet inhales missed or found late | `on_db`, the noise floor (`floor_rise_db_per_s`, `warmup_s`) |
| False starts from clicks or short noises | `onset_confirm_frames`, `on_db` |
| Phases end late | `release_ms`, `off_db`, `offset_confirm_frames` |
| One phase split in two | `bridge_gap_s`, `off_db` |
| Missed or false direct inhale/exhale switches | `switch_frames`, `switch_margin_db`, `label_frames` |
| Many flips | `onset_bias_db`, `prior_bias_db`, `flip_margin_db` |

Change one thing at a time, re-run every recording in the tuning set, and keep the change only if it
fixes the symptom without making another recording clearly worse. Record each change and its reason.

A failure that no parameter can fix is written down as a known limit. Changing detector code is a
separate decision.

## 3. Sweep

Each sweep starts from `<working file>`. After each one, you choose the values and they go into the
file before the next sweep.

| Order | Grid | Settings |
|---|---|---|
| A | `onset_confirm_frames=1,2,3,5,8` x `on_db=6,8,10,12` | 20 |
| B | `level_weight_db=0,5,10,20` | 4 |
| C | `onset_bias_db` and `prior_bias_db`, e.g. `0,3,6` x `0,3,6` | 9 |

```
python evaluation/sweep.py --param-file <working file> --primary <rec1>,<rec2>,... \
    --per-recording --grid onset_confirm_frames=1,2,3,5,8 --grid on_db=6,8,10,12 \
    --results-dir <out dir>/3a_onset
```

What to compare:

| Concern | Columns |
|---|---|
| Responsiveness | `lat in / ex`, `seg F1 strict` |
| Accuracy | `seg F1 corr`, `frame F1`, missed phases |
| False starts | `spur strict`, `spur/min` |
| Label stability | `flips/100` |
| Holds (recordings with holds only) | `holdF1 s / c` |

The sweep does not pick a winner. If a chosen value is at the edge of its grid, extend the grid and
run it again. Skip a sweep if the tuning set cannot test it (for example, no loudness difference to
use in B).

## 4. Re-check

Last time, some choices were made before the final onset settings and were not revisited. To avoid
that:

1. Re-run the step 1 boundary check around the chosen `ratio_boundary_db` (e.g. +/- 3 dB).
2. Re-test each step 2 change by reverting it alone.
3. If anything now points the other way, return to step 2.

## 5. Save and report

1. Save the full parameter set as `detectors/band_<name>_defaults.json`. The defaults in `band.py`
   and the other parameter files stay unchanged.
2. Run the final sweep with that file and compare it with the baseline, pooled and per recording.
3. Run the tests: `python -m unittest discover -s tests`.
4. Add to `BAND_DETECTOR_DESIGN.md`: the tuning set, the chosen values, how each was chosen
   (measured, hand fix, sweep or unchanged), the results and the known limits.

## Limits of this process

- The same recordings are used to tune and to score, so the results are optimistic for new
  recordings or other people. Describe it as exploratory tuning on a development set. If other
  labelled recordings of the same condition exist, keeping some out of the tuning set and scoring
  them once at the end would give an honest estimate.
- Parameters are tuned one group at a time, so interactions between groups can be missed.
- Parameters not named in steps 1-3 keep their current values unless a step 2 symptom points to
  them. `hold_min_s` stays at 0.5 s to match the labeller.
