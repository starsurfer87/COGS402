# Exhale detection prototype

Offline Python implementation of the exhale-detection and respiratory-rate
algorithm from Doheny et al., *Estimation of respiratory rate and exhale
duration using audio signals recorded by smartphone microphones*,
Biomedical Signal Processing and Control 80 (2023) 104318.

It processes a complete recording (not real-time) and reports the respiratory
rate, mean exhale duration and the start/end time of each detected exhale.
The paper's signal-quality classifier and any inhale detection are not included.

## Files

| File | Purpose |
|---|---|
| `exhale_detection.py` | The algorithm, a command-line tool and a plotting helper |
| `synthetic_test.py` | Generates fake breathing audio with known exhales and checks the detector against it |

## Requirements

- Python 3.9+
- `numpy`, `scipy`, `matplotlib`
- [ffmpeg](https://ffmpeg.org/) — only for non-WAV input (e.g. `.m4a` from iPhone Voice Memos)

```
pip install numpy scipy matplotlib
```

## Recording tips

The paper's protocol: hold the phone horizontally with the microphone about
2 cm from your mouth/nose, sit at rest in a quiet room, and breathe naturally
for about 90 seconds. Recordings made differently may give worse results.

## Run on a recording

```
python exhale_detection.py recording.wav
python exhale_detection.py recording.m4a --plot result.png --mains 60
```

Options:

- `--plot PATH` — save a diagnostic figure (raw audio, spectrum, envelope with
  threshold and detected exhales).
- `--mains 50|60` — mains electricity frequency where the recording was made
  (50 Hz in Europe, 60 Hz in North America). Used to remove charger hum if
  present. Default 50.

Example output:

```
Initial rate (spectrum):  13.73 bpm
Respiratory rate:         14.23 bpm
Mean exhale duration:      1.32 s
Unusual breathing:       True
Refinement iterations:   2
Exhales detected:        20
     3.07 -    4.32 s  (1.25 s)
     ...
```

## Run the synthetic test

```
python synthetic_test.py                  # 14 breaths per minute
python synthetic_test.py --rate 20 --seed 3
```

This writes `synthetic_breathing.wav` and `synthetic_result.png`, and prints
the true vs. estimated rate and exhale duration plus how many exhales were
matched, missed or falsely detected.

## Use as a library

```python
from exhale_detection import load_audio, detect_exhales, Params

x, fs = load_audio("recording.wav")
result = detect_exhales(x, fs, Params(mains_hz=60))

print(result.respiratory_rate_bpm, result.exhale_duration_s)
for start, end in result.exhales:
    print(f"exhale {start:.2f}-{end:.2f} s")
```

All of the algorithm's constants are fields of `Params` and can be overridden
the same way.

## Notes

Where the paper is ambiguous, the choices made are marked `DEVIATION` or
`ASSUMPTION` in the code comments, e.g. the number of harmonics used for the
initial rate estimate (2) and how the analysis window is cropped without
manual annotations.
