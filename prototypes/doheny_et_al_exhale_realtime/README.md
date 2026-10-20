# Exhale detection prototype

Python implementation of the exhale-detection and respiratory-rate algorithm
from Doheny et al., *Estimation of respiratory rate and exhale duration using
audio signals recorded by smartphone microphones*, Biomedical Signal
Processing and Control 80 (2023) 104318.

There are two versions:

- **Offline** (`exhale_detection.py`): follows the paper closely and processes
  a complete recording.
- **Real-time** (`realtime_detector.py`): the same pipeline rebuilt to work on
  live microphone audio, with a scrolling matplotlib display.

Both report the respiratory rate, mean exhale duration and the start/end time
of each detected exhale. The paper's signal-quality classifier and any inhale
detection are not included.

## Files

| File | Purpose |
|---|---|
| `exhale_detection.py` | Offline algorithm, command-line tool and plotting helper |
| `realtime_detector.py` | Real-time detector, live display, microphone and file-replay input |
| `synthetic_test.py` | Generates fake breathing audio with known exhales and checks both detectors against it |

## Requirements

- Python 3.9+
- `numpy`, `scipy`, `matplotlib`
- `sounddevice` — only for live microphone input. On Linux it also needs the
  PortAudio library (`sudo apt install libportaudio2`); on Windows and macOS
  it's included.
- [ffmpeg](https://ffmpeg.org/) — only for non-WAV input (e.g. `.m4a` from
  iPhone Voice Memos)

```
pip install numpy scipy matplotlib sounddevice
```

## Recording tips

The paper's protocol: hold the microphone about 2 cm from your mouth/nose,
sit at rest in a quiet room, and breathe naturally. Other setups may give
worse results. For a phone this means holding it horizontally; for a laptop,
a headset or external microphone is easier to position than the built-in one.

## Real-time detection

```
python realtime_detector.py                     # live microphone
python realtime_detector.py --list-devices      # find your microphone's index
python realtime_detector.py --device 2 --save-recording session.wav
python realtime_detector.py --save-recording session.wav --save-plot session.png
python realtime_detector.py --file recording.wav            # replay at real speed
python realtime_detector.py --file recording.wav --headless # fast, no plot
```

The window shows the last 30 s: the breath envelope (green) and adaptive
threshold (orange) on top, and detected exhales below (light blue while
provisional, dark blue once confirmed). "EXHALE" appears while you breathe
out. Each event is also printed to the console. Close the window to stop.

Options:

- `--device N` — input device index or name (default: system default).
- `--save-recording PATH` — when the session ends, save the audio to a WAV
  file, so it can be re-run later with `--file` or analysed offline.
- `--save-plot PATH` — when the session ends, save a figure of everything
  detected live, laid out like the offline `--plot` figure: raw audio; the
  breathing rate over the session (the initRR estimate as it updated, plus
  breath-by-breath rate); and the full envelope and threshold with confirmed
  and retracted exhales. The warm-up period is shaded grey.

Both save options work with the microphone, `--file` replay and
`--headless`. The session ends when you close the window (or when a
`--headless` run finishes).
- `--fs HZ` — microphone sample rate (default 16000).
- `--window S` — seconds of history shown (default 30).
- `--fps N` — plot refresh rate (default 10; lower it if the window lags).
- `--mains 50|60` — mains frequency for hum removal (see below).
- `--quiet` — don't print events.

What to expect:

- The first 10 s are a warm-up while the breathing rate is first estimated.
  Exhales are still detected, but with fewer checks.
- A new exhale is reported about 0.55 s after it starts. That is ~0.35 s of
  smoothing delay plus the paper's 0.2 s minimum exhale length.
- Exhales are confirmed 1–3 s after they end, once the paper's timing rules
  can no longer merge or remove them. Occasionally a provisional exhale is
  retracted instead.

## Offline analysis of a recording

```
python exhale_detection.py recording.wav
python exhale_detection.py recording.m4a --plot result.png --mains 60
```

- `--plot PATH` — save a diagnostic figure (raw audio, spectrum, envelope
  with threshold and detected exhales).
- `--mains 50|60` — mains electricity frequency where the recording was made
  (50 Hz in Europe, 60 Hz in North America). Used to remove charger hum if
  present. Default 50.

## Synthetic test

```
python synthetic_test.py                  # 14 breaths per minute
python synthetic_test.py --rate 20 --seed 3
python synthetic_test.py --realtime       # compare the real-time detector too
```

This writes `synthetic_breathing.wav` and `synthetic_result.png`, and prints
the true vs. estimated rate and exhale duration plus how many exhales were
matched, missed or falsely detected. The WAV can be replayed with
`realtime_detector.py --file synthetic_breathing.wav` to see the live display
without a microphone.

## Use as a library

Offline:

```python
from exhale_detection import load_audio, detect_exhales, Params

x, fs = load_audio("recording.wav")
result = detect_exhales(x, fs, Params(mains_hz=60))
print(result.respiratory_rate_bpm, result.exhale_duration_s)
```

Real-time — feed audio blocks as they arrive:

```python
from realtime_detector import RealtimeExhaleDetector

det = RealtimeExhaleDetector(fs=16000)
for block in audio_blocks:              # e.g. 50 ms numpy arrays
    for kind, exhale, now in det.process(block):
        print(kind, exhale.start, exhale.end)
print(det.stats())                      # rate and exhale duration, last 60 s
```

All constants are fields of `Params` (paper values) or `RTParams` (real-time
settings) and can be overridden.

## Notes

Where the paper is ambiguous, or where the real-time version has to differ
from it, the choice is marked `DEVIATION` or `ASSUMPTION` in the code
comments.
