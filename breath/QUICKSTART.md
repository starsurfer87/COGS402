# Quickstart

Run everything from the `breath/` folder. `<...>` marks a point of variation;
the options for each are listed below the commands.

## 1. Live breath detection → visualizer

```bash
python breath.py --ws --detector <DETECTOR>   # terminal 1
python -m http.server 3000                    # terminal 2
# browser: http://localhost:3000/<VISUALIZER>
```

- `<DETECTOR>`: `band` (default), `energy`, `threshold`
- `<VISUALIZER>`: `wave.html`, `mandala.html`, `breathcurve.html`
- Optional: `--param-file FILE` to load detector settings from a JSON file, e.g.
  `--param-file detectors/band_mouth_breathing_defaults.json`,
  `--param KEY=VALUE` (repeatable) to override a detector setting (wins over the file),
  `--wav FILE` to use a recording instead of the mic, `--osc` to also send OSC.
- Pacer (off by default): `--pacer <SEQUENCE>` to start one, **P** to toggle.
  `band` follows a running pacer unless `--no-pacer-prior`. `<SEQUENCE>`: `a52`, `box`, `cycsigh`
  (`--pacer-list` shows all; add more in `pacer/sequences.json`).

## 2. Synthesized breath → visualizer

```bash
python simulate.py                            # terminal 1
python -m http.server 3000                    # terminal 2
# browser: http://localhost:3000/<VISUALIZER>
```

- `<VISUALIZER>`: as above
- Optional: `--peak N`, `--speed N`, `--inhale-s / --hold-in-s / --exhale-s / --hold-out-s N`,
  `--jitter N`, `--cycles N`, `--pacer <SEQUENCE>` (breathe a pacer sequence, with the pacer running).
  Live keys: ↑/↓ peak, ←/→ speed, Space restart.
- Don't run alongside `breath.py` (both use port 8765).

## 3. Labeller

```bash
python labeling/server.py --record <NAME>     # record new clip → data/recordings/<NAME>.wav
python labeling/server.py --audio <AUDIO>     # label an existing recording
```

- `<NAME>`: any name for the new clip, e.g. `set2_fm`
- `<AUDIO>`: path to a recording, e.g. `data/recordings/set1_fm.wav` (`.wav`, `.m4a`, `.mp4`, `.mp3`)
- Opens `http://127.0.0.1:8770/`. While recording, hold **I** / **E** during inhales / exhales.
  **Save** (Ctrl+S) writes `<AUDIO>.labels.txt` next to the audio.

## 4. Evaluator (scores + plots)

```bash
python evaluation/evaluate.py --audio <AUDIO> --labels <LABELS> --detector <DETECTOR>
```

- `<AUDIO>`: recording, e.g. `data/recordings/set1_fm.wav`
- `<LABELS>`: its label file, e.g. `data/recordings/set1_fm.labels.txt`
- `<DETECTOR>`: `band` (default if omitted), `energy`, `threshold`; repeat `--detector` to compare several
- Optional: `--param-file FILE` scores a saved set of parameters (also works with
  `evaluation/sweep.py`).
- Plots are saved to `data/plots/` by default, text reports to `data/results/` and run logs to `data/logs/`.
