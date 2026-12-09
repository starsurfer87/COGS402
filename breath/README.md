# breath.py — Real-Time Breath Detection

A real-time breath detection tool that reads from a desktop microphone and
emits structured breath events (inhale, exhale, cycle end) with timestamps,
durations, amplitude, and rolling BPM. Events are output as JSON to stdout,
logged to CSV, and optionally broadcast via OSC or WebSocket.

Designed as a foundation for creative and biofeedback applications — breath
as a control signal for generative art, Stable Diffusion parameters, music,
and interactive installations.

---

## Stack

| Library | Role |
|---|---|
| `sounddevice` | Mic input via real-time callback |
| `scipy.signal` | 4th-order Butterworth bandpass filter |
| `numpy` | Envelope / RMS calculation |
| `python-osc` | OSC output (optional, `--osc` flag) |
| `websockets` | WebSocket broadcast (optional, `--ws` flag) |
| `ffmpeg` | Reading `.m4a` / `.mp4` / `.mp3` recordings (not needed for `.wav` or the live mic) |

Python 3.10 or newer. The easiest setup is conda (it also installs ffmpeg);
pick any environment name:

```
conda env create -n breath -f environment.yml
conda activate breath
```

Without conda: `pip install numpy scipy sounddevice python-osc websockets`,
plus ffmpeg from your package manager if you need non-WAV recordings.

---

## Running

```bash
# Basic — detect and print events to terminal
python breath.py

# With OSC output to 127.0.0.1:9000
python breath.py --osc

# With WebSocket broadcast on ws://localhost:8765
python breath.py --ws

# Both outputs at once
python breath.py --osc --ws

# Calibrate speech gate threshold for your environment
python breath.py --calibrate

# Run the detector offline on a recording (for testing / tuning).
# WAV works directly; .m4a / .mp4 / .mp3 need ffmpeg.
python breath.py --wav my_breathing.wav

# Choose a detector and override its parameters (see "Detectors" below)
python breath.py --detector energy --param hold_min_s=1.0

# Start with a breath pacer running (see "Pacer" below)
python breath.py --ws --pacer a52
```

---

## Mandala Visualizer (mandala.html)

A browser-based real-time visualizer that connects via WebSocket and animates
a breathing mandala driven by detected breath events.

**To run:**

1. Start breath.py with the `--ws` flag:
   ```
   python breath.py --ws
   ```

2. In a second terminal, start a local HTTP server:
   ```
   python -m http.server 3000
   ```

3. Open in browser:
   ```
   http://localhost:3000/mandala.html
   ```

> **Important:** Open via `http://localhost:3000` — not as a `file://` path.
> Browsers block WebSocket connections from file:// origins.

**Status indicator (top right):**
- `WAITING` — WebSocket connected, no breath events received yet
- `LIVE` — actively receiving and animating to breath data
- `DISCONNECTED` — breath.py was stopped; mandala freezes and drifts to rest
- `SIMULATING` — no WebSocket connection; shows an idle sine animation

**Note on output stability:** OSC is more reliable than WebSocket for
production use — it is UDP-based, requires no browser, and has no connection
state or security permission issues. WebSocket is provided for browser-based
visualizations like the mandala.

---

## Breath Curve Visualizer (breathcurve.html)

A browser-based live plot of the last 30 seconds of breath loudness
(`amplitude`, on a dB scale), coloured by the detected phase (amber = inhale,
green = exhale, grey = silence/pause). Use it to see what the detector sees
and to tune `ON_RATIO` / `OFF_RATIO`.

**To run** (same setup as the mandala):

1. Start breath.py with the `--ws` flag:
   ```
   python breath.py --ws
   ```

2. In a second terminal, from the folder containing the HTML files, start a
   local HTTP server (skip if one is already running for the mandala):
   ```
   python -m http.server 3000
   ```

3. Open in browser:
   ```
   http://localhost:3000/breathcurve.html
   ```

> **Important:** As with the mandala, open via `http://localhost:3000`, not as
> a `file://` path. Browsers block WebSocket connections from file:// origins.

Both pages can be open at the same time. Until breath.py connects, the page
shows a simulated breath and the status indicator reads `SIMULATING`; the
other status values are the same as for the mandala.

---

## Breath Simulator (simulate.py)

Plays a simulated breath cycle (inhale → hold in → exhale → hold out) so you can
test the browser visualizations without depending on the detector. It produces
the same detector outputs as a real detector and runs them through the real
`derive.py` and `sinks.py`, so the stdout JSON, CSV, WebSocket and OSC output
has the same events, ids, durations, amplitudes, `bpm_rolling`, `cycle_end` and
20 Hz `level` messages as `breath.py`.

```
python simulate.py                        # default breath, ~13 s per cycle
python simulate.py --peak 1.5 --speed 2   # louder and twice as fast
python simulate.py --hold-in-s 0 --cycles 5
python simulate.py --pacer box               # breathe a pacer sequence exactly, with the pacer running
```

Open the pages exactly as for `breath.py` (HTTP server + `http://localhost:3000/wave.html`).
Don't run it at the same time as `breath.py` — both use WebSocket port 8765.

Options: `--peak` (peak `level`; 1.0 = a typical breath), `--speed` (2.0 = twice
as fast), `--inhale-s / --hold-in-s / --exhale-s / --hold-out-s` (durations at
speed 1; 0 for a hold removes it), `--jitter` (random variation, e.g. 0.15),
`--cycles N`, `--osc`, `--csv` (default `sim_log.csv`).

Live keys in its terminal: ↑/↓ peak ±0.1, ←/→ speed ±0.1×, Space restarts at an inhale.

**What's on the plot:**
- Dashed lines: the detector's `on` and `off` thresholds (breath sound starts
  above `on` and ends below `off`).
- Filled dots: a new phase starting. Hollow rings with a tag (`auto-flip`,
  `flip`, `sync`): the labels were corrected at that moment.
- Faint red shading: the speech gate was active.
- The `HOLD` label in the phase readout means a `hold_in` / `hold_out` event.

**Keys:** `SPACE` (sync, press as you start an inhale) and `F` (flip
inhale/exhale) work here too, as in the mandala.

---

## Signal Pipeline

This is the pipeline of the `energy` detector (`--detector energy`)
([detectors/energy.py](detectors/energy.py)). Other detectors can be
substituted; see "Detectors" below.

```
Microphone (16000 Hz, mono, float32, 256-sample chunks)
    │
    ▼
Bandpass Filter  (4th-order Butterworth, 80–800 Hz)
    │  Isolates breath frequencies, attenuates low rumble and high hiss
    ▼
Rolling RMS  (200 ms window = 3200 samples)
    │  Stable amplitude envelope per chunk
    ▼
Hann Smoothing  (500 ms weighted moving average)
    │  Slow breath curve — rises on exhale, falls on inhale
    ▼
Speech Gate  (raw RMS derivative threshold)
    │  Suppresses events during speech transients (800 ms holdoff)
    ▼
Breath-Sound Onset Detector  (adaptive noise floor + hysteresis)
    │  A phase advances only when NEW breath sound starts; silence = pause/hold
    ▼
Events  →  stdout JSON  +  CSV  +  OSC  +  WebSocket
```

**How phases are detected:**
Each breath phase (inhale or exhale) is a burst of breath sound in the
80–800 Hz band; the gaps between them are near-silence. The detector tracks an
adaptive noise floor and treats the envelope as *sound* when it rises above
`ON_RATIO × floor` and as *silence* when it falls below `OFF_RATIO × floor`.

- New sound starting → the next phase begins (inhale ↔ exhale alternate).
- Sound fading to silence → the current phase is **kept**. Nothing advances
  until you actually breathe again, so holding your breath holds the phase.
- Silence longer than `HOLD_MIN_S` → a `hold_in` (lungs full, after an inhale)
  or `hold_out` (lungs empty, after an exhale) event.
- Inhale flowing straight into exhale with no silence → detected by a clear
  dip-and-rebound in the envelope (`DIP_RATIO`, `REBOUND_RATIO`).

### Keeping inhale / exhale the right way round

Phases alternate, so a single wrong start (or one missed quiet inhale) would
leave every label backwards. Three things keep them correct:

1. **SPACE sync** — press SPACE as you *start* an inhale (in the terminal, or
   with `mandala.html` focused). If a sound began within `SYNC_ONSET_S`, that
   sound is the inhale; otherwise the next sound is. `F` flips the labels outright.
2. **Learning** — after a sync, the next `LEARN_PHASES` phases are used to learn
   how *your* inhales and exhales differ on *this* mic (loudness and spectral
   centroid / pitch). It prints e.g. `learn: exhale 2.10x as loud, centroid -800 Hz`.
   If they are indistinguishable, auto-correct is turned off.
3. **Auto-correct** — every inhale is compared with its neighbouring exhale. If
   `FLIP_MIN_WRONG` of the last `FLIP_WINDOW` pairs look inverted, the labels
   flip and the current phase is re-announced with the right name. Before any
   sync it assumes the exhale is louder (true for most desk mics).

Tip: sync once at the start of a session. If your mic picks up inhales louder
than exhales (unusual), syncing is required, otherwise auto-correct will keep
the labels backwards. A wrong SPACE press is learned too, so just press it
again on a real inhale.

If your mic cannot hear inhales at all, only exhales make sound and no
labelling can work; move the mic closer or lower `ON_RATIO`.

---

## Event Format

Every event is emitted as a single JSON line to stdout and written to
`breath_log.csv`. **Every field on an event describes the same thing: the
phase or hold the event is about.** A phase's start event cannot know its
duration yet, so it carries none; the duration arrives in a separate `_end`
event when the phase ends.

```json
{"event": "inhale",     "timestamp": 1774316602.228, "bpm_rolling": 14.36, "id": 7}
{"event": "inhale_end", "timestamp": 1774316603.830, "duration_s": 1.602, "amplitude": 0.000180, "bpm_rolling": 14.36, "id": 7}
{"event": "exhale",     "timestamp": 1774316604.277, "bpm_rolling": 14.36, "id": 8}
{"event": "exhale_end", "timestamp": 1774316606.326, "duration_s": 2.049, "amplitude": 0.003668, "bpm_rolling": 14.36, "id": 8}
{"event": "cycle_end",  "timestamp": 1774316607.879, "duration_s": 5.651, "amplitude": 0.003668, "bpm_rolling": 16.09, "id": 7}
```

| Event | Fires when | What its fields describe |
|---|---|---|
| `inhale` / `exhale` | a phase starts, or its label is corrected (see below) | the phase; no `duration_s` / `amplitude` |
| `inhale_end` / `exhale_end` | the breath sound ends, or the next phase begins without a pause | that phase: `duration_s` = sound length (from the estimated onset to the estimated end), `amplitude` = peak smoothed envelope |
| `hold_in` / `hold_out` | silence after an inhale / exhale lasts longer than `HOLD_MIN_S` | the hold; no `duration_s` yet |
| `hold_in_end` / `hold_out_end` | the next phase begins | that hold: `duration_s` (no `amplitude`) |
| `cycle_end` | just before each `inhale` that follows an `exhale` (a hold in between does not matter) | the cycle: `duration_s` = first inhale of the cycle to the next cycle's first inhale (holds included), `amplitude` = loudest peak in it. Two inhales in a row, with or without a hold between, belong to one cycle |

| Field | Description |
|---|---|
| `event` | one of the events above (plus `level`, see below — WebSocket/OSC only) |
| `timestamp` | Unix timestamp (seconds; seconds-from-file-start with `--wav`) |
| `duration_s`, `amplitude` | Only on `_end` and `cycle_end` events; absent (JSON) / blank (CSV) / 0.0 (OSC) on start events |
| `bpm_rolling` | Rolling average breath cycles per minute (from the start times of the last 10 cycles; a cycle starts at the first inhale after an exhale). Session-wide, not about the event's phase |
| `id` | Number identifying the phase or hold: its start event, its `_end` event(s) and any correction share it. `cycle_end` carries the `id` of the first inhale of the cycle |
| `corrected` | Only on label corrections: `"auto"`, `"manual"` or `"sync"` |

When the labels are flipped (auto-correct, `F`, or a SPACE sync that changes the
current phase), the current phase is re-sent as a start event with its corrected
name, the **same `id`**, and `"corrected": "auto" | "manual" | "sync"`. Events
without `corrected` mark a new phase starting. The CSV has a `corrected` column
too; OSC does not carry it. An automatic correction is announced just before
the phase's `_end`, so that `_end` already has the corrected name; a manual or
sync correction can come after the `_end` was sent, and the shared `id` shows
which phase it relabels.

A correction never delays a `cycle_end`, but it can leave one behind. An inhale
that follows an exhale sends its `cycle_end` immediately, using the label it has
at that moment. If that label is then corrected to an exhale, the `cycle_end`
already sent cannot be taken back, but `bpm_rolling` is corrected from that
event on, and the next real `cycle_end` is measured from the true cycle start
with the same `id` (so a consumer that sees one `id` twice should keep the
later one). If instead a correction turns a phase into an inhale that follows
an exhale, its `cycle_end` is sent at the correction, just before the corrected
`inhale` event.

If the sound of a phase stops and restarts within the minimum breath length
(`MIN_BREATH_DURATION_S`), it is still the same phase: a second `_end` with the
same `id` follows and replaces the first.

The previous format (stats on the *next* start event) and how to adapt a consumer
are described in [EVENT_CHANGES.md](EVENT_CHANGES.md).

---

## Live Level Stream

Alongside the discrete events, `breath.py` streams the continuous breath level
at `LEVEL_HZ` (default 20 Hz) over WebSocket and OSC. It is **not** written to
stdout or the CSV (too frequent).

On WebSocket the level stream is **opt-in**: a client receives it only after
sending `{"subscribe": "level"}` (both `mandala.html` and `breathcurve.html` do
this on connect). Clients that don't subscribe get the discrete events only.

```json
{"event": "level", "timestamp": 1774316602.25, "level": 0.82,
 "amplitude": 0.0031, "on_thr": 0.0009, "off_thr": 0.00058,
 "active": true, "phase": "inhale", "held": false, "speech": false}
```

| Field | Description |
|---|---|
| `level` | 0 = silence, ~1 = a typical peak *for the current phase* (inhales and exhales are each scaled to their own typical loudness, so quiet inhales still reach ~1). Clamped to 0–2 |
| `amplitude` | The detector's own envelope value, un-normalised, in the detector's units (the field `breathcurve.html` plots) |
| `on_thr` / `off_thr` | Current detector thresholds (noise floor × `ON_RATIO` / `OFF_RATIO`): envelope above `on_thr` starts breath sound, below `off_thr` ends it |
| `active` | Breath sound present right now |
| `phase` | Current phase: `inhale`, `exhale`, or `null` before the first breath |
| `held` | A hold has been detected |
| `speech` | Speech gate active |

OSC address `/breath/level` with `[level, amplitude, active, phase, held]` (the second value was `raw` in earlier versions; it is the same number for the energy detector).

This is the signal to use for continuous mappings, e.g. StreamDiffusion
IPAdapter scale or guidance following the breath in real time.

`mandala.html` uses it to drive its motion: the mandala moves faster with
louder breath, stops the moment the sound stops, and keeps easing toward full
in/out on long breaths (`FILL_AT_EXPECTED`, `SPEED_*` constants in its script).

`breathcurve.html` plots the last 30 s of `amplitude` on a dB scale, coloured by
the detected phase (amber inhale, green exhale, grey during silence), with the
on/off thresholds as dashed lines, dots at each phase start, and labelled rings
where the labels were corrected. SPACE / F work there too.

---

## OSC Output

When run with `--osc`, events are sent to `127.0.0.1:9000` on address
`/breath/event` with the payload:

```
[event_string, timestamp, duration_s, amplitude, bpm_rolling, id]
```

The arguments are always these six. For events where `duration_s` or
`amplitude` do not apply (start events, and `amplitude` on hold ends) they are
`0.0`. `id` ties a phase's start, end and corrections together (ids start at 1;
0 means none), so a correction can be recognised as a start event whose `id` has
been seen before. `corrected` is not sent over OSC.

To change the host or port, edit these constants at the top of `breath.py`:

```python
OSC_HOST = "127.0.0.1"
OSC_PORT = 9000
```

OSC is the recommended output for integration with creative tools (TouchDesigner,
Max/MSP, Ableton, Unity, Unreal, StreamDiffusion pipelines) as it is stable,
UDP-based, and universally supported.

---

## Pacer

A pacer is a guide rhythm for the person to breathe along with. `breath.py`
broadcasts its steps so visualizers can show them, scores how well the detected
breath follows it, and can optionally use it as the detector's inhale/exhale
prior. Design notes: [PACER_DESIGN.md](PACER_DESIGN.md).

**It is off unless turned on**, and while it is off `breath.py` behaves exactly
as it does without it (no pacer messages, no `pacer_log.csv`).

```bash
python breath.py --pacer-list                 # list the sequences
python breath.py --ws --pacer a52             # start with A52 running
python breath.py --ws --pacer box --detector band --no-pacer-prior   # band ignores the pacer
python breath.py --wav rec.wav --pacer a52 --cmd 60:pacer=box --cmd 90:pacer_stop   # offline
```

| Control | Effect |
|---|---|
| `--pacer ID` | Start with sequence `ID` running |
| **P** key | Toggle on/off. On = the last sequence used, else `--pacer`'s, else the first in the file |
| `{"cmd": "pacer", "sequence": "box"}` | (WebSocket) start a sequence, or switch to it |
| `{"cmd": "pacer_stop"}` / `{"cmd": "pacer_toggle"}` | (WebSocket) stop / toggle |
| `--pacer-file FILE` | Use another sequences file |
| `--no-pacer-prior` | By default, while a pacer runs, detectors that support a prior (currently `band`) take the pacer's label at each sound's onset instead of alternation's. This turns that off. `energy` never uses it |

The pacer starts immediately, at step 0, when it is turned on. Switching
sequence stops the old one (`pacer_stop` with `"reason": "switch"`), clears
the match history and starts the new one.

### Sequences

All sequences are in [pacer/sequences.json](pacer/sequences.json). To add one,
add an entry; `id` is how it is chosen and steps are `inhale`, `exhale`,
`hold_in` or `hold_out` with a length in seconds:

```json
{"id": "a52", "name": "A52", "description": "5 s inhale, 5 s exhale, 2 s hold out",
 "steps": [{"state": "inhale", "s": 5}, {"state": "exhale", "s": 5},
           {"state": "hold_out", "s": 2}]}
```

The file is checked when it is loaded (unique ids, valid states, lengths > 0,
at least one inhale or exhale), and errors name the sequence.

### Pacer messages

Sent to stdout, WebSocket (all clients, no subscription needed), OSC, and
`pacer_log.csv` (not `breath_log.csv`). Timestamps are on the same clock as
the breath events.

```json
{"event": "pacer_start", "timestamp": 0.0, "sequence": "a52", "name": "A52", "description": "...",
 "steps": [{"state": "inhale", "s": 5.0}, ...], "cycle_s": 12.0, "prior": false}
{"event": "pacer", "timestamp": 5.0, "state": "exhale", "duration_s": 5.0, "step": 1, "cycle": 0, "sequence": "a52"}
{"event": "pacer_match", "timestamp": 14.0, "sequence": "a52", "cycle": 0, "agreement": 0.92,
 "agreement_last": 0.92, "lag_s": 0.35, "cycles": 1, "pacer_bpm": 5.0, "prior": false}
{"event": "pacer_stop", "timestamp": 50.0, "sequence": "a52", "reason": "stop"}
```

| Message | When | Notes |
|---|---|---|
| `pacer_start` | pacer turned on or switched to | the whole sequence, so a client can draw it ahead |
| `pacer` | each step starts | `duration_s` lets a client animate the step itself |
| `pacer_match` | `settle_s` (2 s) after each pacer cycle ends | see below |
| `pacer_stop` | pacer turned off (`"reason": "stop"`) or switched (`"switch"`) | |

`pacer_match` fields:

| Field | Meaning |
|---|---|
| `agreement` | 0–1, share of time the detected state (inhale / exhale / hold_in / hold_out) equals the pacer's, over the last 10 pacer cycles, weighted 0.8^age toward recent cycles. For 0.5 s after each pacer step change the previous step also counts (reaction time). Silence too short to be a hold never matches. Until 10 cycles have been scored, the missing older cycles count as perfect (1.0), so the first cycles, while the user is still finding the rhythm, don't set the score on their own |
| `agreement_last` | the newest cycle on its own |
| `lag_s` | mean (detected start − pacer start) of inhale/exhale steps, same weighting; `null` if none could be paired |
| `cycle`, `cycles` | the newest scored cycle; how many cycles the window holds |
| `pacer_bpm` | the pacer's rate, to compare with `bpm_rolling` |
| `prior` | the detector was following the pacer (the default for `band`), which pushes `agreement` up |

The score uses the detector's *corrected* timeline (the same one the evaluator
scores), so flips and holds confirmed after the fact are counted, and each
`pacer_match` re-scores the whole window.

OSC: `/breath/pacer [state, timestamp, duration_s, step, cycle]`,
`/breath/pacer/start [sequence, timestamp, cycle_s]`,
`/breath/pacer/stop [sequence, timestamp, reason]`,
`/breath/pacer/match [agreement, agreement_last, lag_s, cycle]` (unknown values as 0.0).

---

## Tuning Constants

The energy detector's tuning values are fields of `EnergyParams` at the top of
[detectors/energy.py](detectors/energy.py). Edit the defaults there, or
override any of them for one run without editing code:

```
python breath.py --detector energy --param on_ratio=2.0 --param hold_min_s=1.0
```

The list below shows them in upper case for readability; in the code and in
`--param` they are lower case (`ON_RATIO` is `on_ratio`). The output settings
(`CSV_PATH`, `OSC_HOST`, `OSC_PORT`, `WS_PORT`, `METER_HZ`, `MAX_BACKLOG_S`) are
at the top of `breath.py`.

```python
SAMPLE_RATE            = 16000   # Hz — mic sample rate
CHUNK_SIZE             = 256     # samples per callback (~16 ms)
BANDPASS_LOW           = 80      # Hz — filter low cut
BANDPASS_HIGH          = 800     # Hz — filter high cut
ENVELOPE_WINDOW_MS     = 200     # ms — rolling RMS window
SMOOTH_WINDOW_MS       = 500     # ms — Hann smoothing window
SPEECH_GATE_ENABLED    = False   # speech gate on/off (off by default)
SPEECH_GATE_THRESHOLD  = 0.12655 # dRMS/dt — raise if breath triggers gate
SPEECH_GATE_HOLDOFF_MS = 800     # ms — suppress after speech transient
MIN_BREATH_DURATION_S  = 1.0     # s  — min time between two phase onsets
STARTUP_MUTE_S         = 2.5     # s  — ignore events during mic settling
ON_RATIO               = 2.5     # × noise floor — above = breath sound
OFF_RATIO              = 1.6     # × noise floor — below = silence
ONSET_CONFIRM_MS       = 150     # ms — sound must last this long to start a phase
OFFSET_CONFIRM_MS      = 250     # ms — silence must last this long to end it
HOLD_MIN_S             = 1.5     # s  — silence longer than this → hold_in/hold_out
DIP_RATIO              = 0.55    # continuous breath: dip below peak × this …
REBOUND_RATIO          = 1.5     # … then rise by this factor = new phase
FLOOR_DOUBLE_S         = 15.0    # s  — how fast the noise floor may creep up
FLOOR_MIN              = 1e-7    # lower clamp on the noise floor
SYNC_ONSET_S           = 1.0     # s  — SPACE this soon after a sound starts labels it inhale
LEARN_PHASES           = 6       # phases learned after a SPACE sync
AUTO_FLIP              = True    # auto-correct inverted inhale/exhale labels
FLIP_WINDOW            = 5       # recent inhale/exhale pairs checked …
FLIP_MIN_WRONG         = 4       # … this many inverted → flip
VOTE_MARGIN            = 0.5     # min difference for a pair to count
METER_SCALE            = 0.005   # envelope value = full ASCII bar
OSC_HOST               = "127.0.0.1"
OSC_PORT               = 9000
WS_PORT                = 8765
```

**Common tuning scenarios:**

| Problem | Fix |
|---|---|
| Speech triggers gate, events suppressed | Lower `SPEECH_GATE_THRESHOLD` |
| Breathing triggers gate, no events emit | Raise `SPEECH_GATE_THRESHOLD` |
| Quiet breaths (often inhales) are missed | Lower `ON_RATIO` (e.g. 2.0) |
| Room noise / sniffs trigger phases | Raise `ON_RATIO` (e.g. 3.5) |
| Inhale→exhale without a pause not split | Raise `DIP_RATIO` (e.g. 0.7) |
| One breath split into two phases | Lower `DIP_RATIO` or raise `MIN_BREATH_DURATION_S` |
| Normal pauses reported as holds | Raise `HOLD_MIN_S` |
| Inhale / exhale backwards | Press SPACE as you start an inhale (or `F` to flip) |
| Freezes, then a burst of catch-up events | Console was blocked (QuickEdit selection). Now disabled automatically; any stall prints `processing stalled — skipped Xs` and skips stale audio (`MAX_BACKLOG_S`) |
| Labels flip back and forth on their own | Raise `FLIP_MIN_WRONG` / `VOTE_MARGIN`, or set `AUTO_FLIP = False` |
| ASCII bar always empty | Lower `METER_SCALE` |
| ASCII bar always full | Raise `METER_SCALE` |

**Speech gate on/off:** The speech gate is optional and **disabled by default**
(`speech_gate_enabled = False` in `EnergyParams`). While disabled, speech is
never flagged or suppressed, and the threshold and holdoff settings have no
effect. Enable it with `--detector energy --param speech_gate_enabled=true` or by setting the
field in `EnergyParams`.

**Calibration:** Run `python breath.py --calibrate` to record 10 seconds of
ambient silence and get a recommended `SPEECH_GATE_THRESHOLD` for your
environment. Only useful if there is consistent background noise — in a
quiet room the result will be near zero and the default should be kept.
Set the recommended value as `speech_gate_threshold` in `EnergyParams`, or
pass it with `--detector energy --param speech_gate_threshold=...`. Calibration is specific to
the energy detector.

---

## Keyboard

SPACE and F work with the `energy` detector only, not the default `band`.

| Key | Action |
|---|---|
| SPACE | Sync: "I'm starting an inhale now" — fixes labels and learns your breath |
| F | Flip inhale/exhale immediately |
| P | Pacer on/off (terminal and `wave.html`; any client can send `{"cmd": "pacer_toggle"}`) |
| Ctrl-C | Stop |

Keys work in the terminal running `breath.py` and in `mandala.html` / `breathcurve.html` (sent via
WebSocket as `{"cmd": "inhale"}` / `{"cmd": "flip"}` — any WebSocket client,
e.g. the StreamDiffusion frontend, can send these too).

---

## ASCII Live Meter

While running, a live meter is printed to stderr (does not appear in JSON
stdout or CSV):

```
[████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] 0.00109  ← EXHALE
[░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] 0.00012  [SPEECH]
```

- Bar width = smoothed breath envelope level (tune with `METER_SCALE`)
- `[SPEECH]` = speech gate is active, events suppressed
- Current state: `INHALE` / `EXHALE` (sound present), `… (pause)` (short
  silence, phase kept), `HOLD (full)` / `HOLD (empty)` (breath held)

To see only the JSON events without the meter, redirect stderr:
```bash
python breath.py 2>nul        # Windows
python breath.py 2>/dev/null  # Unix
```

---

## Detectors

The code is split so different breath-detection techniques can be swapped in
and compared. A detector turns audio chunks into *assertions* ("from time X
the state is inhale / exhale / hold_in / hold_out / none"); a shared layer
([derive.py](derive.py)) turns those into the events and level messages
described above. That layer is the same for every detector, so the browser
pages and outputs do not change.

Registered detectors (`--detector NAME`):

| Name | What it is |
|---|---|
| `energy` | Adaptive-threshold energy detector (the pipeline above) |
| `band` | The default. Low-latency two-band detector: 10 ms frames, low/high band energy in dB above a noise floor, inhale vs exhale named from the spectrum (alternation is only a soft prior), so double inhales, double exhales and fast breathing work. Onsets are announced after about 30 ms. Every latency / false-start setting is a parameter; see [BAND_DETECTOR_DESIGN.md](BAND_DETECTOR_DESIGN.md) |
| `threshold` | A trivial fixed-level baseline and template; exhales only |

`band` does not support the SPACE / `F` keys yet (it names phases from the
spectrum). To use those keys, run `python breath.py --detector energy`.

To write your own, see [detectors/README.md](detectors/README.md). The design
and the definitions behind it are in [DESIGN_SPEC.md](DESIGN_SPEC.md).

### Comparing detectors on annotated recordings

Recordings are replayed through each detector in the same 16 ms chunks used
live, so the detector never sees audio that has not arrived yet, and scored
against hand-made labels. Labels are a tab-separated text file, one segment per
line: `start  end  label` (seconds), where label is `inhale`, `exhale`,
`hold_in`, `hold_out` or `ignore` (a region to leave out of scoring).

```bash
# Replay a recording through one or more detectors and score them
python evaluation/evaluate.py --audio rec.m4a --labels rec.labels.txt \
    --detector energy --detector threshold

# Try a different parameter value
python evaluation/evaluate.py --audio rec.m4a --labels rec.labels.txt --param hold_min_s=1.0
```

Each detector is scored for `inhale`, `exhale`, `hold_in` and `hold_out`
separately and combined, at frame level and segment level, on two timelines:
*strict realtime* (what it was reporting at each moment, so late recognition
counts against it) and *corrected* (its final belief after all revisions).
`--param` and `--param-file` apply to every detector and setting; naming a
parameter that a detector does not have is an error. Hold recognition latency
is reported separately. The start of each recording is
left out for the detector's warm-up time (`band` 0.2 s, `energy` 2.5 s,
`threshold` none), as are `ignore` regions in the labels. `--exclude-start
SECONDS` sets one start time for every detector instead, for example to compare
detectors over exactly the same audio. Run logs
are saved in `data/logs/` (git-ignored) and can be rescored with
`evaluation/score.py`. `evaluate.py` also saves each printed report to
`data/results/<recording>.<detector>.txt` (plus a `.comparison.txt` file when
comparing detectors); `--results-dir` changes the folder.

### Sweeping parameters (latency vs. false starts)

`evaluation/sweep.py` runs a detector over a grid of parameter values on all the
labelled recordings in `data/recordings/` and prints one table per group of
recordings, so you can choose the compromise yourself (it does not pick a winner):

```bash
python evaluation/sweep.py --detector band \
    --grid onset_confirm_frames=1,3,8 --grid on_db=6,8,10
```

Columns are segment F1 (strict and corrected timelines), false starts (`FP`,
`spur`, `spur/min`), recognition latency per phase (`lat in` / `lat ex`),
label corrections per 100 phases (`flip/100`) and hold scores. The headline
table pools `--primary` recordings (default `set1_fm,set1_mm,set1_sm`); every
other recording gets its own table. The excluded start is the same as in
`evaluate.py`.
Its tables and detailed reports are produced by the same code as `evaluate.py`'s,
and it saves them to `data/results/sweep.<detector>[.<grid keys>].txt`.
 also prints each primary recording, `--json FILE` saves
everything. Run logs go to `data/logs/sweep/`.

### Making labels (labeling tool)

A small browser-based tool records a clip while you mark each phase with held
keys, then lets you fine-tune the segments on a waveform. Run it from this
folder; it opens a page on `http://127.0.0.1:8770/`.

```bash
# Record a new clip (saved to data/recordings/session1.wav), then edit
python labeling/server.py --record session1

# Edit the labels of an existing recording (any format load_audio reads)
python labeling/server.py --audio data/recordings/session1.wav
```

While recording, hold **I** for as long as you inhale and **E** for as long as
you exhale. While recording, the page shows the scrolling waveform (so you can
see the microphone is working, at a fixed "live gain" you can change), a
running clock, and the keys you are holding. Press Stop and the editor opens with draft labels, which you then
correct by eye. People react late, so you can set a "reaction lag" before
pressing Stop to move both edges of every segment earlier by that much; the
default is 0 s (key times as pressed). In the editor the waveform is scaled to
fill most of its height, with some headroom, so quiet breathing is still easy
to see.

You only mark inhales and exhales. **Holds are inferred**: a silence of at
least the "hold ≥" length (default 0.5 s, editable in the toolbar) between two
phases becomes `hold_in` after an inhale or `hold_out` after an exhale, drawn
striped, and it follows your edits. A gap that overlaps an `ignore` region is
not a hold. **Everything before the first and after the last inhale/exhale is
marked `ignore` automatically** (also striped), since nothing there was
labelled; if you move the first or last phase, that ignored stretch moves with
it. You can still add your own `ignore` regions anywhere.

In the editor: drag in empty space to add a segment (the label is the one
picked in the toolbar), drag an edge or the body to adjust, **Delete** removes,
**S** splits at the playhead, **M** merges with the next segment, **I** / **E**
/ **X** (inhale / exhale / ignore) relabel the selection, **Space** plays, and
Ctrl+Z / Ctrl+Y undo and redo. Phases can't overlap; `ignore` may.
**Save** (Ctrl+S) writes `<recording>.labels.txt` next to the audio, holds
included, after checking it with the same validator the evaluation uses. Design
notes are in [labeling/DESIGN.md](labeling/DESIGN.md).

## Tests

From the repository root, with the project's Python environment:

```bash
python -m unittest discover -s breath/tests -v    # unit + detector contract tests
python breath/tests/run_golden.py check           # detector output unchanged?
```

`run_golden.py` compares detector output with saved reference files, to catch
accidental behaviour changes: `energy` on three recordings, and `band` (the
cases ending in `_band`) on the synthetic clip and `set1_fm`, `set1_mm`,
`set1_sm`. The cases are listed in `tests/manifest.json`. The `band` cases use
the current default parameters, so changing a default can fail them. After an
intended change, re-save a reference with `run_golden.py record --case NAME`
(without `--case`, all are re-saved). Live-microphone behaviour can only be
checked by running it.

---

## Planned Extensions

The speech gate in breath.py already detects the boundary between breath and
speech. A natural extension of this system is:

1. **Speech detection layer** — when the speech gate fires, capture the audio
   chunk and route it to a speech-to-text engine (Whisper local recommended
   for offline/gallery use)

2. **Semantic interpretation** — pipe STT output through a local LLM
   (e.g. Ollama) to transform speech into prompt changes or parameter shifts
   rather than literal transcription

3. **StreamDiffusion / SD integration** — current architecture maps cleanly:
   - `amplitude` + `bpm_rolling` → continuous SD parameters (e.g. ipadapter
     strength, denoising, guidance scale)
   - `inhale` / `exhale` events → discrete triggers (e.g. prompt transitions,
     source image swap on cycle_end)
   - Detected speech → Whisper → LLM → prompt rewrite

4. **Gallery / installation mode** — the full signal chain becomes:
   ```
   viewer breathes near mic  →  image breathes (subtle, continuous)
   viewer speaks             →  image shifts meaning (intentional, semantic)
   ```
   Rewards proximity and intentionality without requiring any UI interaction.

---

## File Structure

```
breath.py          — entry point: audio in -> detector -> events/level out
detectors/         — swappable detectors (energy.py, band.py, example_threshold.py) + how-to README
core/model.py      — the data types detectors emit (assertions, frames)
derive.py          — turns detector output into events, BPM, cycle_end, level messages
sources.py         — audio file loading (WAV and ffmpeg formats), console helpers
annotations.py     — label file format: parser and validator (shared by evaluation and labeling)
sinks.py           — stdout / CSV / WebSocket / OSC outputs and the console meter
simulate.py        — simulated breath source (same outputs as breath.py, for testing visualizations)
pacer/             — breath pacer: sequences.json, the timeline, the match metric, on/off control
PACER_DESIGN.md    — design of the pacer, its messages, match metric and detector prior
evaluation/        — replay a recording through detectors and score them; sweep.py compares parameter values
labeling/          — browser tool to record with key marks and edit label files
tests/             — unit tests, golden-file check, synthetic test recording
DESIGN_SPEC.md     — design and metric definitions for the above
BAND_DETECTOR_DESIGN.md — design and plan for the low-latency two-band "band" detector and the sweep tool
mandala.html       — WebSocket-driven browser visualizer
breathcurve.html   — live scrolling plot of breath loudness and detected phases
environment.yml    — conda dependencies (choose the env name yourself)
breath_log.csv     — rolling event log (created on first run, in the working directory)
pacer_log.csv      — pacer messages (only created when the pacer is used)
README.md          — this file
```
