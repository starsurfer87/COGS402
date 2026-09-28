power# breath.py — Real-Time Breath Detection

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

Python 3.11 recommended. Install via conda or venv.

```
pip install sounddevice scipy numpy python-osc websockets
```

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

## Signal Pipeline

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
Slope / Peak-Trough Detector  (160 ms lookback window)
    │  Detects sustained direction changes; enforces inhale↔exhale alternation
    ▼
Events  →  stdout JSON  +  CSV  +  OSC  +  WebSocket
```

**Why exhale = rising envelope:**
Exhaled air creates more turbulent sound energy in the 80–800 Hz range than
inhalation. So the envelope peak = exhale, trough = inhale. The detector
reflects this: slope turns positive after a trough → inhale starting; slope
turns negative after a peak → exhale starting.

---

## Event Format

Every event is emitted as a single JSON line to stdout and written to
`breath_log.csv`:

```json
{"event": "inhale",    "timestamp": 1774316602.228, "duration_s": 1.602, "amplitude": 0.000180, "bpm_rolling": 14.36}
{"event": "exhale",    "timestamp": 1774316604.277, "duration_s": 2.049, "amplitude": 0.003668, "bpm_rolling": 14.36}
{"event": "cycle_end", "timestamp": 1774316605.879, "duration_s": 3.651, "amplitude": 0.000180, "bpm_rolling": 16.09}
```

| Field | Description |
|---|---|
| `event` | `inhale`, `exhale`, or `cycle_end` |
| `timestamp` | Unix timestamp (seconds) |
| `duration_s` | Duration of the just-completed phase |
| `amplitude` | Smoothed envelope value at the phase transition |
| `bpm_rolling` | Rolling average breaths per minute (from last 10 inhales) |

`cycle_end` fires just before each `inhale` after a complete inhale→exhale
cycle. Its `duration_s` is the full cycle duration.

---

## OSC Output

When run with `--osc`, events are sent to `127.0.0.1:9000` on address
`/breath/event` with the payload:

```
[event_string, timestamp, duration_s, amplitude, bpm_rolling]
```

To change the host or port, edit these constants at the top of `breath.py`:

```python
OSC_HOST = "127.0.0.1"
OSC_PORT = 9000
```

OSC is the recommended output for integration with creative tools (TouchDesigner,
Max/MSP, Ableton, Unity, Unreal, StreamDiffusion pipelines) as it is stable,
UDP-based, and universally supported.

---

## Tuning Constants

All tuning values are at the top of `breath.py` inside the marked block.
Edit these to adapt to your microphone, room, and use case.

```python
SAMPLE_RATE            = 16000   # Hz — mic sample rate
CHUNK_SIZE             = 256     # samples per callback (~16 ms)
BANDPASS_LOW           = 80      # Hz — filter low cut
BANDPASS_HIGH          = 800     # Hz — filter high cut
ENVELOPE_WINDOW_MS     = 200     # ms — rolling RMS window
SMOOTH_WINDOW_MS       = 500     # ms — Hann smoothing window
SPEECH_GATE_THRESHOLD  = 0.02    # dRMS/dt — raise if breath triggers gate
SPEECH_GATE_HOLDOFF_MS = 800     # ms — suppress after speech transient
MIN_BREATH_DURATION_S  = 1.5     # s  — ignore phase flips shorter than this
SLOPE_LOOKBACK_CHUNKS  = 10      # chunks (~160 ms) — slope comparison window
MAX_PHASE_S            = 12.0    # s  — reset if stuck in one phase this long
STARTUP_MUTE_S         = 2.5     # s  — ignore events during mic settling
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
| Too many events per breath | Raise `MIN_BREATH_DURATION_S` |
| Events fire too slowly / miss breaths | Lower `MIN_BREATH_DURATION_S` |
| ASCII bar always empty | Lower `METER_SCALE` |
| ASCII bar always full | Raise `METER_SCALE` |
| Stuck in one phase (only inhales/exhales) | Lower `MAX_PHASE_S` |

**Calibration:** Run `python breath.py --calibrate` to record 10 seconds of
ambient silence and get a recommended `SPEECH_GATE_THRESHOLD` for your
environment. Only useful if there is consistent background noise — in a
quiet room the result will be near zero and the default (0.02–0.08) should
be used instead.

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
- `← INHALE` / `← EXHALE` = event just fired

To see only the JSON events without the meter, redirect stderr:
```bash
python breath.py 2>nul        # Windows
python breath.py 2>/dev/null  # Unix
```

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
breath.py        — main detection script
mandala.html     — WebSocket-driven browser visualizer
breath_log.csv   — rolling event log (created on first run)
README.md        — this file
```
