# Breath Tool: Fixes, Tuning and Ideas for Stress Relief / iVizDiff

Summary of the October 2026 work on `breath.py` and `mandala.html`, the
parameters you can tweak, and design ideas for using breath in stress-relief
work and in iVizLab / iVizDiff. Prepared for lab discussion.

---

## 1. What the tool does now

`breath.py` listens to a microphone and follows the person's real breathing. It sends:

- **Events:** `inhale`, `exhale`, `cycle_end`, `hold_in` (lungs full), `hold_out` (lungs empty).
  - Sent to stdout (JSON), `breath_log.csv`, WebSocket (`ws://localhost:8765`) and OSC (`/breath/event`).
- **A live level stream (20 Hz):** `level`, `amplitude`, `active`, `phase`, `held`, `speech`.
  - Sent over WebSocket (`"event": "level"`) and OSC (`/breath/level`).
  - Not written to stdout or the CSV, because it is too frequent.

`mandala.html` is a browser visualiser that moves with the breath in real time.

```bash
python breath.py --ws            # live mic + WebSocket (for mandala / iVizDiff)
python breath.py --osc --ws      # also OSC on 127.0.0.1:9000
python breath.py --wav file.wav  # run the detector offline on a recording (testing / tuning)
python breath.py --calibrate     # suggest a speech-gate threshold for the room
```

**Keys** (in the terminal, or with `mandala.html` focused):

| Key | Action |
|---|---|
| SPACE | Sync: press as you **start an inhale**. Fixes the labels and learns your breath |
| F | Flip inhale/exhale immediately |
| Ctrl-C | Stop |

Any WebSocket client (e.g. the iVizDiff frontend) can send `{"cmd": "inhale"}`
or `{"cmd": "flip"}` to do the same.

---

## 2. Fixes

| # | Problem | Cause | Fix |
|---|---|---|---|
| 1 | **Didn't follow real breathing.** After inhaling and holding, it jumped to "exhale" anyway | Every change in loudness direction counted as a phase change, so the fading tail of an inhale (and even room-noise wiggles) became an "exhale" | New detector: tracks the room's noise level and uses separate on/off thresholds. A phase starts only when **new breath sound** starts; fading to silence keeps the current phase |
| 2 | **No idea of breath holds** | – | New `hold_in` / `hold_out` events after 1.5 s of silence. The phase is held until you actually breathe again |
| 3 | **Inhale/exhale labels could be backwards, and stayed that way** | Labels simply alternate, so a wrong start (or one missed quiet inhale) inverted everything after it | (a) **SPACE sync**. (b) **Learning:** after a sync it learns how *your* inhales and exhales differ on *this* mic (loudness and tone/pitch). (c) **Auto-correct:** if 4 of the last 5 inhale/exhale pairs look inverted, it flips back. Tested: recovers about 10 s after a missed breath |
| 4 | **Mandala hit its limit mid-breath**, while you were still breathing | It animated over a *predicted* duration (your last breath), then stopped | Mandala now eases toward full in/out without ever reaching it, so long breaths keep moving. Each phase starts from wherever it currently is (no jumps), and it freezes on holds |
| 5 | **Mandala didn't respond to the actual breath sound** | It only knew when a phase *started* | New 20 Hz `level` stream. The mandala moves faster with more breath sound and stops the moment sound stops. Inhales and exhales are each scaled to their own typical loudness, so quiet inhales still drive it |
| 6 | **Froze, then a burst of "catch-up" events** | Clicking the Windows console starts a text selection (QuickEdit), which blocks all console output and froze the loop while the mic kept buffering | QuickEdit is disabled while running. Timing now follows the audio itself, not the wall clock. A stall of more than 0.5 s skips stale audio and prints `processing stalled — skipped Xs`. WebSocket sends moved to their own background task. The meter redraws at 20 Hz |
| 7 | **ASCII meter always empty** | Fixed scale (0.005) was far above this mic's breath level (about 0.0001) | Meter scales itself to your own breath |
| 8 | **Hard to test or tune** | Only worked live | `--wav` mode runs the exact same detector on a recording |

### Changes to the event format (for anyone consuming the events)

- New event types: `hold_in`, `hold_out` (and `level` on WebSocket/OSC).
- `duration_s` = sound duration of the **just-completed** phase (holds excluded).
- `amplitude` = **peak** loudness of the just-completed phase.
- `cycle_end.duration_s` = full cycle time, including holds.
- After an auto- or manual flip, the current phase is re-sent with its corrected name.
- With `--wav`, timestamps are seconds from the start of the file.

---

## 3. Parameters you can tweak

All are at the top of `breath.py` (tuning block). Defaults are shown.

### Breath detection

| Parameter | Default | What it does / when to change it |
|---|---|---|
| `ON_RATIO` | 2.5 | Loudness, as a multiple of the noise level, that counts as breath sound. **Lower (2.0)** if quiet breaths (often inhales) are missed. **Raise (3.5)** if room noise or sniffs trigger phases |
| `OFF_RATIO` | 1.6 | Below this multiple = silence. Keep it below `ON_RATIO` |
| `ONSET_CONFIRM_MS` | 150 | Sound must last this long to start a phase. Raise to ignore clicks |
| `OFFSET_CONFIRM_MS` | 250 | Silence must last this long to end a phase |
| `HOLD_MIN_S` | 1.5 | Silence longer than this sends `hold_in` / `hold_out`. **Raise** if normal pauses are being reported as holds |
| `DIP_RATIO` | 0.55 | Inhale flowing straight into exhale: loudness must dip below peak × this … |
| `REBOUND_RATIO` | 1.5 | … and then rise by this factor to count as a new phase. **Raise `DIP_RATIO` (0.7)** if no-pause breaths aren't split; lower it if one breath gets split in two |
| `MIN_BREATH_DURATION_S` | 1.0 | Minimum time between two phase starts |
| `FLOOR_DOUBLE_S` | 15.0 | How fast the noise-level estimate may rise (lets it adapt if a fan switches on) |
| `STARTUP_MUTE_S` | 2.5 | Ignore everything while the mic settles |
| `SPEECH_GATE_THRESHOLD` | 0.02 | Suppresses detection during speech. Use `--calibrate` |

### Inhale/exhale labelling

| Parameter | Default | What it does |
|---|---|---|
| `SYNC_ONSET_S` | 1.0 | SPACE within this long after a sound starts labels *that* sound as the inhale; otherwise the *next* sound is |
| `LEARN_PHASES` | 6 | Breath phases used to learn your inhale-vs-exhale difference after a sync |
| `AUTO_FLIP` | True | Turn auto-correct off if it ever fights you |
| `FLIP_WINDOW` / `FLIP_MIN_WRONG` | 5 / 4 | Out of the last 5 inhale/exhale pairs, 4 must look inverted before it flips. Raise for less eager flipping |
| `VOTE_MARGIN` | 0.5 | How different a pair must be to count (about 14% louder before learning) |

### Streaming and robustness

| Parameter | Default | What it does |
|---|---|---|
| `LEVEL_HZ` | 20 | Rate of the live `level` stream |
| `LEVEL_PEAK_ALPHA` | 0.3 | How fast the "typical breath peak" (level = 1.0) adapts |
| `MAX_BACKLOG_S` | 0.5 | If processing falls this far behind, stale audio is skipped |
| `METER_HZ` | 20 | Console meter redraw rate |
| `WS_PORT`, `OSC_HOST`, `OSC_PORT` | 8765, 127.0.0.1, 9000 | Network outputs |

### Mandala (`mandala.html`, top of the script)

| Parameter | Default | What it does |
|---|---|---|
| `FILL_AT_EXPECTED` | 0.75 | Share of the range covered by a usual-length breath. Higher = bigger motion, less room for long breaths (at 0.75, a 2× breath reaches 86%, 4× reaches 92%) |
| `SPEED_MIN` / `SPEED_GAIN` / `SPEED_MAX` | 0.25 / 0.9 / 1.8 | How live breath loudness sets animation speed |

### Common problems

| Symptom | Try |
|---|---|
| Quiet breaths missed | Lower `ON_RATIO`, move the mic closer |
| Room noise triggers breaths | Raise `ON_RATIO`, run `--calibrate` |
| Inhale/exhale backwards | SPACE as you start an inhale, or F |
| Labels flip on their own | Raise `FLIP_MIN_WRONG` / `VOTE_MARGIN`, or `AUTO_FLIP = False` |
| Normal pauses reported as holds | Raise `HOLD_MIN_S` |
| `processing stalled — skipped …` messages | Something is blocking the computer; report it with the log |
| Mic can't hear inhales at all | No labelling can work; use a closer (lapel/headset) mic |

---

## 4. Using breath for stress relief

### Why breath, beyond loudness

We already have a mic-loudness sensor. What breath adds is **pattern**: which
phase you're in, holds, rate, how long the exhale is compared with the inhale,
and how regular the rhythm is. Those patterns are what calming breathing
practices are built on.

| Practice | What it is | Measurable? |
|---|---|---|
| **Slow ("resonance") breathing** | About 6 breaths/min (about 5 s in, 5 s out). The basis of heart-rate-variability (HRV) biofeedback; well studied | Yes: `bpm_rolling` |
| **Longer exhale** | E.g. 4 s in, 6–8 s out. The exhale is the calming part | Yes: exhale ÷ inhale duration |
| **Cyclic sighing** | Two inhales + long slow exhale (2023 Stanford study: improved mood more than mindfulness alone) | Partly |
| **Box breathing** | 4 in / 4 hold / 4 out / 4 hold | Yes: hold events and lengths |
| **Even rhythm** | Similar breath lengths | Yes: how much breath lengths vary |

*(Design inspiration, not clinical claims. Slow breathing and a longer exhale are the most solid findings.)*

### Heart-rate variability (HeartMath-style coherence)

- **The goal isn't a steadier heart rate, it's a more rhythmic one.** Heart rate naturally rises on the inhale and falls on the exhale; the exhale slowing is vagal (parasympathetic).
- **Coherence:** at about 6 breaths/min, breathing and heart rhythm line up. Heart rate then rises and falls in a large, smooth wave about every 10 s (about 0.1 Hz).
- **Measuring it** (roughly): over about 64 s of beat-to-beat intervals, compare how strong that main slow wave is with all other variation.
- **Three options:**
  1. **Breath only (works today):** score how close the breathing is to resonance breathing (rate, longer exhale, evenness). This is an *estimate* of coherence, not a measurement of it.
  2. **Add a heart sensor:** a Polar H10 chest strap (about US$90, Bluetooth, gives beat-to-beat intervals, readable from Python with `bleak`) to compute real coherence. Unknown whether HeartMath's own sensors allow third-party access.
  3. **Breath + heart together:** since `breath.py` knows each inhale/exhale, we could measure each breath's heart-rate swing directly. This combination is unique to our setup.
- Practical path: build option 1 first, and design iVizDiff around a single `calm` signal so its source can later be switched to real HRV.

### The user's goal

- **On the surface:** settle into a slow, even, exhale-led rhythm and **stay there**. Several minutes settled matters more than one high moment.
- **Deeper:** learn to get there **without the screen**. The visual is training wheels: it guides, confirms, then gets out of the way.
- **Breath-only framing:** "find a slow, easy rhythm and let the image settle with you". Don't claim heart coherence.

### Design principles for the visual

1. **Never make people try hard.** Striving raises stress. No scores, numbers or red "failure" states during the session.
2. **Reward staying, not peaks.** A moment barely registers; a minute is clearly visible.
3. **Forgive.** Dropping out of the zone pauses progress and drifts back slowly. It never snaps back to chaos.
4. **Slow, smooth change only.** No cuts, flashes or seed jumps.
5. **Three timescales:**

| Timescale | Visual | Message |
|---|---|---|
| Each breath (seconds) | Image gently swells/softens with the breath | "It hears me" |
| Calm right now (30–60 s) | Turbulence settles, clarity grows | "This is working" |
| Session (minutes) | Something builds up: light, detail, a scene unfolding | A journey, a reason to stay |

**Breath-only advantage:** we know *what* is off, so each breath quality can drive its own visual quality, and the image shows people what to adjust:

| Breath quality | Visual quality |
|---|---|
| Rate (target about 5–7/min) | Speed of motion: fast breathing churns, slow breathing drifts |
| Long exhale | Release: mist thins / image softens during each exhale |
| Evenness | Stability: less flicker |
| Time in the zone | Light, colour and detail building up |

### Session arc (about 7–10 min)

1. **Arrival:** image slightly restless; a soft pacer pulses at the target rhythm (e.g. 5 s in / 5 s out).
2. **Settling:** person follows the pacer; turbulence calms as their breathing improves.
3. **Dwelling:** once steady, the **pacer fades out**, so they continue on their own (the learning moment). The reward is depth: light warms, detail emerges. If they drift, the pacer quietly returns.
4. **Return:** the image settles. Optional keepsake snapshot, and progress shown only here ("settled for 4 of 7 minutes").

**Metaphors:** storm → still lake → dawn; mist clearing to reveal a landscape;
a garden that grows only while calm (pauses, never wilts).
Common thread: **stillness = calm right now; light or growth = time spent calm so far.**

**Avoid:** live scores or heart graphs during the session, alarm colours, and
over-stimulation (if it changes as much as TV, it holds attention but doesn't calm).

### Practical catch: calm breathing is quiet

When people breathe *well* (slow and gentle, through the nose), the mic may lose
them at exactly the moment they succeed. Mitigations:

- **Mic:** lapel or headset mic near the nose and mouth, not a desk mic.
- **Instruction:** "breathe out softly through your mouth". The exhale is easy to hear and is the calming part.
- **Timing:** measure the rhythm mainly from exhale to exhale, so silent inhales don't break the score.
- **Silence:** must never be scored as failure or mistaken for a breath hold.
- **First test:** record a few minutes of genuinely calm breathing and run `python breath.py --wav`.

---

## 5. In iVizLab / iVizDiff: seeing yourself become calm

The webcam already shows the participant's face. Combine it with our
emotion-evoking research images, and the story becomes **"I can see myself
becoming calm"**.

- **Start:** the image is mostly *you*, softly rendered and recognisable.
- **As calm time builds up:** you gradually take on the light, palette and mood of a calm target image. You stay recognisable.
- **End:** a portrait of yourself at your calmest (an opt-in keepsake).

### Choosing the target image

- **Pleasant and low-arousal** (serene, content, safe), not joyful or awe-inspiring. Those are pleasant but energising.
- **Don't start from a negative image.** Start from neutral (their own face); let "stress" show as motion and flicker, not upsetting content.
- **Possible study variable:** let participants choose one of 3–4 calm images.

### Suggested parameter mapping (to try)

| Signal | iVizDiff parameter | Effect |
|---|---|---|
| Time spent calm (only increases) | **IPAdapter scale**, e.g. 0.3 → 0.8, calm image as the style image | Gradually take on the image's quality |
| Calm right now | **Feedback strength** ↑, **Step 1** toward gentler transformation | Calm = stillness and softness; agitation = flicker and churn |
| Breath curve | Small swell (±0.05) on IPAdapter scale or prompt weight | The image breathes with you |
| Always | **ControlNet strength** never below a minimum | Stay recognisable; otherwise the "this is me" effect is lost |

Alternative without the face focus: a prompt blend from an agitated prompt
("storm, churning water") to a serene one ("still lake at dawn, soft light"),
driven by calm.

### Cautions

- **Mirror self-consciousness:** watching your own face can lead to self-judgement, the opposite of calming. Use soft, portrait-like rendering at a slight distance, and keep the pacer and mood as the focus. Watch for "I was looking at my face" in early feedback.
- **Consent:** faces are personal data. Don't store snapshots by default; make the keepsake opt-in; follow the lab's ethics requirements.

### The webcam could also measure calm (later)

Head stillness (easy), blink rate and facial tension (MediaPipe landmarks).
Heart rate from the webcam is possible but too noisy for HRV.

---

## 6. Possible next steps (for lab discussion)

1. **Calm-breathing mic test:** record calm breathing with the intended mic; check detection with `--wav`.
2. **New signals in `breath.py`** (not built yet):
   - `breath`: smooth 0→1 curve (rises on inhale, falls on exhale, flat on holds)
   - `calm`: slow 0→1 resonance-breathing score (rate, exhale ratio, evenness)
   - `progress`: time spent calm, only increases
   - `pacer`: guide rhythm at an adjustable target rate
3. **First iVizDiff mapping:** one calm image + the table above; tune the IPAdapter scale vs ControlNet minimum balance on ourselves first.
4. **Optional:** Polar H10 reader for real HRV coherence, sending `calm` over the same WebSocket.
5. **Optional:** `--record` option to save live sessions for replay and tuning.

Open questions for the group: target audience (lab study vs gallery
installation), session length, guided (pacer) vs free breathing, which
research images, what to measure as the outcome (self-report, HRV, time in the zone).

---

## Files

| File | Purpose |
|---|---|
| `breath.py` | Detector (current version) |
| `mandala.html` | Browser visualiser (open via `python -m http.server 3000` → `http://localhost:3000/mandala.html`) |
| `README.md` | Full reference: event format, tuning, keys, level stream |
| `breath_log.csv` | Event log from the last run |
| `*.bak`, `*.bak2` … `*.bak4` | Backups from each step of this work (can be deleted once happy) |


# Merging Skye's and Steve's Changes
I've updated `breathcurve.html` for the new `breath.py`. Tests pass, but I haven't opened the page in a browser, so how it looks is unchecked. Nothing is committed.

**`breath.py`** ([breath.py](breath/breath.py)):
- **Opt-in subscribe is back.** Level messages again go only to clients that send `{"subscribe": "level"}`. Clients that don't subscribe get only the events. Commands like `{"cmd": "flip"}` still work, and OSC is unchanged.
- **`amplitude` is back in level messages.** It's the same smoothed envelope as `raw`, as in your earlier commits.
- **Level messages now include `on_thr` and `off_thr`,** the detector's current thresholds.
- **Flip re-announcements carry `"corrected": "auto" | "manual" | "sync"`,** so they can be told apart from a new phase starting. The field appears on stdout and WebSocket only. The CSV ignores it and keeps its five columns.

**`mandala.html`:** it now subscribes when it connects. Without this one line it would have stopped getting the level stream that drives its motion.

**`breathcurve.html`** ([breathcurve.html](breath/breathcurve.html)):
- It still plots `amplitude` on the auto-ranging dB scale.
- The curve and its fill are coloured by detected phase: amber for inhale, green for exhale, grey for silence and pauses. The old "exhale louder / inhale quieter" labels are gone, and a small legend sits top-left.
- The on/off thresholds are dashed lines that follow the noise floor as it changes.
- Holds only change the HUD to "HOLD".
- Corrections show as a hollow ring with a dotted vertical line and a tag such as "auto-flip → exhale". Normal phase starts keep the filled dots.
- SPACE and F send sync and flip to `breath.py`, as in the mandala.
- The idle simulation now produces the new message format.

**One choice I made without asking:** after a flip, the curve before the correction keeps its original colours. It shows what the detector said at the time, and the ring marks where it changed. If you'd prefer the current phase recoloured back to its start, that's a small change.

**Testing:**
- I ran `breath.py` on a synthetic recording with a forced flip. The `corrected` tags and new level fields came through, and the CSV stayed clean. This used the `cogs402` env from the scratchpad, so your `breath_log.csv` wasn't touched.
- A WebSocket test confirmed a plain client gets only events, a subscribed client also gets level messages, and commands are still received.
- Both pages' scripts pass a syntax check.

I also updated the event and level-stream sections of [README.md](breath/README.md) to match.