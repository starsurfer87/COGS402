# Event format change: every field describes one segment

For anyone consuming `breath.py` events (JSON on stdout, the WebSocket, the
CSV, OSC), for example the iVizDiff frontend. The level stream (`"event":
"level"`, `/breath/level`) is **unchanged**.

## What changed, in one paragraph

Before, the `duration_s` and `amplitude` on an `inhale`, `exhale`, `hold_in` or
`hold_out` event described the phase that had **just finished**, not the one
the event announced. `cycle_end` mixed the cycle's duration with the last
phase's peak. Now every field on every event describes the thing the event is
about. A phase's start event no longer carries duration or amplitude (they are
not known yet); the phase's own duration and peak arrive in a new `_end` event
when it ends.

## Before and after

The same stretch of one recording, old format first:

```
{"event": "exhale",    "timestamp": 7.168,  "duration_s": 1.398, "amplitude": 0.001264, "bpm_rolling": 0.0}
{"event": "cycle_end", "timestamp": 10.96,  "duration_s": 6.192, "amplitude": 0.003142, "bpm_rolling": 0.0}
{"event": "inhale",    "timestamp": 10.96,  "duration_s": 2.326, "amplitude": 0.003142, "bpm_rolling": 9.69}
```

Here the `exhale` line reports the length of the inhale before it, and the
`inhale` line reports the length of the exhale before it. In the new format
the same information reads:

```
{"event": "inhale",     "timestamp": 4.768,  "bpm_rolling": 0.0, "id": 1}
{"event": "inhale_end", "timestamp": 6.416,  "duration_s": 1.398, "amplitude": 0.001264, "bpm_rolling": 0.0, "id": 1}
{"event": "exhale",     "timestamp": 7.168,  "bpm_rolling": 0.0, "id": 2}
{"event": "exhale_end", "timestamp": 9.744,  "duration_s": 2.326, "amplitude": 0.003142, "bpm_rolling": 0.0, "id": 2}
{"event": "cycle_end",  "timestamp": 10.96,  "duration_s": 6.192, "amplitude": 0.003142, "bpm_rolling": 0.0, "id": 1}
{"event": "inhale",     "timestamp": 10.96,  "bpm_rolling": 9.69, "id": 3}
```

The inhale's 1.398 s now sits on `inhale_end` (id 1) and the exhale's 2.326 s on
`exhale_end` (id 2), each arriving when that phase ends. (The numbers in this
example are the old durations, so that the two blocks can be compared; current
output measures each phase 0.15 s longer, see the last note below.)

## The new vocabulary

| Event | Fires when | `duration_s` | `amplitude` |
|---|---|---|---|
| `inhale`, `exhale` | a phase starts, or its label is corrected | absent | absent |
| `inhale_end`, `exhale_end` | the breath sound ends (or the next phase begins without a pause) | length of that phase's sound | peak of that phase |
| `hold_in`, `hold_out` | silence becomes a hold | absent | absent |
| `hold_in_end`, `hold_out_end` | the next phase begins | length of that hold | absent |
| `cycle_end` | just before an inhale that completes a cycle | inhale start to next inhale start | loudest peak in the cycle |

Other fields:

* `id`: identifies a phase or hold. Its start event, `_end` event and any
  correction share it. `cycle_end` carries the `id` of the inhale that began
  the cycle. New in JSON, CSV and OSC (as the sixth argument).
* `bpm_rolling`: unchanged and still on every event, but it is a session-wide
  average and not a property of the event's phase.
* `corrected`: unchanged in JSON (`"auto"`, `"manual"`, `"sync"` on label
  corrections). **New:** the CSV has a `corrected` column too. It is not sent
  over OSC: a receiver can recognise a correction because it re-sends a start
  event with an `id` it has already seen.

Where a field does not apply it is **absent** in JSON, **blank** in the CSV and
**0.0** in OSC (OSC always sends six arguments; an `id` of 0 means none).

## Differences in the three outputs

| Output | Change |
|---|---|
| JSON (stdout, WebSocket) | New event names; start events lose `duration_s` / `amplitude`; `id` added |
| CSV | Columns are now `timestamp, event, duration_s, amplitude, bpm_rolling, id, corrected` (two columns appended; the first five keep their positions). Start rows have blank `duration_s` / `amplitude`. There are more rows: one `_end` per phase and hold |
| OSC `/breath/event` | Arguments are now `[event, timestamp, duration_s, amplitude, bpm_rolling, id]`: the old five in the same positions, plus `id` appended (a receiver that reads only the first five keeps working). New event strings arrive (`inhale_end` ...). On start events the two stats are `0.0` |

## Adapting a consumer

**If you read `duration_s` or `amplitude` from `inhale` / `exhale` events** (for
example to scale a parameter by the last breath's size), read them from the
matching `_end` event instead. They are the same numbers, now delivered when the
phase ends rather than when the next one starts, so they arrive earlier.

```js
// before: stats of the PREVIOUS phase arrived on the next start event
if (evt.event === 'inhale') lastExhaleDur = evt.duration_s;
if (evt.event === 'exhale') lastInhaleDur = evt.duration_s;

// after: each phase reports its own stats when it ends
if (evt.event === 'inhale_end') lastInhaleDur = evt.duration_s;
if (evt.event === 'exhale_end') lastExhaleDur = evt.duration_s;
```

`mandala.html` and `breathcurve.html` were changed exactly this way.

**If you only react to phase starts** (`inhale`, `exhale`, `hold_*`,
`cycle_end`, `bpm_rolling`), nothing changes. Unknown events such as
`inhale_end` can simply be ignored.

**If you want the old layout back**, it can be rebuilt from the new events:
keep the `(duration_s, amplitude)` of the latest `inhale_end` / `exhale_end`,
attach it to the next `inhale`, `exhale`, `hold_*` or correction event, give
`cycle_end` the amplitude of the latest `_end`, and drop the `hold_*_end`
events. An `"auto"` correction takes the stats of the `_end` that immediately
follows it. When the change was first made (with durations still measured the
old way), this reconstruction reproduced the old output exactly on three test
recordings, so the new events carry the same information in the right places.
The durations now differ from the old numbers for the reason in the last note
below.

## Things to know

* **Corrections.** An automatic correction is announced just before the `_end`
  of the phase it relabels, so the `_end` has the corrected name. A manual or
  sync correction (the user pressing F or SPACE) can arrive after the `_end` was
  sent; it carries the same `id`, so a consumer that keeps records by `id` can
  fix the label.
* **Repeated `_end`.** If a phase's sound stops and restarts within
  `MIN_BREATH_DURATION_S` it is still the same phase, and a second `_end` with
  the same `id` follows. Keep the last one per `id`.
* **Session end.** No `_end` is sent for a phase or hold still in progress when
  the program stops.
* **`_end` is not always followed by a start.** A pause or a hold sits between
  them, and the sound can resume without a new phase. They coincide (same
  timestamp, `_end` first) only for a breath that flows straight into the next
  without a pause.
* **Phase durations are about 0.15 s longer than they used to be.** A phase's
  `duration_s` now runs from the detector's estimate of when the sound really
  began to its estimate of when it ended. Before, it ran from the moment the
  detector *confirmed* the onset (the sound has to last 150 ms to count), so
  every phase was about 0.15 s short. On three test recordings, only the
  `duration_s` of `inhale_end` / `exhale_end` events changed, each by exactly
  +0.150 s; the exception is a phase that began by flowing straight out of the
  previous one without a pause, which has no confirmation wait and is
  unchanged. Hold durations, cycle durations and BPM are unchanged. `amplitude`
  (the peak) is unchanged.
