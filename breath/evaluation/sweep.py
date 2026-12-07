#!/usr/bin/env python3
"""
sweep.py - run a detector over a grid of parameter values on the labelled
recordings and print how latency, false starts and accuracy trade off, so you
can pick the compromise yourself. It does not choose a winner.

Usage (from the breath/ folder):
    python evaluation/sweep.py --detector band \
        --grid onset_confirm_frames=1,2,3,5 --grid on_db=6,8,10
    python evaluation/sweep.py --detector band --param spectral_label=false
    python evaluation/sweep.py --param-file detectors/band_mouth_breathing_defaults.json \
        --grid on_db=8,10,12
    python evaluation/sweep.py --grid on_db=6,8 --per-recording --json sweep.json

Every combination of the --grid values is one *setting* (the cartesian
product); --param-file and --param values apply to every setting (--param
overrides the file, --grid overrides both). Recordings default to every
data/recordings/*.wav that has a .labels.txt next to it. The headline numbers
pool the --primary recordings (default set1_fm, set1_mm, set1_sm); every other
recording gets its own table. Each setting is replayed and scored exactly as
evaluate.py does (same replay_file / score_log); run logs go to
data/logs/sweep/ (git-ignored with the other logs).

Columns (per label group, "phases" = inhale + exhale):
  seg F1 strict   segment-level F1 on the strict realtime timeline
  seg F1 corr     segment-level F1 on the corrected timeline
  frame F1        frame-level F1, corrected timeline
  FP strict       phase segments that matched no true segment (false starts)
  spur strict     of those, segments overlapping no true phase of that label
  spur/min        spurious segments per minute of scored audio
  lat in / ex     median seconds from a true phase's start to its first correct
                  report (strict timeline); "miss" = phases never recognised
  holdF1 s / c    hold segment F1 on the strict / corrected timeline, and lat hold,
                  the median recognition latency (only for recordings with holds).
                  A hold can only be recognised after hold_min_s of silence, so
                  the strict hold score is bounded by that.
  flips/100       label corrections ("flip" assertions) per 100 phase starts
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import itertools
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detectors import load_param_file, make_detector, parse_overrides      # noqa: E402
from evaluation.replay import replay_file                                  # noqa: E402
from evaluation.runlog import read_log                                     # noqa: E402
from evaluation.score import LABEL_CODES, runs, score_log                  # noqa: E402
from evaluation.timeline import (DT, n_frames, strict_timeline,           # noqa: E402
                                 truth_arrays)
from annotations import load_labels                                        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BREATH = os.path.dirname(HERE)
DEFAULT_RECORDINGS = os.path.join(BREATH, "data", "recordings")
DEFAULT_LOG_DIR = os.path.join(BREATH, "data", "logs", "sweep")
DEFAULT_PRIMARY = "set1_fm,set1_mm,set1_sm"
PHASES = ("inhale", "exhale")
HOLDS = ("hold_in", "hold_out")
NAN = float("nan")


# ── grid ──────────────────────────────────────────────────────────────────────

def parse_grid(items) -> list[tuple[str, list[str]]]:
    """["a=1,2", "b=x"] -> [("a", ["1", "2"]), ("b", ["x"])]"""
    grid = []
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--grid expects key=v1,v2,..., got {item!r}")
        k, v = item.split("=", 1)
        vals = [s.strip() for s in v.split(",") if s.strip()]
        if not vals:
            raise SystemExit(f"--grid {k}: no values")
        grid.append((k.strip(), vals))
    return grid


def expand(grid, base: dict) -> list[dict]:
    """Every combination of the grid values, each merged over `base`."""
    keys = [k for k, _ in grid]
    out = []
    for combo in itertools.product(*[v for _, v in grid]):
        d = dict(base)
        d.update(dict(zip(keys, combo)))
        out.append(d)
    return out or [dict(base)]


def setting_label(overrides: dict, grid_keys) -> str:
    keys = [k for k in grid_keys if k in overrides] or list(overrides)
    return " ".join(f"{k}={overrides[k]}" for k in keys) or "(defaults)"


def slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "=.-" else "_" for c in text.replace(" ", "_"))


# ── one (recording, setting) run ──────────────────────────────────────────────

def raw_latencies(log_path, labels_path, exclude_start, dt=DT) -> dict:
    """Per label: list of recognition latencies (s) and the number of true
    segments never recognised, on the strict timeline. Same definition as
    score.latency_metrics, but the raw values so they can be pooled."""
    log = read_log(log_path)
    n = n_frames(log["duration_s"], dt)
    segs = load_labels(labels_path, log["duration_s"])
    truth, ignore = truth_arrays(segs, n, dt)
    strict = strict_timeline(log["assertions"], n, dt)
    tau = (np.arange(n) + 0.5) * dt
    valid = (tau >= exclude_start) & ~ignore
    Tm = np.where(valid, truth, -1).astype(np.int8)
    Sm = np.where(valid, strict, -1).astype(np.int8)
    out = {}
    for name, c in LABEL_CODES.items():
        lat, missed, total = [], 0, 0
        for _cc, s, e in runs(Tm, {c}):
            total += 1
            hit = np.nonzero(Sm[s:e] == c)[0]
            if len(hit):
                lat.append(float(hit[0]) * dt)
            else:
                missed += 1
        out[name] = {"lat": lat, "missed": missed, "n_true": total}
    return out


def run_task(task: dict) -> dict:
    """Replay one recording through one setting and return poolable numbers."""
    replay_file(task["audio"], task["detector"], task["overrides"], (), task["log"])
    res = score_log(task["log"], task["labels"], task["exclude_start"])
    log = read_log(task["log"])
    kinds = [a.get("kind") for a in log["assertions"]]
    out = {"rec": task["rec"], "setting": task["setting"], "scored_s": res["scored_s"],
           "starts": kinds.count("start"), "flips": kinds.count("flip"),
           "latency": raw_latencies(task["log"], task["labels"], task["exclude_start"])}
    for tl in ("strict", "corrected"):
        seg = res[tl]["segment"]["per_label"]
        frm = res[tl]["frame"]["per_label"]
        out[tl] = {
            "segment": {l: {k: seg[l][k] for k in ("tp", "fp", "fn", "spurious", "n_true", "n_pred")}
                        for l in seg},
            "frame": {l: {k: frm[l][k] for k in ("tp", "fp", "fn")} for l in frm}}
    return out


# ── pooling ───────────────────────────────────────────────────────────────────

def _f1(tp, fp, fn) -> float:
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else NAN


def _med(values) -> float:
    return float(np.median(values)) if len(values) else NAN


def pool(rows: list[dict]) -> dict:
    """Combine the per-recording results of one setting into one summary."""
    def seg(tl, labels, key):
        return sum(r[tl]["segment"][l][key] for r in rows for l in labels)

    def frm(tl, labels, key):
        return sum(r[tl]["frame"][l][key] for r in rows for l in labels)

    def lat(label):
        return [x for r in rows for x in r["latency"][label]["lat"]]

    scored = sum(r["scored_s"] for r in rows)
    starts = sum(r["starts"] for r in rows)
    n_hold = sum(r["latency"][l]["n_true"] for r in rows for l in HOLDS)
    s = {
        "seg_f1_strict": _f1(seg("strict", PHASES, "tp"), seg("strict", PHASES, "fp"), seg("strict", PHASES, "fn")),
        "seg_f1_corr": _f1(seg("corrected", PHASES, "tp"), seg("corrected", PHASES, "fp"), seg("corrected", PHASES, "fn")),
        "frame_f1_corr": _f1(frm("corrected", PHASES, "tp"), frm("corrected", PHASES, "fp"), frm("corrected", PHASES, "fn")),
        "fp_strict": int(seg("strict", PHASES, "fp")),
        "spur_strict": int(seg("strict", PHASES, "spurious")),
        "spur_per_min": seg("strict", PHASES, "spurious") / (scored / 60.0) if scored > 0 else NAN,
        "lat_inhale": _med(lat("inhale")), "lat_exhale": _med(lat("exhale")),
        "missed": int(sum(r["latency"][l]["missed"] for r in rows for l in PHASES)),
        "n_true_phases": int(sum(r["latency"][l]["n_true"] for r in rows for l in PHASES)),
        "flips_per_100": 100.0 * sum(r["flips"] for r in rows) / starts if starts else NAN,
        "scored_s": scored,
        "has_holds": n_hold > 0,
    }
    if n_hold:
        s["hold_f1"] = _f1(seg("strict", HOLDS, "tp"), seg("strict", HOLDS, "fp"), seg("strict", HOLDS, "fn"))
        s["hold_f1_corr"] = _f1(seg("corrected", HOLDS, "tp"), seg("corrected", HOLDS, "fp"),
                                seg("corrected", HOLDS, "fn"))
        s["lat_hold"] = _med(lat("hold_in") + lat("hold_out"))
        s["hold_missed"] = int(sum(r["latency"][l]["missed"] for r in rows for l in HOLDS))
    return s


# ── report ────────────────────────────────────────────────────────────────────

def _n(x, nd=3, w=7):
    return "-".rjust(w) if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:{w}.{nd}f}"


def format_table(title: str, items: list[tuple[str, dict]]) -> str:
    """items: [(setting label, pooled summary)]"""
    width = max([len(lbl) for lbl, _ in items] + [7])
    has_holds = any(s["has_holds"] for _, s in items)
    head = (f"{'setting':<{width}} | {'segF1 str':>9} {'segF1 cor':>9} {'frmF1':>7} | {'FP':>4} {'spur':>4} "
            f"{'spur/min':>8} | {'lat in':>7} {'lat ex':>7} {'miss':>5} | {'flip/100':>8}")
    if has_holds:
        head += f" | {'holdF1 s':>8} {'holdF1 c':>8} {'lat hold':>8} {'miss':>5}"
    first = items[0][1]
    lines = [f"### {title}  ({first['n_true_phases']} true phases, {first['scored_s']:.0f} s scored)",
             head, "-" * len(head)]
    for lbl, s in items:
        line = (f"{lbl:<{width}} | {_n(s['seg_f1_strict'], w=9)} {_n(s['seg_f1_corr'], w=9)} "
                f"{_n(s['frame_f1_corr'])} | {s['fp_strict']:4d} {s['spur_strict']:4d} "
                f"{_n(s['spur_per_min'], 2, 8)} | {_n(s['lat_inhale'], 3)} {_n(s['lat_exhale'], 3)} "
                f"{s['missed']:5d} | {_n(s['flips_per_100'], 1, 8)}")
        if has_holds:
            if s["has_holds"]:
                line += (f" | {_n(s['hold_f1'], w=8)} {_n(s['hold_f1_corr'], w=8)} "
                         f"{_n(s['lat_hold'], 3, 8)} {s['hold_missed']:5d}")
            else:
                line += f" | {'-':>8} {'-':>8} {'-':>8} {'-':>5}"
        lines.append(line)
    return "\n".join(lines)


# ── main ──────────────────────────────────────────────────────────────────────

def find_recordings(directory: str) -> list[tuple[str, str, str]]:
    out = []
    for wav in sorted(glob.glob(os.path.join(directory, "*.wav"))):
        base = os.path.splitext(wav)[0]
        if os.path.exists(base + ".labels.txt"):
            out.append((os.path.basename(base), wav, base + ".labels.txt"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", default="band")
    ap.add_argument("--grid", action="append", default=[], metavar="KEY=V1,V2,...",
                    help="parameter values to sweep (repeatable; all combinations are run)")
    ap.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                    help="fixed override for every setting (repeatable)")
    ap.add_argument("--param-file", metavar="FILE",
                    help="load parameters for every setting from a JSON file")
    ap.add_argument("--recordings-dir", default=DEFAULT_RECORDINGS)
    ap.add_argument("--primary", default=DEFAULT_PRIMARY,
                    help=f"comma-separated recordings pooled for the headline table (default {DEFAULT_PRIMARY})")
    ap.add_argument("--exclude-start", type=float, default=3.0, metavar="SECONDS",
                    help="skip the start of every recording (default 3; evaluate.py uses 10, "
                         "which is most of the short fast-breathing files)")
    ap.add_argument("--per-recording", action="store_true",
                    help="also print a table for each primary recording")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                    help="recordings/settings replayed in parallel")
    ap.add_argument("--json", help="write every pooled and per-recording result to this file")
    args = ap.parse_args()

    grid = parse_grid(args.grid)
    cli = parse_overrides(args.param)
    try:
        base = load_param_file(args.param_file) if args.param_file else {}
        base.update(cli)
        make_detector(args.detector, base)      # fail now, not in a worker process
    except ValueError as e:
        ap.error(str(e))
    settings = expand(grid, base)
    grid_keys = [k for k, _ in grid]
    # without a grid, name the one setting after --param only: a file can hold dozens of values
    if grid:
        names = [setting_label(ov, grid_keys) for ov in settings]
    elif args.param_file and not cli:
        names = ["(param file)"]
    else:
        names = [setting_label(cli, [])]
    recs = find_recordings(args.recordings_dir)
    if not recs:
        raise SystemExit(f"no recordings with .labels.txt in {args.recordings_dir}")
    primary = [p.strip() for p in args.primary.split(",") if p.strip()]
    missing = [p for p in primary if p not in {r[0] for r in recs}]
    if missing:
        raise SystemExit(f"--primary names not found: {', '.join(missing)}")

    os.makedirs(args.log_dir, exist_ok=True)
    tasks = []
    for ov, label in zip(settings, names):
        for name, wav, labels in recs:
            tasks.append({"rec": name, "audio": wav, "labels": labels, "detector": args.detector,
                          "overrides": ov, "setting": label, "exclude_start": args.exclude_start,
                          "log": os.path.join(args.log_dir, f"{name}.{args.detector}.{slug(label)}.jsonl")})
    print(f"[sweep] {args.detector}: {len(settings)} setting(s) x {len(recs)} recording(s) = "
          f"{len(tasks)} runs, exclude-start {args.exclude_start:g} s, {args.jobs} job(s)", file=sys.stderr)

    if args.jobs > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as ex:
            results = list(ex.map(run_task, tasks))
    else:
        results = [run_task(t) for t in tasks]

    by = {(r["rec"], r["setting"]): r for r in results}

    groups = [(f"PRIMARY pooled: {', '.join(primary)}", [by_rec for by_rec in primary])]
    for name, _, _ in recs:
        if name not in primary:
            groups.append((name, [name]))
        elif args.per_recording:
            groups.append((f"{name} (primary)", [name]))

    report = {"detector": args.detector, "exclude_start_s": args.exclude_start,
              "param_file": args.param_file, "groups": {}}
    if args.param_file:
        print(f"\nparameter file: {args.param_file}")
    for title, members in groups:
        items = [(lbl, pool([by[(m, lbl)] for m in members])) for lbl in names]
        print()
        print(format_table(title, items))
        report["groups"][title] = {lbl: s for lbl, s in items}
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1)
        print(f"\n[sweep] wrote {args.json}", file=sys.stderr)


if __name__ == "__main__":
    main()
