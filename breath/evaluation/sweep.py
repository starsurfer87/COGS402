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

The tables and the detailed reports come from score.py, as in evaluate.py.
The tables are printed; the saved report (data/results/sweep.<detector>.txt,
with the grid keys in the name if there is a grid) holds the tables and the full
evaluate-style report of every setting on the pooled primary recordings, and
with --per-recording of each recording too. A rerun with the same names
overwrites it.

Table columns ("phases" = inhale + exhale):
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
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detectors import parse_overrides                                      # noqa: E402
from evaluation.replay import load_overrides, replay_file                  # noqa: E402
from evaluation.score import (_jsonable, format_report, format_table,     # noqa: E402
                              pool_results, score_log, summarize, write_report)

HERE = os.path.dirname(os.path.abspath(__file__))
BREATH = os.path.dirname(HERE)
DEFAULT_RECORDINGS = os.path.join(BREATH, "data", "recordings")
DEFAULT_LOG_DIR = os.path.join(BREATH, "data", "logs", "sweep")
DEFAULT_RESULTS_DIR = os.path.join(BREATH, "data", "results")
DEFAULT_PRIMARY = "set1_fm,set1_mm,set1_sm"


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

def run_task(task: dict) -> dict:
    """Replay one recording through one setting and score it, as evaluate.py does."""
    replay_file(task["audio"], task["detector"], task["overrides"], (), task["log"])
    res = score_log(task["log"], task["labels"], task["exclude_start"])
    res.update(rec=task["rec"], setting=task["setting"])
    return res


def pool(rows: list[dict], title: str = "pooled") -> dict:
    """The per-recording results of one setting as one result (see score.py)."""
    return pool_results(rows, rows[0].get("setting", rows[0]["detector"]),
                        f"{title}: {len(rows)} recording(s)")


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
    ap.add_argument("--exclude-start", type=float, metavar="SECONDS",
                    help="skip the start of every recording (default: the detector's "
                         "warm-up time, as in evaluate.py)")
    ap.add_argument("--per-recording", action="store_true",
                    help="also print a table for each primary recording")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1),
                    help="recordings/settings replayed in parallel")
    ap.add_argument("--json", help="write every pooled and per-recording summary to this file")
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR,
                    help="where to save the text report (default data/results/)")
    ap.add_argument("--no-confusion", action="store_true")
    args = ap.parse_args()

    grid = parse_grid(args.grid)
    cli = parse_overrides(args.param)
    try:
        base = load_overrides(args.param_file, cli, [args.detector])[0]
        # checked here so a bad grid key fails now, not in a worker process
        settings = load_overrides(args.param_file, cli, [args.detector], expand(grid, {}))
    except ValueError as e:
        ap.error(str(e))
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

    start = ("detector warm-up" if args.exclude_start is None
             else f"{args.exclude_start:g} s")
    os.makedirs(args.log_dir, exist_ok=True)
    tasks = []
    for ov, label in zip(settings, names):
        for name, wav, labels in recs:
            tasks.append({"rec": name, "audio": wav, "labels": labels, "detector": args.detector,
                          "overrides": ov, "setting": label, "exclude_start": args.exclude_start,
                          "log": os.path.join(args.log_dir, f"{name}.{args.detector}.{slug(label)}.jsonl")})
    print(f"[sweep] {args.detector}: {len(settings)} setting(s) x {len(recs)} recording(s) = "
          f"{len(tasks)} runs, exclude-start {start}, {args.jobs} job(s)", file=sys.stderr)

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
    tables, details = [], []
    if args.param_file:
        tables.append(f"parameter file: {args.param_file}")
    for title, members in groups:
        pooled = [(lbl, pool([by[(m, lbl)] for m in members], title)) for lbl in names]
        items = [(lbl, summarize(res)) for lbl, res in pooled]
        tables.append(format_table(title, items))
        report["groups"][title] = dict(items)
        if args.per_recording or title.startswith("PRIMARY"):
            details += [format_report(res, show_confusion=not args.no_confusion)
                        for _, res in pooled]
    print("\n" + "\n\n".join(tables))

    os.makedirs(args.results_dir, exist_ok=True)
    name = ".".join(["sweep", args.detector] + (["+".join(grid_keys)] if grid else []))
    fixed = ", ".join(f"{k}={v}" for k, v in base.items())
    starts = sorted({r["exclude_start_s"] for r in results})
    header = [("recordings", ", ".join(r[0] for r in recs)),
              ("pooled", ", ".join(primary)),
              ("detector", f"{args.detector} (parameters: {fixed or 'defaults'})")]
    if args.param_file:
        header.append(("param file", args.param_file))
    if grid:
        header.append(("grid", "  ".join(f"{k}={','.join(v)}" for k, v in grid)))
    header.append(("exclude start", ", ".join(f"{s:g} s" for s in starts)))
    write_report(os.path.join(args.results_dir, name + ".txt"), header,
                 "\n\n".join(tables + details), "sweep")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(_jsonable(report), f, indent=1)
        print(f"\n[sweep] wrote {args.json}", file=sys.stderr)


if __name__ == "__main__":
    main()
