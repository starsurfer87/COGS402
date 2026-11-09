#!/usr/bin/env python3
"""
evaluate.py - replay a recording through one or more detectors and score
them against the ground-truth labels in a single step.

Usage (from the breath/ folder):
    python evaluation/evaluate.py --audio rec.m4a --labels rec.labels.txt
    python evaluation/evaluate.py --audio rec.wav --labels rec.labels.txt \
        --detector energy --detector doheny --exclude-start 10
    python evaluation/evaluate.py --audio rec.wav --labels rec.labels.txt \
        --param hold_min_s=1.0          # try a different hold threshold

Run logs are written to data/logs/ (git-ignored) so they can be re-scored
later with score.py, for example with a different --exclude-start.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detectors import accepts                                             # noqa: E402
from evaluation.replay import parse_commands, parse_overrides, replay_file  # noqa: E402
from evaluation.score import (_jsonable, format_comparison,                # noqa: E402
                              format_report, score_log)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOG_DIR = os.path.join(os.path.dirname(HERE), "data", "logs")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--detector", action="append", default=None,
                    help="detector to run (repeatable; default: energy)")
    ap.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                    help="override a parameter for every detector that has it")
    ap.add_argument("--cmd", action="append", default=[], metavar="TIME:CMD")
    ap.add_argument("--exclude-start", type=float, default=10.0, metavar="SECONDS")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    ap.add_argument("--json", help="write all scores to this JSON file")
    ap.add_argument("--no-confusion", action="store_true")
    args = ap.parse_args()

    detectors = args.detector or ["energy"]
    overrides = parse_overrides(args.param)
    commands = parse_commands(args.cmd)

    os.makedirs(args.log_dir, exist_ok=True)

    base = os.path.splitext(os.path.basename(args.audio))[0]
    results = []
    for name in detectors:
        mine = {k: v for k, v in overrides.items() if accepts(name, k)}
        skipped = sorted(set(overrides) - set(mine))
        if skipped:
            print(f"[evaluate] {name}: ignoring parameters it does not have: "
                  f"{', '.join(skipped)}", file=sys.stderr)
        log_path = os.path.join(args.log_dir, f"{base}.{name}.jsonl")
        print(f"[evaluate] replaying {args.audio} through {name} ...", file=sys.stderr)
        replay_file(args.audio, name, mine, commands, log_path)
        results.append(score_log(log_path, args.labels, args.exclude_start))

    for r in results:
        print(format_report(r, show_confusion=not args.no_confusion))
    if len(results) > 1:
        print(format_comparison(results))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(_jsonable(results), f, indent=1)
        print(f"[evaluate] wrote {args.json}", file=sys.stderr)


if __name__ == "__main__":
    main()
