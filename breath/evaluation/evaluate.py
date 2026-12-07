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
    python evaluation/evaluate.py --audio rec.wav --labels rec.labels.txt \
        --param-file detectors/band_mouth_breathing_defaults.json

A --param-file is applied only to detectors that have every parameter in it;
--param values override it.

Run logs are written to data/logs/ (git-ignored) so they can be re-scored
later with score.py, for example with a different --exclude-start.

A plot of detected vs true labels over the audio (and the detector's envelope,
if it emits frames) is saved for each detector to data/plots/ (see plot.py);
pass --no-plot to skip it.

The printed report for each detector is also saved to
data/results/<recording>.<detector>.txt, headed by the recording, labels,
detector and run settings. With more than one detector, the comparison table
goes to <recording>.<detector>+<detector>.comparison.txt. A rerun with the same
names overwrites the file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detectors import accepts, load_param_file                            # noqa: E402
from evaluation.plot import (DEFAULT_PLOT_DIR, DEFAULT_WINDOW,            # noqa: E402
                             load_plot_audio, plot_run)
from evaluation.replay import parse_commands, parse_overrides, replay_file  # noqa: E402
from evaluation.score import (_jsonable, format_comparison,                # noqa: E402
                              format_report, score_log)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOG_DIR = os.path.join(os.path.dirname(HERE), "data", "logs")
DEFAULT_RESULTS_DIR = os.path.join(os.path.dirname(HERE), "data", "results")


def write_results(path: str, args, detectors: list, overrides: dict, body: str):
    """Save a printed report with a header saying what produced it.

    `overrides` maps each detector name to the parameter values it was given."""
    header = [f"recording:     {args.audio}",
              f"labels:        {args.labels}"]
    for name in detectors:
        params = ", ".join(f"{k}={v}" for k, v in overrides[name].items())
        header.append(f"detector:      {name} (parameters: {params or 'defaults'})")
        if name in args.takes_file:
            header.append(f"param file:    {args.param_file}")
    if args.cmd:
        header.append(f"commands:      {', '.join(args.cmd)}")
    header.append(f"exclude start: {args.exclude_start:g} s")
    header.append(f"run at:        {datetime.now():%Y-%m-%d %H:%M:%S}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(header) + "\n\n" + body + "\n")
    print(f"[evaluate] wrote {path}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--detector", action="append", default=None,
                    help="detector to run (repeatable; default: band)")
    ap.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                    help="override a parameter for every detector that has it")
    ap.add_argument("--param-file", metavar="FILE",
                    help="load parameters from a JSON file (--param overrides it)")
    ap.add_argument("--cmd", action="append", default=[], metavar="TIME:CMD")
    ap.add_argument("--exclude-start", type=float, default=10.0, metavar="SECONDS")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    ap.add_argument("--json", help="write all scores to this JSON file")
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR,
                    help="where to save the text reports (default data/results/)")
    ap.add_argument("--no-confusion", action="store_true")
    ap.add_argument("--no-plot", action="store_true",
                    help="do not save the detected-vs-true plots")
    ap.add_argument("--plot-dir", default=DEFAULT_PLOT_DIR,
                    help="where to save plots (default data/plots/)")
    ap.add_argument("--plot-window", type=float, default=DEFAULT_WINDOW, metavar="SECONDS",
                    help="seconds per plot page (0 = whole recording on one page)")
    ap.add_argument("--plot-gain", type=float, default=1.0,
                    help="zoom the plotted waveform vertically (default 1)")
    args = ap.parse_args()

    detectors = args.detector or ["band"]
    overrides = parse_overrides(args.param)
    commands = parse_commands(args.cmd)
    try:
        from_file = load_param_file(args.param_file) if args.param_file else {}
    except ValueError as e:
        ap.error(str(e))
    takes_file = {n for n in detectors if all(accepts(n, k) for k in from_file)}
    args.takes_file = takes_file if from_file else set()
    if from_file and not takes_file:
        ap.error(f"no detector here has every parameter in {args.param_file}")

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    base = os.path.splitext(os.path.basename(args.audio))[0]
    results = []
    plot_audio = None
    used = {}                                  # detector -> overrides it accepted
    for name in detectors:
        mine = {k: v for k, v in overrides.items() if accepts(name, k)}
        skipped = sorted(set(overrides) - set(mine))
        if name in takes_file:
            mine = {**from_file, **mine}
        elif from_file:
            print(f"[evaluate] {name}: not using {args.param_file} (it has parameters "
                  f"{name} does not)", file=sys.stderr)
        used[name] = mine
        if skipped:
            print(f"[evaluate] {name}: ignoring parameters it does not have: "
                  f"{', '.join(skipped)}", file=sys.stderr)
        log_path = os.path.join(args.log_dir, f"{base}.{name}.jsonl")
        print(f"[evaluate] replaying {args.audio} through {name} ...", file=sys.stderr)
        replay_file(args.audio, name, mine, commands, log_path)
        results.append(score_log(log_path, args.labels, args.exclude_start))
        if not args.no_plot:
            if plot_audio is None:             # decode once, shared by every detector's plot
                plot_audio = load_plot_audio(log_path, args.audio)
            out = os.path.join(args.plot_dir, f"{base}.{name}.png")
            for p in plot_run(log_path, args.labels, out, args.exclude_start,
                              args.plot_window, audio=plot_audio, gain=args.plot_gain):
                print(f"[evaluate] wrote {p}", file=sys.stderr)

    for name, r in zip(detectors, results):
        report = format_report(r, show_confusion=not args.no_confusion)
        print(report)
        write_results(os.path.join(args.results_dir, f"{base}.{name}.txt"),
                      args, [name], used, report)
    if len(results) > 1:
        comparison = format_comparison(results)
        print(comparison)
        out = os.path.join(args.results_dir, f"{base}.{'+'.join(detectors)}.comparison.txt")
        write_results(out, args, detectors, used, comparison)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(_jsonable(results), f, indent=1)
        print(f"[evaluate] wrote {args.json}", file=sys.stderr)


if __name__ == "__main__":
    main()
