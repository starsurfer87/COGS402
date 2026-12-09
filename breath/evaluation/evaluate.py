#!/usr/bin/env python3
"""
evaluate.py - replay a recording through one or more detectors and score
them against the ground-truth labels in a single step.

Usage (from the breath/ folder):
    python evaluation/evaluate.py --audio rec.m4a --labels rec.labels.txt
    python evaluation/evaluate.py --audio rec.wav --labels rec.labels.txt \
        --detector energy --detector threshold --exclude-start 10
    python evaluation/evaluate.py --audio rec.wav --labels rec.labels.txt \
        --param hold_min_s=1.0          # try a different hold threshold
    python evaluation/evaluate.py --audio rec.wav --labels rec.labels.txt \
        --param-file detectors/band_mouth_breathing_defaults.json

--param values override a --param-file. Both apply to every --detector, and, as
in sweep.py, it is an error if one of them does not have one of the parameters.

Run logs are written to data/logs/ (git-ignored) so they can be re-scored
later with score.py, for example with a different --exclude-start.

As in sweep.py, each detector is scored from the end of its own warm-up time
(see score.py), leaving out `ignore` regions; --exclude-start sets one start
time for all of them.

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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.plot import (DEFAULT_PLOT_DIR, DEFAULT_WINDOW,            # noqa: E402
                             load_plot_audio, plot_run)
from evaluation.replay import (load_overrides, parse_commands,            # noqa: E402
                               parse_overrides, replay_file)
from evaluation.score import (_jsonable, format_comparison,                # noqa: E402
                              format_report, score_log, write_report)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOG_DIR = os.path.join(os.path.dirname(HERE), "data", "logs")
DEFAULT_RESULTS_DIR = os.path.join(os.path.dirname(HERE), "data", "results")


def write_results(path: str, args, detectors: list, overrides: dict, body: str):
    """Save a printed report with a header saying what produced it."""
    header = [("recording", args.audio), ("labels", args.labels)]
    for name in detectors:
        params = ", ".join(f"{k}={v}" for k, v in overrides.items())
        header.append(("detector", f"{name} (parameters: {params or 'defaults'})"))
        if args.param_file:
            header.append(("param file", args.param_file))
    if args.cmd:
        header.append(("commands", ", ".join(args.cmd)))
    starts = ", ".join(f"{args.starts[n]:g} s" if len(detectors) == 1
                       else f"{n} {args.starts[n]:g} s" for n in detectors)
    header.append(("exclude start", starts))
    write_report(path, header, body, "evaluate")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--detector", action="append", default=None,
                    help="detector to run (repeatable; default: band)")
    ap.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                    help="override a parameter (every detector must have it)")
    ap.add_argument("--param-file", metavar="FILE",
                    help="load parameters from a JSON file (--param overrides it)")
    ap.add_argument("--cmd", action="append", default=[], metavar="TIME:CMD")
    ap.add_argument("--exclude-start", type=float, metavar="SECONDS",
                    help="default: each detector's warm-up time")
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
    commands = parse_commands(args.cmd)
    try:
        overrides = load_overrides(args.param_file, parse_overrides(args.param), detectors)[0]
    except ValueError as e:
        ap.error(str(e))

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    base = os.path.splitext(os.path.basename(args.audio))[0]
    results = []
    plot_audio = None
    for name in detectors:
        log_path = os.path.join(args.log_dir, f"{base}.{name}.jsonl")
        print(f"[evaluate] replaying {args.audio} through {name} ...", file=sys.stderr)
        replay_file(args.audio, name, overrides, commands, log_path)
        results.append(score_log(log_path, args.labels, args.exclude_start))
        if not args.no_plot:
            if plot_audio is None:             # decode once, shared by every detector's plot
                plot_audio = load_plot_audio(log_path, args.audio)
            out = os.path.join(args.plot_dir, f"{base}.{name}.png")
            for p in plot_run(log_path, args.labels, out, results[-1]["exclude_start_s"],
                              args.plot_window, audio=plot_audio, gain=args.plot_gain):
                print(f"[evaluate] wrote {p}", file=sys.stderr)

    args.starts = {name: r["exclude_start_s"] for name, r in zip(detectors, results)}
    for name, r in zip(detectors, results):
        report = format_report(r, show_confusion=not args.no_confusion)
        print(report)
        write_results(os.path.join(args.results_dir, f"{base}.{name}.txt"),
                      args, [name], overrides, report)
    if len(results) > 1:
        comparison = format_comparison(results)
        print(comparison)
        out = os.path.join(args.results_dir, f"{base}.{'+'.join(detectors)}.comparison.txt")
        write_results(out, args, detectors, overrides, comparison)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(_jsonable(results), f, indent=1)
        print(f"[evaluate] wrote {args.json}", file=sys.stderr)


if __name__ == "__main__":
    main()
