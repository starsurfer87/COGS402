#!/usr/bin/env python3
"""
run_golden.py - golden-file safety net for breath.py.

Runs `breath.py --wav <input> --levels --detector <name> [--cmd ...]` on each case in
manifest.json (the case's "detector", or energy if it has none) and either saves the output ("record") or compares it with the
saved output ("check"). Each case produces:

    golden/<name>.jsonl   stdout: events and 20 Hz level messages, one JSON per line
    golden/<name>.csv     the breath_log.csv written by the run

Usage:
    python run_golden.py record              # (re)create the golden files
    python run_golden.py check               # compare against them (exit 1 on any difference)
    python run_golden.py check --case synthetic
    python run_golden.py check --script path/to/breath.py

Every run uses a throwaway working directory so the repository's own
breath_log.csv files are never overwritten. Non-WAV inputs (e.g. .m4a) are
converted to a temporary WAV with ffmpeg first, because the current
`--wav` option reads WAV only.

Run it with the project's Python (the `cogs402` conda env).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
GOLDEN = os.path.join(HERE, "golden")


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    # Conda envs keep ffmpeg in Library/bin (Windows) or bin, which is not on
    # PATH unless the env is activated.
    for sub in (("Library", "bin"), ("bin",), ("Scripts",)):
        for name in ("ffmpeg.exe", "ffmpeg"):
            p = os.path.join(sys.prefix, *sub, name)
            if os.path.exists(p):
                return p
    raise SystemExit("ffmpeg not found (needed to convert non-WAV inputs).")


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(REPO, path)


def ensure_wav(src, tmp):
    """Return a WAV path for src, converting with ffmpeg if needed."""
    if src.lower().endswith(".wav"):
        return src
    dst = os.path.join(tmp, os.path.splitext(os.path.basename(src))[0] + ".wav")
    subprocess.run([find_ffmpeg(), "-v", "error", "-y", "-i", src,
                    "-vn", "-ac", "1", dst], check=True)
    return dst


def run_case(case, script):
    """Run one case; return (stdout_lines, csv_text)."""
    src = resolve(case["input"])
    if not os.path.exists(src):
        raise SystemExit(f"[{case['name']}] input not found: {src}")
    with tempfile.TemporaryDirectory(prefix="breath_golden_") as tmp:
        wav = ensure_wav(src, tmp)
        cmd = [sys.executable, os.path.abspath(script), "--wav", wav, "--levels",
               "--detector", case.get("detector", "energy")]
        for c in case.get("cmds", []):
            cmd += ["--cmd", c]
        proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
        if proc.returncode != 0:
            raise SystemExit(f"[{case['name']}] breath.py failed "
                             f"(exit {proc.returncode}):\n{proc.stderr[-2000:]}")
        csv_path = os.path.join(tmp, "breath_log.csv")
        with open(csv_path, newline="") as f:
            csv_text = f.read()
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return lines, csv_text


def summarize(lines):
    n_level = sum(1 for ln in lines if json.loads(ln).get("event") == "level")
    return f"{len(lines) - n_level} events, {n_level} level messages"


def read_lines(path):
    with open(path) as f:
        return [ln.rstrip("\n") for ln in f if ln.strip()]


def compare(name, new_lines, new_csv):
    """Return a list of human-readable differences (empty = identical)."""
    diffs = []
    jpath = os.path.join(GOLDEN, name + ".jsonl")
    cpath = os.path.join(GOLDEN, name + ".csv")
    for p in (jpath, cpath):
        if not os.path.exists(p):
            return [f"missing golden file {p} (run 'record' first)"]
    old = read_lines(jpath)
    if len(old) != len(new_lines):
        diffs.append(f"line count: golden {len(old)}, new {len(new_lines)}")
    shown = 0
    for i, (a, b) in enumerate(zip(old, new_lines)):
        if json.loads(a) != json.loads(b):
            diffs.append(f"line {i + 1}:\n    golden: {a}\n    new:    {b}")
            shown += 1
            if shown >= 5:
                diffs.append("... (more differences not shown)")
                break
    with open(cpath, newline="") as f:
        old_csv = f.read()
    if old_csv.splitlines() != new_csv.splitlines():
        diffs.append("CSV log differs")
    return diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["record", "check"])
    ap.add_argument("--case", help="Run only this case")
    ap.add_argument("--script", help="breath.py to test (default: from manifest)")
    args = ap.parse_args()

    with open(os.path.join(HERE, "manifest.json")) as f:
        manifest = json.load(f)
    script = resolve(args.script or manifest["script"])
    cases = [c for c in manifest["cases"] if not args.case or c["name"] == args.case]
    if not cases:
        raise SystemExit(f"no case named {args.case!r}")
    os.makedirs(GOLDEN, exist_ok=True)

    failed = False
    for case in cases:
        name = case["name"]
        lines, csv_text = run_case(case, script)
        if args.mode == "record":
            with open(os.path.join(GOLDEN, name + ".jsonl"), "w") as f:
                f.write("\n".join(lines) + "\n")
            with open(os.path.join(GOLDEN, name + ".csv"), "w", newline="") as f:
                f.write(csv_text)
            print(f"[record] {name}: {summarize(lines)}")
        else:
            diffs = compare(name, lines, csv_text)
            if diffs:
                failed = True
                print(f"[FAIL]   {name}: {summarize(lines)}")
                for d in diffs:
                    print("  - " + d)
            else:
                print(f"[ok]     {name}: {summarize(lines)}")
    if args.mode == "check":
        print("\nALL IDENTICAL" if not failed else "\nDIFFERENCES FOUND")
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
