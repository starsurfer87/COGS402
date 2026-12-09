#!/usr/bin/env python3
"""
band_analysis.py - how well does the low/high band energy ratio separate the
labelled inhales from the labelled exhales? (Step 1 of BAND_CALIBRATION.md.)

Read-only: it measures, it changes no parameters.

For each labelled inhale / exhale it takes 20 ms frames (10 ms hop), keeps the
louder half of them (the active part of the phase) and computes
    ratio = 10 log10(low-band energy) - 10 log10(high-band energy)    [dB]
for each candidate band split. Per split it reports, per recording and pooled:
  mean ratio of inhales and exhales, d' (gap between the means in units of the
  spread within a group), gap (lowest exhale ratio minus highest inhale ratio;
  > 0 means one boundary separates every phase, and its size is the margin in
  dB), the best single boundary and its accuracy. Then leave-one-recording-out:
  the boundary is fitted on all other recordings and tested on the one left out.

Usage (from the breath/ folder):
    python calibration/band_analysis.py --recordings set1_fn,set1_mn,set1_sn
    python calibration/band_analysis.py --recordings set1_fm,set1_mm,set1_sm --edges
    python calibration/band_analysis.py --recordings ... --split 80-800/800-4000 \
        --split 100-500/1000-4000

--edges adds splits that vary one edge at a time around --base (default the
current band.py bands), so the outer edges can be judged on their own.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy.signal import spectrogram

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from annotations import load_labels                      # noqa: E402
from sources import load_audio, to_rate                  # noqa: E402

BREATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC_DIR = os.path.join(BREATH, "data", "recordings")
SR = 16000

# the six splits compared in the original mouth-breathing analysis
ORIGINAL_SPLITS = ["100-500/1000-4000", "80-800/800-4000", "100-400/400-2000",
                   "100-1000/1000-7000", "150-600/2000-6000", "100-300/1000-3000"]


def parse_split(text: str):
    """'80-800/800-4000' -> ((80, 800), (800, 4000))"""
    lo, hi = text.split("/")
    a, b = (float(x) for x in lo.split("-"))
    c, d = (float(x) for x in hi.split("-"))
    return (a, b), (c, d)


def edge_splits(base):
    """Splits that change one edge of `base` at a time (the split point moves
    both bands' shared edge together when the two bands touch)."""
    (ll, lh), (hl, hh) = base
    out = {}
    for v in (50, 80, 100, 150, 200):
        out[(v, lh, hl, hh)] = f"bottom edge {v}"
    for v in (400, 500, 650, 800, 1000, 1250):
        out[(ll, v, v if hl == lh else hl, hh)] = f"split point {v}"
    for v in (3000, 4000, 5000, 6000, 7500):
        out[(ll, lh, hl, v)] = f"top edge {v}"
    return {f"{a:g}-{b:g}/{c:g}-{d:g}": ((a, b), (c, d)) for (a, b, c, d) in out}, out


def fmt(split) -> str:
    (a, b), (c, d) = split
    return f"{a:g}-{b:g}/{c:g}-{d:g}"


# ── features ──────────────────────────────────────────────────────────────────

_cache: dict = {}


def load(name: str):
    if name not in _cache:
        data, sr = load_audio(os.path.join(REC_DIR, name + ".wav"))
        data = to_rate(data, sr, SR)
        segs = load_labels(os.path.join(REC_DIR, name + ".labels.txt"), len(data) / SR)
        f, t, P = spectrogram(data, fs=SR, nperseg=320, noverlap=160,
                              scaling="spectrum", mode="psd")
        _cache[name] = (segs, f, t, P)
    return _cache[name]


def features(name: str, split) -> np.ndarray:
    """Rows of [is_exhale, ratio_dB] for every labelled inhale / exhale."""
    (llo, lhi), (hlo, hhi) = split
    segs, f, t, P = load(name)
    lo = P[(f >= llo) & (f < lhi)].sum(axis=0)
    hi = P[(f >= hlo) & (f < hhi)].sum(axis=0)
    tot = lo + hi
    rows = []
    for s in segs:
        if s.label not in ("inhale", "exhale"):
            continue
        m = (t >= s.start) & (t < s.end)
        if m.sum() < 4:
            continue
        keep = m & (tot >= np.median(tot[m]))
        r = 10 * np.log10(lo[keep].sum() + 1e-18) - 10 * np.log10(hi[keep].sum() + 1e-18)
        rows.append((s.label == "exhale", r))
    return np.array(rows, dtype=float).reshape(-1, 2)


# ── statistics ────────────────────────────────────────────────────────────────

def dprime(a: np.ndarray, b: np.ndarray) -> float:
    return abs(a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2 + 1e-12)


def best_boundary(r: np.ndarray, ex: np.ndarray):
    """(accuracy, boundary, sign): the boundary with the best accuracy; among equal
    ones, the middle of the best range. sign +1 = exhale has the higher ratio."""
    s = np.sort(r)
    cands = s[:-1] + np.diff(s) / 2
    best_acc, best = -1.0, (0.0, 0.0, 1)
    for sign in (1, -1):
        acc = np.array([np.mean(((sign * (r - b)) > 0) == ex) for b in cands])
        top = acc.max()
        if top > best_acc:
            best_acc = top
            best = (float(top), float(np.median(cands[acc == top])), sign)
    return best


def acc_at(r, ex, b, sign) -> float:
    return float(np.mean(((sign * (r - b)) > 0) == ex))


def gap(r: np.ndarray, ex: np.ndarray) -> float:
    """Lowest exhale ratio minus highest inhale ratio (negative = they overlap)."""
    return float(r[ex].min() - r[~ex].max())


def analyse(names, split) -> dict:
    feats = {n: features(n, split) for n in names}
    per = {}
    for n, F in feats.items():
        ex = F[:, 0].astype(bool)
        r = F[:, 1]
        acc, b, sign = best_boundary(r, ex)
        per[n] = {"n": len(r), "inh": r[~ex].mean(), "exh": r[ex].mean(),
                  "d": dprime(r[~ex], r[ex]), "gap": gap(r, ex),
                  "acc": acc, "bound": b, "sign": sign}
    allf = np.vstack(list(feats.values()))
    ex, r = allf[:, 0].astype(bool), allf[:, 1]
    acc, b, sign = best_boundary(r, ex)
    pooled = {"n": len(r), "inh": r[~ex].mean(), "exh": r[ex].mean(),
              "d": dprime(r[~ex], r[ex]), "gap": gap(r, ex),
              "acc": acc, "bound": b, "sign": sign}
    loo = {}
    if len(names) > 1:
        for held in names:
            rest = np.vstack([feats[n] for n in names if n != held])
            a, bb, sg = best_boundary(rest[:, 1], rest[:, 0].astype(bool))
            F = feats[held]
            loo[held] = {"bound": bb, "acc": acc_at(F[:, 1], F[:, 0].astype(bool), bb, sg)}
    return {"per": per, "pooled": pooled, "loo": loo}


# ── report ────────────────────────────────────────────────────────────────────

def report(label: str, res: dict) -> str:
    L = [f"=== {label}",
         f"{'recording':<16}{'n':>5}{'inh dB':>9}{'exh dB':>9}{'d-prime':>9}{'gap dB':>9}"
         f"{'best acc':>10}{'bound':>8}"]
    for n, m in list(res["per"].items()) + [("POOLED", res["pooled"])]:
        flag = "  (exhale LOWER)" if m["sign"] < 0 else ""
        L.append(f"{n:<16}{m['n']:>5}{m['inh']:>9.1f}{m['exh']:>9.1f}{m['d']:>9.2f}"
                 f"{m['gap']:>9.1f}{m['acc']:>10.2f}{m['bound']:>8.1f}{flag}")
    if res["loo"]:
        accs = [v["acc"] for v in res["loo"].values()]
        L.append("  leave-one-out (boundary fitted on the others, tested on the one left out):")
        L.append("    " + "   ".join(f"{n} {v['acc']:.2f} (fit {v['bound']:.1f} dB)"
                                     for n, v in res["loo"].items())
                 + f"   mean {np.mean(accs):.3f}")
    return "\n".join(L)


def summary(results: dict, titles: dict) -> str:
    L = ["", "=== SUMMARY (sorted by pooled gap, then leave-one-out accuracy)",
         f"{'split (Hz)':<24}{'note':<18}{'pool d':>7}{'pool gap':>9}{'min rec gap':>12}"
         f"{'LOO mean':>9}{'LOO min':>8}"]
    def key(k):
        r = results[k]
        loo = [v["acc"] for v in r["loo"].values()] or [0]
        return (-r["pooled"]["gap"], -np.mean(loo))
    for k in sorted(results, key=key):
        r = results[k]
        loo = [v["acc"] for v in r["loo"].values()]
        mg = min(m["gap"] for m in r["per"].values())
        L.append(f"{k:<24}{titles.get(k, ''):<18}{r['pooled']['d']:>7.2f}{r['pooled']['gap']:>9.1f}"
                 f"{mg:>12.1f}{(np.mean(loo) if loo else float('nan')):>9.3f}"
                 f"{(min(loo) if loo else float('nan')):>8.2f}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", required=True, help="comma-separated names in data/recordings/")
    ap.add_argument("--split", action="append", default=[], metavar="LO-LO/HI-HI",
                    help="band split in Hz, e.g. 80-800/800-4000 (repeatable)")
    ap.add_argument("--original", action="store_true",
                    help="also run the six splits of the original mouth-breathing analysis")
    ap.add_argument("--edges", action="store_true",
                    help="also vary one edge at a time around --base")
    ap.add_argument("--base", default="80-800/800-4000")
    ap.add_argument("--out", help="also save the report to this file")
    args = ap.parse_args()

    names = [n.strip() for n in args.recordings.split(",") if n.strip()]
    texts = list(args.split)
    titles: dict = {}
    if args.original or not (args.split or args.edges):
        texts += ORIGINAL_SPLITS
    splits = {fmt(parse_split(t)): parse_split(t) for t in texts}
    if args.edges:
        extra, notes = edge_splits(parse_split(args.base))
        for k, v in extra.items():
            splits.setdefault(k, v)
        for (a, b, c, d), note in notes.items():
            titles[f"{a:g}-{b:g}/{c:g}-{d:g}"] = note
    splits.setdefault(fmt(parse_split(args.base)), parse_split(args.base))
    titles[fmt(parse_split(args.base))] = titles.get(fmt(parse_split(args.base)), "base")

    results, parts = {}, [f"recordings: {', '.join(names)}"]
    for key, sp in splits.items():
        results[key] = analyse(names, sp)
        parts.append(report(key, results[key]))
    parts.append(summary(results, titles))
    text = "\n\n".join(parts)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print(f"\n[band_analysis] wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
