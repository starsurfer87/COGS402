#!/usr/bin/env python3
"""
score.py - score detector run logs against ground-truth annotations
(DESIGN_SPEC.md section 7).

For each log the detector is scored on two timelines:
  strict     what it was reporting at each moment (late recognition counts)
  corrected  its final belief about each moment (after all revisions)
Each is scored per label (inhale, exhale, hold_in, hold_out) and combined
(macro = mean of the four labels, micro = pooled counts), at frame level and
segment level. Recognition latency is measured on the strict timeline.

Usage (from the breath/ folder):
    python evaluation/score.py --log run.energy.jsonl --labels rec.labels.txt
    python evaluation/score.py --log a.jsonl --log b.jsonl --labels rec.labels.txt \
        --exclude-start 10 --json scores.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from annotations import LABELS, load_labels                                 # noqa: E402
from evaluation.runlog import read_log                                      # noqa: E402
from evaluation.timeline import (CODES, DT, NAMES, corrected_timeline,      # noqa: E402
                                 n_frames, strict_timeline, truth_arrays)

NAN = float("nan")
LABEL_CODES = {name: CODES[name] for name in LABELS}
IOU_THRESHOLD = 0.5


# ── basic scores ──────────────────────────────────────────────────────────────

def prf(tp: float, fp: float, fn: float) -> dict:
    """Precision, recall, F1 and IoU from counts; NaN where undefined."""
    def div(a, b):
        return a / b if b > 0 else NAN
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": div(tp, tp + fp),
            "recall":    div(tp, tp + fn),
            "f1":        div(2 * tp, 2 * tp + fp + fn),
            "iou":       div(tp, tp + fp + fn)}


def _nanmean(vals) -> float:
    vals = [v for v in vals if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else NAN


def combine(per_label: dict) -> tuple[dict, dict]:
    """Macro (mean of the labels' scores; labels with no data skipped) and
    micro (scores from counts pooled over the labels)."""
    macro = {m: _nanmean([per_label[l][m] for l in per_label])
             for m in ("precision", "recall", "f1", "iou")}
    micro = prf(sum(per_label[l]["tp"] for l in per_label),
                sum(per_label[l]["fp"] for l in per_label),
                sum(per_label[l]["fn"] for l in per_label))
    return macro, micro


def _stats(values) -> dict | None:
    if len(values) == 0:
        return None
    v = np.asarray(values, dtype=float)
    return {"n": int(len(v)), "median": float(np.median(v)),
            "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75)),
            "mean": float(v.mean())}


# ── frame level ───────────────────────────────────────────────────────────────

def frame_metrics(T, P, valid, dt, label_codes=LABEL_CODES) -> dict:
    """Per-label and combined frame-level scores (counts are in seconds)."""
    per = {}
    for name, c in label_codes.items():
        t, p = (T == c) & valid, (P == c) & valid
        per[name] = prf(float((t & p).sum()) * dt,
                        float((~t & p).sum()) * dt,
                        float((t & ~p).sum()) * dt)
        per[name]["support_s"] = float(t.sum()) * dt
    macro, micro = combine(per)
    return {"per_label": per, "macro": macro, "micro": micro}


def confusion(T, P, valid, dt) -> list:
    """5x5 matrix in seconds; rows = truth, columns = predicted
    (order: none, inhale, exhale, hold_in, hold_out)."""
    idx = T[valid].astype(int) * 5 + P[valid].astype(int)
    return (np.bincount(idx, minlength=25).reshape(5, 5) * dt).tolist()


# ── segment level ─────────────────────────────────────────────────────────────

def runs(arr, codes):
    """Maximal runs of a single code: [(code, start_idx, end_idx)] for the
    codes of interest. Frames coded -1 (excluded) end a run."""
    if len(arr) == 0:
        return []
    change = np.nonzero(np.diff(arr))[0] + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(arr)]
    return [(int(arr[s]), int(s), int(e)) for s, e in zip(starts, ends)
            if int(arr[s]) in codes]


def match_segments(true_segs, pred_segs, thr=IOU_THRESHOLD):
    """One-to-one greedy matching by IoU (highest first). Segments are
    (start_s, end_s). Returns [(true_idx, pred_idx)]."""
    cands = []
    for i, (ts, te) in enumerate(true_segs):
        for j, (ps, pe) in enumerate(pred_segs):
            inter = min(te, pe) - max(ts, ps)
            if inter <= 0:
                continue
            iou = inter / (max(te, pe) - min(ts, ps))
            if iou >= thr:
                cands.append((iou, i, j))
    cands.sort(reverse=True)
    used_t, used_p, pairs = set(), set(), []
    for _, i, j in cands:
        if i not in used_t and j not in used_p:
            used_t.add(i)
            used_p.add(j)
            pairs.append((i, j))
    return pairs


def segment_metrics(Tm, Pm, dt, label_codes=LABEL_CODES) -> dict:
    """Segment-level scores. Tm/Pm hold -1 on excluded frames."""
    codes = set(label_codes.values())
    t_runs, p_runs = runs(Tm, codes), runs(Pm, codes)
    per = {}
    for name, c in label_codes.items():
        ts = [(s * dt, e * dt) for cc, s, e in t_runs if cc == c]
        ps = [(s * dt, e * dt) for cc, s, e in p_runs if cc == c]
        pairs = match_segments(ts, ps)
        m = prf(len(pairs), len(ps) - len(pairs), len(ts) - len(pairs))
        m["n_true"], m["n_pred"] = len(ts), len(ps)
        # Predicted segments that overlap no true segment of this label at all
        m["spurious"] = sum(
            1 for ps_, pe_ in ps
            if not any(min(te, pe_) > max(ts_, ps_) for ts_, te in ts))
        m["onset_err_s"] = _stats([ps[j][0] - ts[i][0] for i, j in pairs])
        m["offset_err_s"] = _stats([ps[j][1] - ts[i][1] for i, j in pairs])
        per[name] = m
    macro, micro = combine(per)
    return {"per_label": per, "macro": macro, "micro": micro}


def latency_metrics(Tm, Sm, dt, label_codes=LABEL_CODES) -> dict:
    """Recognition latency on the strict timeline: for each true segment, the
    time from its start until the detector first reports the right label
    inside it. Segments never recognised count as missed."""
    out = {}
    for name, c in label_codes.items():
        lat, missed, total = [], 0, 0
        for cc, s, e in runs(Tm, {c}):
            total += 1
            hit = np.nonzero(Sm[s:e] == c)[0]
            if len(hit):
                lat.append(float(hit[0]) * dt)
            else:
                missed += 1
        out[name] = {"n_true": total, "n_missed": missed, "latency_s": _stats(lat)}
    return out


# ── whole-recording scoring ───────────────────────────────────────────────────

def _binary_views(T, P):
    """Merged views that separate finding a breath from naming it."""
    def recode(a, members):
        return np.where(np.isin(a, members), 1, np.where(a < 0, -1, 0)).astype(np.int8)
    return {"breath (inhale|exhale)": (recode(T, [1, 2]), recode(P, [1, 2])),
            "hold (hold_in|hold_out)": (recode(T, [3, 4]), recode(P, [3, 4]))}


def score_timeline(T, P, valid, dt) -> dict:
    Tm = np.where(valid, T, -1).astype(np.int8)
    Pm = np.where(valid, P, -1).astype(np.int8)
    res = {"frame": frame_metrics(T, P, valid, dt),
           "segment": segment_metrics(Tm, Pm, dt),
           "confusion": confusion(T, P, valid, dt),
           "merged": {}}
    for name, (tb, pb) in _binary_views(Tm, Pm).items():
        v = tb >= 0
        res["merged"][name] = {
            "frame": frame_metrics(tb, pb, v, dt, {name: 1})["per_label"][name],
            "segment": segment_metrics(tb, pb, dt, {name: 1})["per_label"][name]}
    return res


def score_arrays(truth, ignore, strict, corrected, exclude_start=10.0, dt=DT) -> dict:
    n = len(truth)
    tau = (np.arange(n) + 0.5) * dt
    valid = (tau >= exclude_start) & ~ignore
    Tm = np.where(valid, truth, -1).astype(np.int8)
    Sm = np.where(valid, strict, -1).astype(np.int8)
    return {"scored_s": float(valid.sum()) * dt, "exclude_start_s": exclude_start,
            "strict": score_timeline(truth, strict, valid, dt),
            "corrected": score_timeline(truth, corrected, valid, dt),
            "latency": latency_metrics(Tm, Sm, dt)}


def score_log(log_path, labels_path, exclude_start=10.0, dt=DT) -> dict:
    log = read_log(log_path)
    n = n_frames(log["duration_s"], dt)
    segs = load_labels(labels_path, log["duration_s"])
    truth, ignore = truth_arrays(segs, n, dt)
    strict = strict_timeline(log["assertions"], n, dt)
    corrected = corrected_timeline(log["assertions"], n, dt)
    res = score_arrays(truth, ignore, strict, corrected, exclude_start, dt)
    res["detector"] = log["meta"].get("detector", "?")
    ov = log["meta"].get("overrides") or {}
    res["name"] = res["detector"] + (
        " (" + ", ".join(f"{k}={v}" for k, v in ov.items()) + ")" if ov else "")
    res["log"] = log_path
    res["labels"] = labels_path
    res["duration_s"] = log["duration_s"]
    return res


# ── report ────────────────────────────────────────────────────────────────────

def _f(x, w=6, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-".rjust(w)
    return f"{x:{w}.{nd}f}"


def _err(st):
    if not st:
        return "-"
    return f"{st['median']:+.2f} [{st['p25']:+.2f},{st['p75']:+.2f}] n={st['n']}"


def format_report(res: dict, show_confusion: bool = True) -> str:
    L = []
    L.append(f"=== {res.get('name', res['detector'])}  |  log: {os.path.basename(res['log'])}  |  "
             f"labels: {os.path.basename(res['labels'])}")
    L.append(f"    scoring from t = {res['exclude_start_s']:g} s; "
             f"{res['scored_s']:.1f} s scored of {res['duration_s']:.1f} s")
    for tl, title in (("strict", "STRICT REALTIME timeline (late recognition counts)"),
                      ("corrected", "CORRECTED timeline (final belief)")):
        r = res[tl]
        L.append("")
        L.append(f"--- {title}")
        L.append("Frame level            support_s  prec    rec     F1     IoU")
        fm = r["frame"]
        for name, m in fm["per_label"].items():
            L.append(f"  {name:<20}{m['support_s']:8.1f} {_f(m['precision'])} "
                     f"{_f(m['recall'])} {_f(m['f1'])} {_f(m['iou'])}")
        for name, m in (("macro (4 labels)", fm["macro"]), ("micro (pooled)", fm["micro"])):
            L.append(f"  {name:<20}{'':8} {_f(m['precision'])} {_f(m['recall'])} "
                     f"{_f(m['f1'])} {_f(m['iou'])}")
        for name, mm in r["merged"].items():
            m = mm["frame"]
            L.append(f"  {name:<20}{m['support_s']:8.1f} {_f(m['precision'])} "
                     f"{_f(m['recall'])} {_f(m['f1'])} {_f(m['iou'])}")
        L.append("")
        L.append(f"Segment level (IoU >= {IOU_THRESHOLD:g})   true pred  TP  FP  FN spur "
                 f" prec    rec     F1   onset err s (median [IQR])")
        sm = r["segment"]
        for name, m in sm["per_label"].items():
            L.append(f"  {name:<20}{m['n_true']:6d}{m['n_pred']:5d}{int(m['tp']):4d}"
                     f"{int(m['fp']):4d}{int(m['fn']):4d}{m['spurious']:5d} "
                     f"{_f(m['precision'])} {_f(m['recall'])} {_f(m['f1'])}  "
                     f"{_err(m['onset_err_s'])}")
        for name, m in (("macro (4 labels)", sm["macro"]), ("micro (pooled)", sm["micro"])):
            L.append(f"  {name:<20}{'':6}{'':5}{'':4}{'':4}{'':4}{'':5} "
                     f"{_f(m['precision'])} {_f(m['recall'])} {_f(m['f1'])}")
        for name, mm in r["merged"].items():
            m = mm["segment"]
            L.append(f"  {name:<20}{m['n_true']:6d}{m['n_pred']:5d}{int(m['tp']):4d}"
                     f"{int(m['fp']):4d}{int(m['fn']):4d}{m['spurious']:5d} "
                     f"{_f(m['precision'])} {_f(m['recall'])} {_f(m['f1'])}  "
                     f"{_err(m['onset_err_s'])}")
        if show_confusion:
            L.append("")
            L.append("Confusion (seconds; rows = truth, columns = reported)")
            head = "".join(f"{NAMES[i]:>10}" for i in range(5))
            L.append(f"  {'':<10}{head}")
            for i, row in enumerate(r["confusion"]):
                L.append(f"  {NAMES[i]:<10}" + "".join(f"{v:10.1f}" for v in row))
    L.append("")
    L.append("--- RECOGNITION LATENCY (strict timeline): seconds from the start of a true "
             "segment to the first correct report")
    L.append("  label                 true  missed   median   [IQR]          mean")
    for name, m in res["latency"].items():
        st = m["latency_s"]
        iqr = f"[{st['p25']:.2f},{st['p75']:.2f}]" if st else ""
        L.append(f"  {name:<20}{m['n_true']:6d}{m['n_missed']:8d}"
                 f"  {_f(st['median'] if st else None, 7, 2)}   {iqr:<14} "
                 f"{_f(st['mean'] if st else None, 6, 2)}")
    L.append("")
    return "\n".join(L)


def format_comparison(results: list) -> str:
    """One compact table across detectors (same recording)."""
    L = ["=== COMPARISON (frame-level F1; segment-level macro F1; hold latency)"]
    head = f"{'detector':<30}{'timeline':<11}{'macroF1':>8}{'microF1':>8}"
    for l in LABELS:
        head += f"{l:>10}"
    head += f"{'seg macro':>10}"
    L.append(head)
    for res in results:
        for tl in ("strict", "corrected"):
            fm = res[tl]["frame"]
            row = (f"{res.get('name', res['detector']):<30}{tl:<11}"
                   f"{_f(fm['macro']['f1'], 8)}{_f(fm['micro']['f1'], 8)}")
            for l in LABELS:
                row += _f(fm["per_label"][l]["f1"], 10)
            row += _f(res[tl]["segment"]["macro"]["f1"], 10)
            L.append(row)
    L.append("")
    L.append(f"{'detector':<30}{'hold_in lat s':>15}{'missed':>8}{'hold_out lat s':>16}{'missed':>8}")
    for res in results:
        row = f"{res.get('name', res['detector']):<30}"
        for l in ("hold_in", "hold_out"):
            m = res["latency"][l]
            st = m["latency_s"]
            row += f"{_f(st['median'] if st else None, 15, 2)}{m['n_missed']:>5}/{m['n_true']:<2}"
        L.append(row)
    L.append("")
    return "\n".join(L)


def _jsonable(o):
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", action="append", required=True,
                    help="detector run log (repeatable, to compare detectors)")
    ap.add_argument("--labels", required=True, help="ground-truth label file")
    ap.add_argument("--exclude-start", type=float, default=10.0, metavar="SECONDS",
                    help="ignore the first SECONDS of the recording for every "
                         "detector (default 10)")
    ap.add_argument("--json", help="also write all scores to this JSON file")
    ap.add_argument("--no-confusion", action="store_true")
    args = ap.parse_args()
    results = [score_log(p, args.labels, args.exclude_start) for p in args.log]
    for r in results:
        print(format_report(r, show_confusion=not args.no_confusion))
    if len(results) > 1:
        print(format_comparison(results))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(_jsonable(results), f, indent=1)
        print(f"[score] wrote {args.json}")


if __name__ == "__main__":
    main()
