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

evaluate.py and sweep.py share this module: score_log scores one run,
pool_results combines several recordings, summarize / format_table give the
inhale + exhale headline numbers and format_report the full report.

Usage (from the breath/ folder):
    python evaluation/score.py --log run.energy.jsonl --labels rec.labels.txt
    python evaluation/score.py --log a.jsonl --log b.jsonl --labels rec.labels.txt \
        --exclude-start 10 --json scores.json

By default the start of the recording is left out for as long as the detector
needs to warm up (see warmup_seconds); `ignore` regions in the labels are always
left out as well. --exclude-start replaces the warm-up time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from annotations import LABELS, load_labels                                 # noqa: E402
from evaluation.runlog import read_log                                      # noqa: E402
from evaluation.timeline import (CODES, DT, NAMES, corrected_timeline,      # noqa: E402
                                 n_frames, strict_timeline, truth_arrays)

NAN = float("nan")
LABEL_CODES = {name: CODES[name] for name in LABELS}
IOU_THRESHOLD = 0.5
PHASES = ("inhale", "exhale")
HOLDS = ("hold_in", "hold_out")
# the parameter that holds each detector's warm-up time, if it is not "warmup_s"
WARMUP_PARAM = {"energy": "startup_mute_s"}


def warmup_seconds(meta: dict) -> float:
    """The warm-up time of the detector that wrote a run log, from its header
    (so a --param override of it counts). 0 for a detector with no warm-up."""
    key = WARMUP_PARAM.get(meta.get("detector"), "warmup_s")
    return float((meta.get("params") or {}).get(key, 0.0))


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
        # True segments that overlap no predicted segment of this label at all
        m["missed"] = sum(
            1 for ts_, te in ts
            if not any(min(te, pe_) > max(ts_, ps_) for ps_, pe_ in ps))
        # the raw values are kept so that recordings can be pooled
        m["onset_errs"] = [ps[j][0] - ts[i][0] for i, j in pairs]
        m["offset_errs"] = [ps[j][1] - ts[i][1] for i, j in pairs]
        m["onset_err_s"] = _stats(m["onset_errs"])
        m["offset_err_s"] = _stats(m["offset_errs"])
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
        out[name] = {"n_true": total, "n_missed": missed, "latency_s": _stats(lat),
                     "values": lat}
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
        # frame level only: at segment level, phases that touch would fuse into one
        res["merged"][name] = {
            "frame": frame_metrics(tb, pb, v, dt, {name: 1})["per_label"][name]}
    return res


def score_arrays(truth, ignore, strict, corrected, exclude_start=0.0, dt=DT) -> dict:
    n = len(truth)
    tau = (np.arange(n) + 0.5) * dt
    valid = (tau >= exclude_start) & ~ignore
    Tm = np.where(valid, truth, -1).astype(np.int8)
    Sm = np.where(valid, strict, -1).astype(np.int8)
    return {"scored_s": float(valid.sum()) * dt, "exclude_start_s": exclude_start,
            "strict": score_timeline(truth, strict, valid, dt),
            "corrected": score_timeline(truth, corrected, valid, dt),
            "latency": latency_metrics(Tm, Sm, dt)}


def score_log(log_path, labels_path, exclude_start=None, dt=DT) -> dict:
    """exclude_start None = the detector's warm-up time."""
    log = read_log(log_path)
    if exclude_start is None:
        exclude_start = warmup_seconds(log["meta"])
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
    kinds = [a.get("kind") for a in log["assertions"]]
    res["starts"], res["flips"] = kinds.count("start"), kinds.count("flip")
    return res


# ── pooling several recordings ────────────────────────────────────────────────

def _pool_frame(items: list) -> dict:
    """One label's frame-level entry over several recordings (counts in seconds)."""
    m = prf(*(sum(i[k] for i in items) for k in ("tp", "fp", "fn")))
    m["support_s"] = sum(i["support_s"] for i in items)
    return m


def _pool_segment(items: list) -> dict:
    m = prf(*(sum(i[k] for i in items) for k in ("tp", "fp", "fn")))
    for k in ("n_true", "n_pred", "spurious", "missed"):
        m[k] = sum(i[k] for i in items)
    for raw, stat in (("onset_errs", "onset_err_s"), ("offset_errs", "offset_err_s")):
        m[raw] = [x for i in items for x in i[raw]]
        m[stat] = _stats(m[raw])
    return m


def _pool_timeline(items: list) -> dict:
    out = {}
    for level, pool_one in (("frame", _pool_frame), ("segment", _pool_segment)):
        per = {l: pool_one([i[level]["per_label"][l] for i in items]) for l in LABELS}
        macro, micro = combine(per)
        out[level] = {"per_label": per, "macro": macro, "micro": micro}
    out["confusion"] = np.sum([i["confusion"] for i in items], axis=0).tolist()
    out["merged"] = {name: {"frame": _pool_frame([i["merged"][name]["frame"] for i in items])}
                     for name in items[0]["merged"]}
    return out


def pool_results(results: list, name: str, source: str) -> dict:
    """Combine score_log results of one detector setting into one result of the
    same shape: counts and seconds are added and the statistics are taken over
    all the raw values (nothing is an average of per-recording scores)."""
    latency = {}
    for l in LABELS:
        values = [x for r in results for x in r["latency"][l]["values"]]
        latency[l] = {"n_true": sum(r["latency"][l]["n_true"] for r in results),
                      "n_missed": sum(r["latency"][l]["n_missed"] for r in results),
                      "latency_s": _stats(values), "values": values}
    out = {k: sum(r[k] for r in results) for k in ("scored_s", "duration_s", "starts", "flips")}
    out.update(name=name, source=source, detector=results[0]["detector"],
               exclude_start_s=results[0]["exclude_start_s"], latency=latency,
               strict=_pool_timeline([r["strict"] for r in results]),
               corrected=_pool_timeline([r["corrected"] for r in results]))
    return out


# ── summary (inhale + exhale), the table both scripts print ───────────────────

def summarize(res: dict) -> dict:
    """The headline numbers of one result (single recording or pooled)."""
    def f1(tl, level, labels):
        per = res[tl][level]["per_label"]
        return prf(*(sum(per[l][k] for l in labels) for k in ("tp", "fp", "fn")))["f1"]

    def count(labels, key):
        return int(sum(res["strict"]["segment"]["per_label"][l][key] for l in labels))

    def median(labels):
        values = [x for l in labels for x in res["latency"][l]["values"]]
        return float(np.median(values)) if values else NAN

    def total(labels, key):
        return int(sum(res["latency"][l][key] for l in labels))

    def missed(labels):                  # strict timeline, segment overlap (as spurious)
        return count(labels, "missed")

    scored, starts = res["scored_s"], res["starts"]
    spurious = count(PHASES, "spurious")
    s = {
        "seg_f1_strict": f1("strict", "segment", PHASES),
        "seg_f1_corr": f1("corrected", "segment", PHASES),
        "frame_f1_corr": f1("corrected", "frame", PHASES),
        "fp_strict": count(PHASES, "fp"),
        "spur_strict": spurious,
        "spur_per_min": spurious / (scored / 60.0) if scored > 0 else NAN,
        "lat_inhale": median(("inhale",)), "lat_exhale": median(("exhale",)),
        "missed": missed(PHASES),
        "n_true_phases": total(PHASES, "n_true"),
        "flips_per_100": 100.0 * res["flips"] / starts if starts else NAN,
        "scored_s": scored,
        "has_holds": total(HOLDS, "n_true") > 0,
    }
    if s["has_holds"]:
        s["hold_f1"] = f1("strict", "segment", HOLDS)
        s["hold_f1_corr"] = f1("corrected", "segment", HOLDS)
        s["lat_hold"] = median(HOLDS)
        s["hold_missed"] = missed(HOLDS)
    return s


def _n(x, nd=3, w=7):
    return "-".rjust(w) if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:{w}.{nd}f}"


def format_table(title: str, items: list) -> str:
    """items: [(row label, summarize() result)]"""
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


def write_report(path: str, header: list, body: str, tag: str) -> None:
    """Save a report under `header`, a list of (name, value) saying what produced it."""
    lines = [f"{k + ':':<15}{v}" for k, v in header]
    lines.append(f"{'run at:':<15}{datetime.now():%Y-%m-%d %H:%M:%S}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n" + body + "\n")
    print(f"[{tag}] wrote {path}", file=sys.stderr)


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
    W = 28          # first column of the frame and segment tables; fits every row label
    L = []
    source = res.get("source") or (f"log: {os.path.basename(res['log'])}  |  "
                                   f"labels: {os.path.basename(res['labels'])}")
    L.append(f"=== {res.get('name', res['detector'])}  |  {source}")
    L.append(f"    scoring from t = {res['exclude_start_s']:g} s; "
             f"{res['scored_s']:.1f} s scored of {res['duration_s']:.1f} s")
    L.append("")
    L.append(format_table("SUMMARY, inhale + exhale (holds in their own columns)",
                          [(res["detector"], summarize(res))]))
    for tl, title in (("strict", "STRICT REALTIME timeline (late recognition counts)"),
                      ("corrected", "CORRECTED timeline (final belief)")):
        r = res[tl]
        L.append("")
        L.append(f"--- {title}")
        L.append(f"{'Frame level':<{W}}{'support_s':>9} {'prec':>6} {'rec':>6} "
                 f"{'F1':>6} {'IoU':>6}")
        fm = r["frame"]
        merged = [(name, mm["frame"]) for name, mm in r["merged"].items()]
        for name, m in [*fm["per_label"].items(), ("macro (4 labels)", fm["macro"]),
                        ("micro (pooled)", fm["micro"]), *merged]:
            support = f"{m['support_s']:9.1f}" if "support_s" in m else " " * 9
            L.append(f"{'  ' + name:<{W}}{support} {_f(m['precision'])} "
                     f"{_f(m['recall'])} {_f(m['f1'])} {_f(m['iou'])}")
        L.append("")
        title = f"Segment level (IoU >= {IOU_THRESHOLD:g})"
        L.append(f"{title:<{W}}{'true':>6}{'pred':>6}{'TP':>5}{'FP':>5}{'FN':>5}{'spur':>6}{'miss':>5} "
                 f"{'prec':>6} {'rec':>6} {'F1':>6}  onset err s (median [IQR])")
        sm = r["segment"]
        for name, m in [*sm["per_label"].items(), ("macro (4 labels)", sm["macro"]),
                        ("micro (pooled)", sm["micro"])]:
            counted = "n_true" in m          # macro / micro rows have no counts
            counts = (f"{m['n_true']:6d}{m['n_pred']:6d}{int(m['tp']):5d}{int(m['fp']):5d}"
                      f"{int(m['fn']):5d}{m['spurious']:6d}{m['missed']:5d}") if counted else " " * 38
            onset = f"  {_err(m['onset_err_s'])}" if counted else ""
            L.append(f"{'  ' + name:<{W}}{counts} {_f(m['precision'])} "
                     f"{_f(m['recall'])} {_f(m['f1'])}{onset}")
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
    L.append("  label                 true  missed   median   [IQR]            mean")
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
    if len({res["exclude_start_s"] for res in results}) > 1:
        L.insert(1, "note: scored from different start times ("
                 + ", ".join(f"{r['detector']} {r['exclude_start_s']:g} s" for r in results)
                 + "); use --exclude-start for the same span")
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
    L.append(format_table("SUMMARY, inhale + exhale (holds in their own columns)",
                          [(res["detector"], summarize(res)) for res in results]))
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
    ap.add_argument("--exclude-start", type=float, metavar="SECONDS",
                    help="ignore the first SECONDS of the recording for every "
                         "detector (default: each detector's warm-up time)")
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
