"""Uncertainty for the ask/don't-ask decision, pooled over independent runs.

Two analyses on frozen test traces (no new model calls):
  1. Paired cluster bootstrap of detection metrics (precision, recall, F1, ask rate,
     unnecessary asks on clear questions) and of each strategy's difference from a
     reference strategy (default S4). Databases are resampled with replacement and
     the same resample is applied to every run and strategy, so comparisons are paired.
     Each metric is computed per run and then averaged over runs.
  2. Prevalence reweighting: precision and F1 if ambiguous questions made up a share
     pi of the traffic instead of the benchmark's share. Clear questions get weight
     (1-pi)/pi * n_ambiguous/n_clear; recall does not depend on pi. This is a
     secondary analysis; the unweighted benchmark numbers stay the primary result.

Usage:
  python experiments/detection.py runs/test-1.jsonl runs/test-2.jsonl runs/test-3.jsonl \
      --k 5 --out runs/test-detection
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import argparse
import warnings

import numpy as np
import pandas as pd

from aggregate import checked_runs
from report import predictions

# S0 never asks, so its precision is undefined; silence the all-NaN warnings it causes.
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*(empty slice|All-NaN).*")

METRICS = ("precision", "recall", "f1", "ask_rate", "unnecessary_on_clear")
COUNTS = ("tp", "asked", "pos", "neg", "fp", "items", "asked_all", "clear", "clear_asked")


def db_counts(frames):
    """Per (run, strategy, database) counts. Returns strategies, dbs, array [R,S,D,C]."""
    strategies = sorted(set.intersection(*(set(f.strategy) for f in frames)))
    dbs = sorted(set.union(*(set(f.db_id) for f in frames)))
    arr = np.zeros((len(frames), len(strategies), len(dbs), len(COUNTS)))
    for r, f in enumerate(frames):
        f = f.assign(ask=f.ask.astype(bool))
        lab = f.label.notna()
        true = f.label.where(lab, False).astype(bool)
        g = pd.DataFrame({
            "strategy": f.strategy, "db_id": f.db_id,
            "tp": lab & true & f.ask, "asked": lab & f.ask, "pos": lab & true,
            "neg": lab & ~true, "fp": lab & ~true & f.ask, "items": 1,
            "asked_all": f.ask, "clear": f.group == "clear",
            "clear_asked": (f.group == "clear") & f.ask,
        }).groupby(["strategy", "db_id"])[list(COUNTS)].sum()
        g = g.reindex(pd.MultiIndex.from_product([strategies, dbs]), fill_value=0)
        arr[r] = g.to_numpy(float).reshape(len(strategies), len(dbs), len(COUNTS))
    return strategies, dbs, arr


def metrics(c, prevalence=None):
    """c: [..., C] summed counts. Returns dict of metric arrays (NaN where undefined)."""
    get = {name: c[..., i] for i, name in enumerate(COUNTS)}
    tp, fp, pos, neg = get["tp"], get["fp"], get["pos"], get["neg"]
    with np.errstate(invalid="ignore", divide="ignore"):
        if prevalence is not None:
            fp = fp * (1 - prevalence) / prevalence * pos / neg
        precision = tp / (tp + fp)
        recall = tp / pos
        f1 = 2 * tp / (tp + fp + pos)
        return {"precision": np.where(tp + fp > 0, precision, np.nan),
                "recall": recall, "f1": f1,
                "ask_rate": get["asked_all"] / get["items"],
                "unnecessary_on_clear": get["clear_asked"] / get["clear"]}


def pooled(arr, weights, prevalence=None):
    """weights [B,D] -> metric arrays [B,S], averaged over runs."""
    summed = np.einsum("bd,rsdc->brsc", weights, arr)
    return {m: np.nanmean(v, axis=1) if v.ndim == 3 else v
            for m, v in metrics(summed, prevalence).items()}


def analyze(frames, boots=2000, ref="S4", prevalences=(0.1, 0.2, 0.3, 0.5), seed=0):
    strategies, dbs, arr = db_counts(frames)
    D = len(dbs)
    weights = np.random.default_rng(seed).multinomial(D, np.full(D, 1 / D), size=boots)
    point = pooled(arr, np.ones((1, D)))
    boot = pooled(arr, weights)
    q = lambda x: np.nanquantile(x, [.025, .975], axis=0)

    rows, diffs = [], []
    r = strategies.index(ref) if ref in strategies else None
    for s, name in enumerate(strategies):
        row = {"strategy": name}
        for m in METRICS:
            lo, hi = q(boot[m][:, s])
            row.update({m: point[m][0, s], f"{m}_lo": lo, f"{m}_hi": hi})
        rows.append(row)
        if r is None or s == r or name in ("S0", "Oracle-ask"):
            continue
        d = {"a": ref, "b": name}
        for m in METRICS:
            delta = boot[m][:, r] - boot[m][:, s]
            lo, hi = q(delta)
            d.update({m: point[m][0, r] - point[m][0, s], f"{m}_lo": lo, f"{m}_hi": hi,
                      f"{m}_excludes_0": bool(lo > 0 or hi < 0)})
        diffs.append(d)

    prev = []
    for pi in prevalences:
        pt = pooled(arr, np.ones((1, D)), pi)
        bt = pooled(arr, weights, pi)
        for s, name in enumerate(strategies):
            if name == "S0":
                continue
            entry = {"prevalence": pi, "strategy": name}
            for m in ("precision", "recall", "f1"):
                lo, hi = q(bt[m][:, s])
                entry.update({m: pt[m][0, s], f"{m}_lo": lo, f"{m}_hi": hi})
            prev.append(entry)
    return pd.DataFrame(rows), pd.DataFrame(diffs), pd.DataFrame(prev)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("traces", type=Path, nargs="+")
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--boots", type=int, default=2000)
    p.add_argument("--ref", default="S4")
    args = p.parse_args()
    frames = [predictions(records, args.k) for records in checked_runs(args.traces)]
    ci, diffs, prev = analyze(frames, args.boots, args.ref)
    args.out.mkdir(parents=True, exist_ok=True)
    ci.to_csv(args.out/"detection_ci.csv", index=False)
    diffs.to_csv(args.out/"detection_diff_vs_ref.csv", index=False)
    prev.to_csv(args.out/"prevalence.csv", index=False)
    fmt = lambda df, cols: df[cols].round(3).to_string(index=False)
    print("== Detection metrics, mean over runs, 95% DB-cluster bootstrap CI")
    print(fmt(ci, ["strategy", "precision", "precision_lo", "precision_hi", "recall",
                   "f1", "f1_lo", "f1_hi", "unnecessary_on_clear"]))
    print(f"\n== {args.ref} minus each strategy (CI excluding 0 marked True)")
    print(fmt(diffs, ["a", "b", "precision", "precision_lo", "precision_hi", "precision_excludes_0",
                      "unnecessary_on_clear", "unnecessary_on_clear_lo", "unnecessary_on_clear_hi",
                      "f1", "f1_lo", "f1_hi", "f1_excludes_0"]))
    print("\n== Precision / F1 if ambiguous questions were a share pi of traffic (secondary)")
    print(fmt(prev, ["prevalence", "strategy", "precision", "recall", "f1", "f1_lo", "f1_hi"]))
