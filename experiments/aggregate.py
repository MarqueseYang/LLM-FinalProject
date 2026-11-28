"""Summarize independent runs on a common split, or select S4's k on dev."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import argparse
from pathlib import Path

import pandas as pd

from collect import read_lines
from report import configuration, predictions, score, summarize, validate_run


def checked_runs(paths):
    runs = [read_lines(path) for path in paths]
    if len(runs) < 2:
        raise ValueError("Supply at least two independent runs")
    configs, run_ids = set(), set()
    reference = None
    for records in runs:
        validate_run(records)
        configs.add(configuration(records[0]))
        run_ids.add(records[0]["run"])
        # Legacy traces lack item digests. Compare the available question and gold metadata.
        fields = ("db_id", "domain", "question", "intent", "group", "label", "item_digest", "pair_id")
        items = {e["id"]: tuple(e.get(key) for key in fields) for e in records}
        if reference is not None and items != reference:
            raise ValueError("Runs must contain the same items and annotations")
        reference = items
    if len(configs) != 1 or len(run_ids) != len(runs):
        raise ValueError("Use one configuration and a distinct run ID per file")
    return runs


def aggregate(runs, k, out):
    tune = k is None
    if tune and runs[0][0]["generation_only"]:
        raise ValueError("Threshold selection needs full development runs")
    rows = []
    for records in runs:
        run = records[0]["run"]
        if tune:
            for threshold in range(1, records[0]["n"] + 1):
                df = pd.DataFrame([score(e, "S4", threshold) for e in records])
                rows.append({"run": run, "k": threshold, **summarize(df)})
        else:
            for strategy, df in predictions(records, k).groupby("strategy"):
                rows.append({"run": run, "strategy": strategy, "k": k, **summarize(df)})
    per_run = pd.DataFrame(rows)
    keys = ["k"] if tune else ["strategy", "k"]
    grouped = per_run.drop(columns="run").groupby(keys)
    stats = grouped.agg(["mean", "std", "count"])
    stats.columns = ["_".join(col) for col in stats.columns]
    stats = stats.reset_index()
    if tune:
        eligible = stats[stats.f1_count == len(runs)]
        if eligible.empty:
            raise ValueError("No threshold has a defined F1 in every development run")
        best = eligible.sort_values(["f1_mean", "ask_rate_mean", "k"],
                                    ascending=[False, True, True]).iloc[0]
        stats["selected"] = stats.k == best.k
    out.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(out/"per_run.csv", index=False)
    stats.to_csv(out/"across_runs.csv", index=False)
    if tune:
        print(f"Development k = {int(best.k)}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--k", type=int, help="Frozen threshold for evaluation")
    mode.add_argument("--select-dev-k", action="store_true", help="Use development traces only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    aggregate(checked_runs(args.traces), args.k, args.out)
