"""Score one independent run; compare policies on the same questions."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from agent import decision, STRATEGIES
from collect import read_lines


CONFIG_FIELDS = ("mode", "n", "rounds", "icl", "gen_style", "generation_only", "previews",
                 "model", "user_model", "bank_digest")


def configuration(e):
    return tuple(e.get(key) for key in CONFIG_FIELDS)


def validate_run(records):
    if not records or len({e["id"] for e in records}) != len(records):
        raise ValueError("Supply one nonempty run with unique IDs per file")
    if len({(configuration(e), e["run"]) for e in records}) != 1:
        raise ValueError("Mixed configurations or run IDs in one file")
    expected = {e.get("expected_items") for e in records}
    if expected != {None} and expected != {len(records)}:
        raise ValueError("Incomplete collection or inconsistent expected item count")


def score(e, strategy, k):
    sizes = [len(g) for g in e["groups"]]
    if strategy == "Oracle-ask":
        ask = bool(sizes and e["label"] is True)
    else:
        ask = decision(strategy, sizes, k, e["judge"]["S2"], e["judge"]["S3"])
    stages = [e["stages"]["shared"]]
    if sizes and strategy == "S2":
        stages.append(e["stages"]["S2"])
    if sizes and strategy in {"S3","S5-AND","S5-OR"}:
        stages.append(e["stages"]["S3"])
    machine_time = sum(s["seconds"] for s in stages)
    if ask:
        stages.append(e["stages"]["choose"])
    usd = [s["usd"] for s in stages]
    correct = e["asked_hit"] if ask else e["default_hit"]
    outcome = "correct"
    if correct is None:
        outcome = "unanswerable_refused" if e["status"] == "unanswerable" else "unanswerable_passed_gate"
    elif not correct:
        if e["status"] == "unanswerable":
            outcome = "answerable_refused"
        elif e["status"] == "generation_failed":
            outcome = "no_usable_candidate"
        elif not e["target_covered"]:
            outcome = "target_result_missing"
        elif not ask:
            outcome = "wrong_largest_cluster"
        else:
            outcome = "no_option_selected" if e["choice"] < 0 else "selected_wrong_result"
    return {"id":e["id"], "db_id":e["db_id"], "domain":e["domain"], "group":e["group"],
            "pair_id":e.get("pair_id"), "source_category":e.get("source_category"),
            "surviving_candidates":sum(sizes), "result_clusters":len(sizes),
            "largest_cluster":max(sizes, default=0),
            "strategy":strategy, "label":e["label"], "ask":int(ask), "k":k,
            "correct":correct, "outcome":outcome,
            "gold_coverage":e["gold_coverage"], "abstained":e["status"] == "unanswerable",
            "failed":e["status"] == "generation_failed", "agent_s":machine_time,
            "seconds":sum(s["seconds"] for s in stages), "usd":None if None in usd else sum(usd)}


def summarize(df):
    det = df[df.label.notna()]
    true = det.label.astype(bool)
    asked = det.ask.astype(bool)
    tp = (true & asked).sum()
    def div(a,b):
        return a/b if b else np.nan
    return {"items":len(df),"labeled":len(det),"answerable":df.correct.count(),
            "precision":div(tp,asked.sum()), "recall":div(tp,true.sum()),
            "f1":div(2*tp,asked.sum()+true.sum()), "ask_rate":df.ask.mean(),
            "unnecessary_on_clear":df[df.group=="clear"].ask.mean(),
            "ex":pd.to_numeric(df.correct).mean(), "coverage":df.gold_coverage.mean(),
            "unanswerable_recall":df[df.group=="unanswerable"].abstained.mean(),
            "gen_failure_rate":df.failed.mean(),"agent_s_p50":df.agent_s.median(),
            "agent_s_p95":df.agent_s.quantile(.95),
            "end_s_p50":df.seconds.median(),"end_s_p95":df.seconds.quantile(.95),
            "usd_per_input":df.usd.mean() if df.usd.notna().all() else np.nan}


def paired_tests(df, out):
    correct = df.dropna(subset=["correct"]).pivot(index="id",columns="strategy",values="correct")
    pairs = []
    for a,b in combinations([s for s in STRATEGIES if s in correct],2):
        x,y = correct[a].astype(bool),correct[b].astype(bool)
        ab,ba = int((x & ~y).sum()),int((~x & y).sum())
        p = binomtest(ab,ab+ba,.5).pvalue if ab+ba else 1.
        pairs.append({"a":a,"b":b,"a_only":ab,"b_only":ba,"p":p})
    prev = 0.
    for rank,row in enumerate(sorted(pairs,key=lambda r:r["p"])):
        prev = max(prev,min(1.,(len(pairs)-rank)*row["p"]))
        row["p_holm"] = prev
    pd.DataFrame(pairs).to_csv(out/"mcnemar.csv",index=False)


def gain_intervals(df, out, boots=1000):
    # Paired difference in EX versus S0. Resample whole databases with replacement.
    ans = df.dropna(subset=["correct"]).copy()
    if ans.empty:
        return
    ans["correct"] = ans.correct.astype(int)
    wins = ans.pivot_table(index="db_id",columns="strategy",values="correct",aggfunc="sum")
    counts = ans[ans.strategy=="S0"].groupby("db_id").size().reindex(wins.index)
    weights = np.random.default_rng(42).multinomial(len(wins), np.full(len(wins),1/len(wins)), size=boots)
    diff = wins.sub(wins.S0,axis=0)
    gains = (weights @ diff.to_numpy()) / (weights @ counts.to_numpy())[:,None]
    bounds = pd.DataFrame(np.quantile(gains,[.025,.975],axis=0).T,columns=["lo","hi"],index=wins.columns)
    bounds.to_csv(out/"ex_gain_vs_s0_ci.csv")


def predictions(records, k):
    validate_run(records)
    if not 1 <= k <= records[0]["n"]:
        raise ValueError("Use k between 1 and N")
    policies = ("S0",) if records[0]["generation_only"] else (*STRATEGIES,"Oracle-ask")
    # Unknown gold labels cannot support an oracle decision. Exclude these rows from oracle summaries.
    scored = [score(e,s,k) for e in records for s in policies
              if s!="Oracle-ask" or e["group"]!="ambiguous_unknown"]
    return pd.DataFrame(scored)


def paired_controls(df):
    controls = df[df.pair_id.notna()]
    keys = ["db_id", "pair_id", "strategy"]
    columns = [*keys, "id", "ask", "correct"]
    originals = controls[controls.group.str.startswith("ambiguous")][columns]
    rewrites = controls[controls.group == "clear"][columns]
    pairs = originals.merge(rewrites, on=keys, suffixes=("_original", "_rewrite"),
                            validate="one_to_one")
    pairs["ask_change"] = pairs.ask_rewrite - pairs.ask_original
    pairs["ex_change"] = pairs.correct_rewrite.astype(int) - pairs.correct_original.astype(int)
    return pairs


def make_report(records, k, out):
    df = predictions(records, k)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out/"predictions.csv",index=False)
    df.groupby(["strategy", "outcome"]).size().to_csv(out/"outcomes.csv", header=["items"])
    for grouping,filename in [(["strategy"],"summary"),(["strategy","group"],"categories"),(["strategy","domain"],"domains")]:
        entries = []
        for key,g in df.groupby(grouping):
            key = key if isinstance(key, tuple) else (key,)
            entries.append({**dict(zip(grouping,key)), **summarize(g)})
        pd.DataFrame(entries).to_csv(out/(filename+".csv"),index=False)
    if df.pair_id.notna().any():
        paired_controls(df).to_csv(out/"paired_controls.csv", index=False)
    if not records[0]["generation_only"]:
        sweep = []
        for threshold in range(1, records[0]["n"]+1):
            sub = pd.DataFrame([score(e,"S4",threshold) for e in records])
            sweep.append({"k":threshold, **summarize(sub)})
        pd.DataFrame(sweep).to_csv(out/"s4_curve.csv",index=False)
        paired_tests(df,out)
        gain_intervals(df[df.strategy!="Oracle-ask"],out)
        gains = []
        for s,g in df.groupby("strategy"):
            base = df[(df.strategy=="S0") & df.id.isin(g.id)]
            delta = pd.to_numeric(g.correct).sum() - pd.to_numeric(base.correct).sum()
            entry = {"strategy":s,"extra_correct":delta}
            for col in ["ask","seconds","usd"]:
                extra = g[col].sum()-base[col].sum()
                entry["gain_per_extra_"+col] = delta/extra if extra>0 and g[col].notna().all() and base[col].notna().all() else np.nan
            gains.append(entry)
        pd.DataFrame(gains).to_csv(out/"tradeoffs.csv",index=False)
    print(pd.read_csv(out/"summary.csv")[["strategy","items","ask_rate","ex","f1","end_s_p95"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    p.add_argument("--k",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    make_report(read_lines(args.trace),args.k,args.out)
