"""Figures for the final report, from the frozen test traces and their analysis outputs.

Reads (all produced by earlier commands, see docs/experiment_log.md §1):
  runs/test-detection/detection_ci.csv, prevalence.csv     (experiments/detection.py)
  runs/test-report-{1,2,3}/s4_curve.csv, outcomes.csv       (experiments/report.py)
  runs/test-{1,2,3}.jsonl, runs/abl/n{3,8}-{1,2,3}.jsonl     (raw traces, for the diversity figure)
Writes PDF (vector, for LaTeX) and PNG previews to --out (default report/figures).

  bash hpc/py.sh experiments/paper_figures.py --runs runs --out report/figures
"""
import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Reference categorical palette (light mode), fixed order; see the dataviz method:
# slot 1 blue, 2 orange, 3 aqua, 4 yellow, 5 magenta. Text stays in neutral inks.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GRAY, INK, INK2 = "#9c9c9c", "#191919", "#666666"
STRATEGY_NAMES = {"S1": "S1 always ask", "S2": "S2 self-judgment", "S3": "S3 taxonomy",
                  "S4": "S4 exec. disagreement", "S5-AND": "S5-AND", "S5-OR": "S5-OR"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COLUMN = 3.4  # IEEE single-column width in inches


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


def tradeoff(runs, out):
    """Precision vs unnecessary asks on clear questions, with 95% bootstrap CIs and the S4 k sweep."""
    ci = pd.read_csv(runs / "test-detection/detection_ci.csv").set_index("strategy")
    curves = [pd.read_csv(runs / f"test-report-{r}/s4_curve.csv") for r in (1, 2, 3)]
    sweep = pd.concat(curves).groupby("k")[["precision", "unnecessary_on_clear"]].mean().dropna()
    fig, ax = plt.subplots(figsize=(COLUMN, 2.6))
    ax.plot(sweep.unnecessary_on_clear, sweep.precision, "--", color=BLUE, linewidth=1.2, zorder=1)
    for k, r in sweep.iterrows():
        if k != 5:
            ax.annotate(f"k={k}", (r.unnecessary_on_clear, r.precision), xytext=(4, 2),
                        textcoords="offset points", fontsize=6.5, color=INK2)
    # Short labels; the caption spells out the strategies.
    offsets = {"S1": (0, 8, "center"), "S2": (-7, -10, "right"), "S3": (8, -10, "left"),
               "S4": (8, 5, "left"), "S5-AND": (-8, 5, "right"), "S5-OR": (6, 6, "left")}
    for s, (dx, dy, ha) in offsets.items():
        if s not in ci.index:
            continue
        r = ci.loc[s]
        color = BLUE if s == "S4" else GRAY
        ax.errorbar(r.unnecessary_on_clear, r.precision,
                    xerr=[[r.unnecessary_on_clear - r.unnecessary_on_clear_lo], [r.unnecessary_on_clear_hi - r.unnecessary_on_clear]],
                    yerr=[[r.precision - r.precision_lo], [r.precision_hi - r.precision]],
                    fmt="o", ms=5, color=color, ecolor=color, elinewidth=0.9, capsize=1.5,
                    markeredgecolor="white", markeredgewidth=1, zorder=3)
        ax.annotate(s + (" (k=5)" if s == "S4" else ""), (r.unnecessary_on_clear, r.precision),
                    xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=6.8, color=INK)
    ax.set(xlabel="Unnecessary questions (share of clear questions asked)", ylabel="Precision of asking",
           xlim=(0, 1), ylim=(0.45, 0.8))
    save(fig, out, "tradeoff")


def outcomes(runs, out):
    """Where each item ends up, averaged over runs: share of the 300 test items."""
    frames = [pd.read_csv(runs / f"test-report-{r}/outcomes.csv") for r in (1, 2, 3)]
    df = pd.concat(frames).groupby(["strategy", "outcome"])["items"].mean().unstack(fill_value=0)
    order = ["S0", "S4", "Oracle-ask"]
    df = df.reindex(order).fillna(0)
    df = df.div(df.sum(axis=1), axis=0)
    groups = [  # (label, outcome columns, color)
        ("Correct", ["correct"], BLUE),
        ("Wrong default (did not ask)", ["wrong_largest_cluster"], ORANGE),
        ("Asked; user picked wrong / none", ["selected_wrong_result", "no_option_selected"], YELLOW),
        ("Intended result not among candidates", ["target_result_missing"], AQUA),
        ("No usable candidate / refused", ["no_usable_candidate", "answerable_refused",
                                           "unanswerable_passed_gate", "unanswerable_refused"], GRAY),
    ]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.75))
    left = pd.Series(0.0, index=order)
    for label, cols, color in groups:
        width = df[[c for c in cols if c in df]].sum(axis=1) if any(c in df for c in cols) else left * 0
        ax.barh(order, width, left=left, color=color, edgecolor="white", linewidth=1, height=0.62, label=label)
        for s in order:
            if width[s] >= 0.06:
                ax.text(left[s] + width[s] / 2, s, f"{width[s]:.0%}", ha="center", va="center", fontsize=6.5,
                        color="white" if color in (BLUE, ORANGE) else INK)
        left += width
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Share of test items (mean of 3 runs)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.42), ncol=2, frameon=False, handlelength=1, columnspacing=1)
    save(fig, out, "outcomes")


def diversity(runs, out):
    """Candidate diversity and target coverage as N grows (k = N), mean over 3 runs."""
    paths = {3: "abl/n3-{}.jsonl", 5: "test-{}.jsonl", 8: "abl/n8-{}.jsonl"}
    rows = []
    for n, pat in paths.items():
        for r in (1, 2, 3):
            R = [json.loads(line) for line in open(runs / pat.format(r), encoding="utf8")]
            amb = [e for e in R if e["group"].startswith("ambiguous")]
            clr = [e for e in R if e["group"] == "clear"]
            rows.append({"N": n,
                         "Clear: intended result covered": st.mean(bool(e["target_covered"]) for e in clr),
                         "Ambiguous: intended result covered": st.mean(bool(e["target_covered"]) for e in amb),
                         "Ambiguous: all candidates agree": st.mean(len(e["groups"]) == 1 for e in amb if e["groups"]),
                         "clusters": st.mean(len(e["groups"]) for e in R if e["groups"])})
    t = pd.DataFrame(rows).groupby("N").mean()
    t.to_csv(out / "diversity.csv") if out.exists() else None
    fig, ax = plt.subplots(figsize=(COLUMN, 2.2))
    for col, color in [("Clear: intended result covered", BLUE), ("Ambiguous: intended result covered", ORANGE),
                       ("Ambiguous: all candidates agree", AQUA)]:
        ax.plot(t.index, t[col], "-o", color=color, ms=5, markeredgecolor="white", markeredgewidth=1, label=col)
    ax.legend(loc="lower left", frameon=False)
    ax.set(xticks=list(t.index), xlabel="Candidates per question (N)", ylabel="Share of items", ylim=(0, 1),
           xlim=(2.6, 8.4))
    save(fig, out, "diversity")
    return t


def prevalence(runs, out):
    """F1 if ambiguous questions were a share pi of traffic (clear items reweighted)."""
    p = pd.read_csv(runs / "test-detection/prevalence.csv")
    fig, ax = plt.subplots(figsize=(COLUMN, 2.2))
    for s, color in [("S1", ORANGE), ("S2", AQUA), ("S4", BLUE)]:
        d = p[p.strategy == s].sort_values("prevalence")
        ax.fill_between(d.prevalence, d.f1_lo, d.f1_hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(d.prevalence, d.f1, "-o", color=color, ms=4, markeredgecolor="white", markeredgewidth=0.8,
                label=STRATEGY_NAMES[s])
    ax.legend(loc="upper left", frameon=False)
    ax.axvline(0.5, color=INK2, linewidth=0.8, linestyle=":")
    ax.text(0.49, 0.06, "benchmark\nshare", ha="right", fontsize=6.3, color=INK2)
    ax.set(xlabel="Share of ambiguous questions in traffic", ylabel="F1 of asking", xlim=(0.08, 0.52), ylim=(0, 0.75),
           xticks=[0.1, 0.2, 0.3, 0.4, 0.5])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    save(fig, out, "prevalence")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("report/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tradeoff(a.runs, a.out)
    outcomes(a.runs, a.out)
    print(diversity(a.runs, a.out).round(3).to_string())
    prevalence(a.runs, a.out)
    print("wrote", sorted(p.name for p in a.out.glob("*.pdf")))
