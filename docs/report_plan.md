# Plan to the final deadline (Dec 15, 2026)

Grade weights (course deliverables doc): presentation 30%, demo 30%, GitHub repository 15%, final report 15%, proposal 10% (done). Late submissions get zero.

## What exists now
- Main experiment, significance tests, detection-metric CIs, error decomposition, ablations, per-reading follow-up: done, recorded in `docs/experiment_log.md` §7–§9.
- `report/main.tex` + `report/refs.bib`: full draft in the IEEE conference template (course recommendation), every number taken from the experiment log. Open items are marked in red `\todo{}`.
- `experiments/paper_figures.py`: the four report figures from the test traces.

## Steps

| When | Who | Step |
| --- | --- | --- |
| Nov 30 | Qikai | Generate figures on HPC and save the analysis outputs to `results/` (commands below); open the draft on Overleaf |
| Nov 30 – Dec 1 | Yushu | Build `data/practiq_bank.jsonl` from Spider train (`make_bank.py`), upload to HPC `repo/data/`; fill `source_category` for the 20 items that lack it; give `practiq-b5-amb-01`'s second reading at least one matching row |
| Dec 1 – 2 | Qikai | Run PRACTIQ (3 runs, frozen config, ~1–2 jobs); aggregate with `aggregate.py --k 5` and `report.py` |
| Dec 2 – 4 | Yushu | PRACTIQ results + error analysis into report §V-E and the experiment log |
| Dec 2 – 5 | both | Check every reference in `refs.bib` against the paper's own page; read the related work we cite (at least abstracts + the parts we claim) |
| Dec 3 | both | Fill `docs/TA_feedback.md` rows 1–2 (proposal discussion) and the report's *Addressing TA Feedback* and *Team Contributions* |
| Dec 3 – 8 | owner TBD | Demo: Streamlit app (`demo/app.py`) on the shared `src/` pipeline; confirm it runs from the README on a fresh clone; record a fallback video in case HPC is unavailable during the presentation |
| Dec 5 – 10 | both | Presentation slides (problem, RQs, method, Table II, Fig. 1, Fig. 3, diversity finding, limitations); rehearse to the time limit. **Check the sign-up sheet for the date** |
| Dec 8 – 12 | Qikai | Repository pass against the rubric: README tutorial (setup, HPC, demo launch, experiment commands, costs as GPU hours), `results/` with metrics and figures, tests green, no secrets, data access instructions in `data/README.md` |
| Dec 12 – 14 | both | One editing pass over the whole report so it reads as one document; compile; final check of numbers against the log |
| Dec 15 | — | Submit report + repository link |

Before making the repository public (if required): AMBROSIA must not be redistributed (already gitignored); check PRACTIQ's licence before keeping `data/practiq/` in the repo.

## Commands

Figures and result tables (CPU, on HPC, from the repo root):

```bash
bash hpc/py.sh experiments/paper_figures.py --runs runs --out report/figures
mkdir -p results/ambrosia_test
cp runs/test-agg/*.csv runs/test-detection/*.csv results/ambrosia_test/
cp runs/abl-agg/all.csv results/ambrosia_test/ablations.csv
for r in 1 2 3; do mkdir -p results/ambrosia_test/run-$r && cp runs/test-report-$r/*.csv results/ambrosia_test/run-$r/; done
git add report/figures results/ambrosia_test && git commit -m "Report figures and AMBROSIA test result tables" && git push
```

These are aggregate metrics and figures only (no AMBROSIA questions or SQL), so they can be committed.

PRACTIQ transfer run (after the bank is uploaded):

```bash
B="--mode live --data data/practiq/test.jsonl --icl retrieved --bank data/practiq_bank.jsonl --gen-style enumerate --resume"
for r in 1 2 3; do echo "experiments/collect.py $B --run $r --out runs/practiq-$r.jsonl"; done > runs/practiq.cmds
j=$(PARALLEL=1 sbatch --parsable hpc/run_live.sbatch --batch runs/practiq.cmds)
PARALLEL=1 sbatch --dependency=afterany:$j hpc/run_live.sbatch --batch runs/practiq.cmds
# when runs/practiq-{1,2,3}.jsonl each have 80 lines:
bash hpc/py.sh experiments/aggregate.py runs/practiq-1.jsonl runs/practiq-2.jsonl runs/practiq-3.jsonl --k 5 --out runs/practiq-agg
for r in 1 2 3; do bash hpc/py.sh experiments/report.py runs/practiq-$r.jsonl --k 5 --out runs/practiq-report-$r; done
```
