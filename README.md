# Clarify Before You Query

**Execution-guided clarification for ambiguous Text-to-SQL.**
CSCI-GA 3033-091 (Introduction to LLM-Based Generative AI Systems), NYU, Fall 2026 — final project.

[Watch the demo video (MP4)](docs/demo/clarify_sql_demo.mp4) for a walkthrough of the live and prepared candidate modes.

Natural-language questions to a database are often ambiguous ("How many *large* loans are in default?"). A standard Text-to-SQL system silently picks one reading and may return a confident but wrong answer. This project builds an agent that:

1. checks whether the question is answerable from the schema at all;
2. samples **N** candidate SQL queries, each labeled with the interpretation it assumes;
3. executes every candidate on SQLite (read-only, with time and row limits) and repairs failing or empty queries for up to two rounds;
4. **clusters candidates by execution result**, so different SQL that returns the same answer counts as agreement;
5. decides — using one of several strategies (S0–S5) — whether to answer from the largest cluster or **ask the user a clarifying question** with one option per distinct interpretation (plus a result preview).

We evaluate clarification on [AMBROSIA](https://ambrosia-benchmark.github.io/) (150 ambiguous test questions paired with 150 clear rewrites) and on 80 hand-reviewed [PRACTIQ](https://aclanthology.org/2025.naacl-long.13/) items, including unanswerable questions. We measure answer accuracy, unnecessary questions and latency using open-weight models on NYU HPC.

The [report](report/main.tex) presents the findings. The [experiment log](docs/experiment_log.md) records the configuration choices, and the [results index](results/README.md) links to the tables and available traces.

### Main findings

| AMBROSIA test, mean over 3 runs | Execution accuracy (EX) | Precision of asking | Unnecessary questions on clear inputs |
| --- | --- | --- | --- |
| S0 never ask | 0.508 | — | 0 |
| S2 LLM self-judgment | 0.502 | 0.508 | 0.602 |
| **S4 execution disagreement** | **0.522** | **0.570** | **0.424** |
| Oracle-ask (gold decision label) | 0.534 | 1.000 | 0 |

- **When to ask:** execution disagreement (S4) asks more precisely than LLM self-judgment (+6.2 points, 95% CI [1.2, 11.3]) and asks 17.8 points fewer unnecessary questions [9.1, 26.6].
- **Accuracy on AMBROSIA.** Oracle-ask gains 2.6 percentage points over S0. No pairwise EX difference reaches significance after Holm correction. The candidates miss the intended result for 57% of ambiguous questions and 28% of their clear rewrites. Increasing N to 8 on test and generating SQL separately for each reading on dev both failed to improve coverage.
- **PRACTIQ transfer.** S4 reaches 0.613 EX on the 50 answerable items, compared with 0.513 for S0 and 0.620 for Oracle-ask. S4 asks on 28% of clear questions. The S4 gain over S0 does not reach significance after Holm correction.

---

## Repository layout

```
.
├── src/                 # shared agent logic (used by both the demo and the experiments)
│   ├── agent.py         # candidate generation, repair loop, verification, strategies S0–S5, clarification options
│   ├── db.py            # read-only SQLite, SQLGlot parsing, timeouts, result equivalence, clustering
│   ├── models.py        # chat-completions client, Pydantic output schemas, prompts, token/cost logging
│   └── fixtures.py      # builds the two demo databases + offline (no-API) model outputs
├── demo/
│   ├── app.py           # Streamlit UI: candidates, execution history, clusters, clarification, answer
│   └── sample_inputs.json
├── experiments/
│   ├── collect.py       # run the agent once per item -> immutable evidence JSONL
│   ├── report.py        # replay all strategies on the same evidence -> metrics, tests, curves
│   ├── figures.py       # trade-off plots for one run
│   ├── aggregate.py     # mean/std across runs; selects k on the dev split
│   ├── detection.py     # paired database-bootstrap CIs for decision metrics; prevalence reweighting
│   ├── paper_figures.py # the four report figures
│   ├── followup.py      # hide-previews ablation; export interactions for human audit
│   ├── import_practiq.py# convert official PRACTIQ stage-2 output (run in the PRACTIQ env)
│   ├── import_ambrosia.py# convert AMBROSIA (ambiguous question + clear rewrite pairs, dev/test by database)
│   ├── split.py         # dev/test split, grouped by source database
│   └── make_bank.py     # few-shot example bank from the Spider training set
├── tests/               # unit tests, demo smoke tests, live-mode test against a mock LLM server
├── data/                # demo databases, 80 reviewed PRACTIQ items; AMBROSIA instructions in data/README.md
├── results/             # ambrosia_test/ (main), practiq_test/ (transfer, with traces), demo_smoke/
├── report/              # final report (IEEE LaTeX), refs.bib, figures/
├── docs/                # experiment log, report plan, TA feedback
├── hpc/                 # NYU HPC setup script, sbatch job, CPU helper (see hpc/README.md)
├── requirements.txt
└── .env.example
```

## Strategies compared

All strategies share **the same candidates** for a given item and run, so differences come only from the ask/answer decision.

| ID | Decision rule |
| --- | --- |
| S0 | Never ask; answer from the largest result cluster (baseline). |
| S1 | Always ask (when the question is answerable and candidates exist). |
| S2 | LLM self-judgment: "should I ask?" |
| S3 | LLM judgment guided by an ambiguity taxonomy (column, value, vague filter, time range, aggregation, ordering). |
| S4 | **Execution consensus**: ask when the largest cluster has fewer than *k* votes. |
| S5-AND / S5-OR | Combine S3 and S4. |
| Oracle-ask | Ask when a usable candidate exists and the gold label calls for clarification. The simulated user chooses from the same options as in the other strategies. |

---

## 1. Setup

> **NYU HPC (GPU, open-source models):** see [`hpc/README.md`](hpc/README.md). The main experiments run there with vLLM-served models instead of a paid API.

**Prerequisites:** Python 3.11 or 3.12. SQLite ships with Python. No GPU, Docker, or database server is needed.

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then build the demo databases and run the tests:

```bash
python src/fixtures.py
python -m unittest discover -s tests
```

The tests run offline. Live-mode tests use a local mock server. On Windows with Python 3.12.4, the AMBROSIA importer test fails when `csv.field_size_limit(sys.maxsize)` exceeds the platform's C `long` range. Use the [HPC environment](hpc/README.md) for AMBROSIA imports. The local demo runs on Windows.

## 2. Run the demo

```bash
streamlit run demo/app.py
```

Open the local URL that Streamlit prints. **Prepared candidates (no model)** executes hand-written SQL candidates on the selected SQLite database and needs no API key.

Walkthrough (expected behavior):

1. Domain **banking**, *Prepared candidates (no model)*, strategy **S4**, k = **5** (the experiments' setting) → *Generate candidates*. The largest cluster has 3 votes (< 5), so the agent asks. Choose the second threshold → answer is **2** (the first would give 6).
2. Change k to **3** (same candidates are reused) → the agent answers directly with **6**.
3. Domain **retail**, "very large orders": both readings return **1** on the demo data, so the agent does not need to ask.
4. The credit-score question takes the **unanswerable** branch (the schema has no credit score).
5. Domain **PRACTIQ · singer**, **S4**, **k = 5**: generate candidates for “What are the names of the singers who are not French citizens?” The prepared candidates split 3–2 over `Artist_Name` and `Performer_Name`. Choose `Performer_Name` to see the benchmark's intended answer. The demo queries the reviewed SQLite snapshot for item `practiq-b9-amb-09`.
6. **Live model** mode accepts any English question about the selected database. It needs one OpenAI-compatible endpoint in the `GEN_*` variables (no simulator; you are the user). On S4 the decision depends on the live candidates' execution results.

**Live command-line demo on NYU HPC (the experiments' 32B model).** A laptop with 8 GB of memory is too small for a 7B model with this pipeline. On HPC, open an OOD interactive session with **one GPU** (partition `c12m85-a100-1`), open its terminal, and from the repository root run:

```bash
bash hpc/demo_live.sh            # loads the model (about 5 min the first time), then asks for questions
bash hpc/demo_live.sh web        # same model in the Streamlit page: open https://ood.burst.hpc.nyu.edu/node/<node>/8501/
bash hpc/demo_live.sh stop       # when finished
```

The same pipeline runs in the terminal: candidates, result groups, the decision, numbered options to choose from (you play the user), and the answer. Options of `demo/cli.py` pass through (`--strategy S0`, `--domain retail`, a question as argument). Start it about 10 minutes before presenting and run a warm-up question: Cloud Bursting reclaims GPUs that sit idle for about 20 minutes. `python demo/cli.py --fixed` runs the same flow with prepared candidates, no model needed.

**Live model on a laptop (no GPU server).** Install [Ollama](https://ollama.com), then:

```bash
ollama pull qwen2.5-coder:7b
export GEN_BASE_URL=http://localhost:11434/v1 GEN_API_KEY=ollama GEN_MODEL=qwen2.5-coder:7b
# export GEN_JSON_SCHEMA=0   # only if the server rejects JSON-schema output
streamlit run demo/app.py
```

A 7B model is smaller than the experiments' Qwen2.5-Coder-32B, and the demo uses zero-shot prompting with the default generation prompt, so its asking behaviour is illustrative rather than a reproduction of the reported numbers. On NYU HPC the same app can use the vLLM server started by `hpc/run_live.sbatch` (set `GEN_BASE_URL=http://localhost:8000/v1`).

Sample questions are listed in `demo/sample_inputs.json`.

### Offline evaluation pipeline on demo data

```bash
python experiments/collect.py --out runs/demo_smoke/evidence.jsonl --resume
python experiments/report.py runs/demo_smoke/evidence.jsonl --k 4 --out runs/demo_smoke
python experiments/figures.py runs/demo_smoke
```

Of the five demo items, two have gold readings with different results, one has two readings with the same result, one is clear, and one is unanswerable. With k = 4, S4 asks on two items, and EX is computed over the four answerable items. Use these numbers only to check the installation.

---

## 3. Reproduce the experiments (NYU HPC)

**Hardware and cost.** One job = 2× NVIDIA A100 40 GB on NYU HPC Cloud Bursting (course allocation): Qwen2.5-Coder-32B-Instruct-AWQ (generator, gate, verifier, S2/S3 judge) on GPU 0 and Phi-4 (simulated user) on GPU 1, both served by vLLM. The agent takes about 15 s per question (median; P95 23 s). No paid API is used. One-time setup, the sbatch wrapper and HPC pitfalls (20-minute idle reclaim, held jobs) are in [`hpc/README.md`](hpc/README.md). Every command below runs from the repository root on HPC; `bash hpc/py.sh` runs Python on a CPU node.

**Data.** AMBROSIA is not redistributed; download and import it as described in [`data/README.md`](data/README.md). The PRACTIQ transfer set is committed in `data/practiq/`.

**Step 1 — development (AMBROSIA dev, 20 pairs).** The four-mode ICL comparison selected retrieved examples. The [HPC guide](hpc/README.md#running-experiments) gives the batch command. After importing AMBROSIA, run the selected configuration three times to reproduce the threshold selection (maximum mean dev F1 at k = 5).

```bash
mkdir -p runs
for r in 1 2 3; do sbatch hpc/run_live.sbatch experiments/collect.py --mode live --data data/ambrosia/dev.jsonl \
  --icl retrieved --bank data/ambrosia/train_bank.jsonl --gen-style enumerate --run $r --resume --out runs/dev-$r.jsonl; done
# After all three dev jobs finish
bash hpc/py.sh experiments/aggregate.py runs/dev-{1,2,3}.jsonl --select-dev-k --out runs/dev-selection
```

**Step 2 — main test runs (frozen configuration, 3 runs in one job, chained so a reclaimed node resumes):**

```bash
for r in 1 2 3; do echo "experiments/collect.py --mode live --data data/ambrosia/test.jsonl --icl retrieved --bank data/ambrosia/train_bank.jsonl --gen-style enumerate --run $r --resume --out runs/test-$r.jsonl"; done > runs/test.cmds
j=$(PARALLEL=1 sbatch --parsable hpc/run_live.sbatch --batch runs/test.cmds)
for i in 1 2; do j=$(PARALLEL=1 sbatch --parsable --dependency=afterany:$j hpc/run_live.sbatch --batch runs/test.cmds); done
```

**Step 3 — analysis (CPU).** Run after all three test traces contain 300 items each.

```bash
bash hpc/py.sh experiments/aggregate.py runs/test-1.jsonl runs/test-2.jsonl runs/test-3.jsonl --k 5 --out runs/test-agg
for r in 1 2 3; do bash hpc/py.sh experiments/report.py runs/test-$r.jsonl --k 5 --out runs/test-report-$r; done
bash hpc/py.sh experiments/detection.py runs/test-1.jsonl runs/test-2.jsonl runs/test-3.jsonl --k 5 --out runs/test-detection
```

**Step 4 — ablations.** Change one setting per batch (`--n 3`, `--n 8`, `--rounds 0`, `--rounds 1`, or `--no-previews`). Keep the other Step 2 flags, collect three runs per setting in separate files, and evaluate S4 at k = N. For the diversity figure, save the N = 3 and N = 8 traces as `runs/abl/n3-{1,2,3}.jsonl` and `runs/abl/n8-{1,2,3}.jsonl`. Once those traces and the Step 3 reports are ready, generate all four figures with `bash hpc/py.sh experiments/paper_figures.py --runs runs --out report/figures`. The [experiment log](docs/experiment_log.md) gives the ablation results in §7.6.

**Step 5 — PRACTIQ transfer** (frozen configuration; few-shot bank from Spider train):

```bash
for r in 1 2 3; do echo "experiments/collect.py --mode live --data data/practiq/test.jsonl --bank data/practiq_bank.jsonl --icl retrieved --gen-style enumerate --n 5 --rounds 2 --run $r --resume --out runs/practiq-$r.jsonl"; done > runs/practiq.cmds
PARALLEL=1 sbatch hpc/run_live.sbatch --batch runs/practiq.cmds
```

Then run Step 3's `aggregate.py`, `report.py` and `detection.py` on `runs/practiq-{1,2,3}.jsonl`.

**Exploratory follow-up.** `--gen-style per-reading` (list readings first, then one generation call per reading) was registered with a go/no-go rule and stopped after the dev check (log §9); it was not run on test.

**Other endpoints.** Outside HPC, any OpenAI-compatible endpoint works: copy `.env.example` to `.env`, fill in `GEN_*` and `SIM_*` (the simulator must be a different model family), and load it with `set -a; source .env; set +a`. **Never commit `.env`.**

### Human audit of the simulated user

We sampled 50 of the 53 PRACTIQ run 1 interactions that had clarification options (job 57012, random seed 42). The audit compared each option’s label, assumptions and result preview with the private intent, using the original question when the intent was blank. Every acceptable option was recorded, with -1 indicating that none fit. Option design was assessed separately. The simulator’s choice counted as agreement whenever it belonged to the accepted set.

| Reviewed interactions | Simulator agreed with review |
| --- | ---: |
| At least one acceptable option | 30/32 (93.8%) |
| No acceptable option (agreement required choosing `-1`) | 1/18 (5.6%) |
| All interactions | 31/50 (62%) |

In 17 of the 19 disagreements, the simulator selected an option when none fit. The reviewer flagged option-design issues in 32/50 interactions (64%), including duplicate choices and labels that concealed a change in the requested column. See the [reviewed annotations](results/audit/practiq_audit_50_reviewed.csv) and the [comparison with simulator choices](results/audit/practiq_audit_50_compared.csv).

To reproduce the sample, run `python experiments/followup.py audit results/practiq_test/traces/run-1.jsonl runs/audit-50.jsonl`.

## 4. Where the results are

- `results/ambrosia_test/`: across-run summary (`across_runs.csv`), decision-metric CIs (`detection_ci.csv`, `detection_diff_vs_ref.csv`), prevalence analysis, ablations (`ablations.csv`), and per-run reports in `run-1..3/`. AMBROSIA traces are not committed (dataset terms).
- `results/practiq_test/` contains across-run summaries, detection and prevalence tables, per-run reports, and per-item traces in `traces/`.
- `report/figures/`: the report's figures (PDF and PNG).
- `docs/experiment_log.md`: frozen configuration, development history, every result table, incidents, and decisions.

### Fair comparison

Each item gets exactly **one** batch of candidates per run, and every strategy is scored on that batch. Judgments and simulated-user choices are cached, so a strategy is charged time and cost only for the steps it actually uses. End-to-end latency is reconstructed from measured calls. We also report agent-only time, because simulator latency is not human waiting time.

---

## 5. Output files of `report.py` and `aggregate.py`

| File | Contents |
| --- | --- |
| `summary.csv`, `categories.csv`, `domains.csv` | Per strategy / category / domain. Precision, recall, and F1 of "needs clarification" on labeled answerable items. Ask rate over all items. Unnecessary-ask rate on clear items. EX on items with a target answer (generation failure counts as wrong). Coverage = share of gold readings produced by at least one candidate. |
| `s4_curve.csv`, `tradeoffs.png` | k = 1…N: precision–recall, EX vs. ask rate, EX vs. median latency. |
| `predictions.csv`, `tradeoffs.csv` | Per-item decisions; extra correct answers per extra question, second, and dollar relative to S0. |
| `mcnemar.csv` | Pairwise exact McNemar tests on answerable items, Holm-corrected within each run. |
| `ex_gain_vs_s0_ci.csv` | 95% CI of the paired EX gain over S0, from a 1000× bootstrap over source databases. |
| `outcomes.csv` | Failure breakdown: refused but answerable, no usable candidate, target reading missing, wrong largest cluster, wrong or rejected option. |
| `per_run.csv`, `across_runs.csv` | From `aggregate.py`: per-run metrics and mean / sample std / count across runs. |

## Implementation notes

- **Result equivalence** (shared by clustering and gold labeling): column count and order matter; aliases are ignored; numbers match within 1e-6. If either query has a top-level `ORDER BY`, rows are compared in order; otherwise they are compared as multisets (duplicates kept). A new member must match **every** member of a cluster.
- **Clarification options** preview only the first three rows. Different interpretations stay separate options even when their results happen to agree.
- **Deterministic tie-breaking:** candidate order is fixed per item. If clusters tie, the one whose representative was generated earliest wins.
- **k is an absolute vote count.** If only 2 of 5 candidates survive, S4 still asks at k = 3. Zero usable candidates is recorded as `generation_failed`. Unanswerable refusals are recorded separately.
- The user can always pick **"None of the above"**. If they reject every option, the agent returns no guess. At most one clarification turn per item.
- **Limits:** queries are killed after about 2 s and fail if they return more than 10,000 rows.

## Known limitations

- **Candidate sampling.** All N candidates come from a **single** generation request, so they are not independent samples and can overstate consensus. On AMBROSIA, extra candidates mostly repeat readings already present (log §7.6); generating one call per reading did not help (log §9).
- **Coverage** measures result matches, and one result can correspond to several business readings. The semantic audit checked intent alignment on 50 interactions from PRACTIQ run 1. Its agreement rate applies only to that sample.
- The **simulated user** is an LLM, not a person. We do not claim results about real user satisfaction.
- Evidence files store the clusters as they were at collection time. If the clustering rule changes, re-collect.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `FileNotFoundError` for `data/...` or `runs/...` | Paths in the commands are relative to the repository root, so run them from there. |
| `KeyError: 'GEN_MODEL'` | Load the `GEN_*` variables as described under **Other endpoints** in §3. |
| `Generator returned X candidates, expected N` | The model ignored the requested count. Retry, use a stronger model, or lower `--n`. |
| HTTP 401 / 429 | Check the API key for a 401, or wait for the rate limit to reset for a 429. To continue a partial collection, repeat the command with the same settings, the same `--out` path and `--resume`. |
| Demo databases missing | `python src/fixtures.py` |
| HPC job `CANCELLED by 0` after ~20–25 min | Cloud Bursting reclaims GPUs it sees as idle. Run several runs in one job (`PARALLEL=1 ... --batch`), chain jobs with `--dependency=afterany`, and keep `--resume`. |
| HPC job stuck `PD (... requeued held)` | `scancel` it and resubmit; with a chain, cancelling the held job lets the next one start. |

## References

- PRACTIQ — NAACL 2025. https://aclanthology.org/2025.naacl-long.13/
- AMBROSIA — Saparina & Lapata, NeurIPS 2024 Datasets and Benchmarks. https://ambrosia-benchmark.github.io/
- AmbiQT — https://github.com/testzer0/AmbiQT
- Spider — Yu et al., EMNLP 2018.
- Models: Qwen2.5-Coder-32B-Instruct (AWQ), Phi-4; served with vLLM.
- Libraries: SQLGlot, Pydantic, Streamlit, pandas, SciPy, Matplotlib.
