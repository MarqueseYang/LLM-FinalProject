# Clarify Before You Query

**Execution-guided clarification for ambiguous Text-to-SQL.**
CSCI-GA 3033-091 (Introduction to LLM-Based Generative AI Systems), NYU, Fall 2026 — final project.

Natural-language questions to a database are often ambiguous ("How many *large* loans are in default?"). A standard Text-to-SQL system silently picks one reading and may return a confident but wrong answer. This project builds an agent that:

1. checks whether the question is answerable from the schema at all;
2. samples **N** candidate SQL queries, each labeled with the interpretation it assumes;
3. executes every candidate on SQLite (read-only, with time and row limits) and repairs failing or empty queries for up to two rounds;
4. **clusters candidates by execution result**, so different SQL that returns the same answer counts as agreement;
5. decides — using one of several strategies (S0–S5) — whether to answer from the largest cluster or **ask the user a clarifying question** with one option per distinct interpretation (plus a result preview).

We evaluate when clarification helps on [PRACTIQ](https://aclanthology.org/2025.naacl-long.13/), measuring both answer accuracy and the cost of asking (ask rate, latency, API spend).

> **Status.** The agent, the interactive demo, the data pipeline, and the evaluation scripts are complete and tested. `results/demo_smoke/` holds the output of the five hand-built demo items and is only an installation/algorithm check. Main experiment results on PRACTIQ will be added to `results/` (see [Experiments](#4-experiments)).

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
│   ├── figures.py       # trade-off plots
│   ├── aggregate.py     # mean/std across runs; selects k on the dev split
│   ├── followup.py      # hide-previews ablation; export interactions for human audit
│   ├── import_practiq.py# convert official PRACTIQ stage-2 output (run in the PRACTIQ env)
│   ├── import_ambrosia.py# convert AMBROSIA (ambiguous question + clear rewrite pairs, dev/test by database)
│   ├── split.py         # dev/test split, grouped by source database
│   └── make_bank.py     # few-shot example bank from the Spider training set
├── tests/               # unit tests, demo smoke tests, live-mode test against a mock LLM server
├── data/                # demo databases; see data/README.md for PRACTIQ preparation
├── results/             # metrics, figures, evidence files
├── docs/                # TA feedback, experiment log (frozen config, dev tuning, decisions)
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
| Oracle-ask | Ask exactly when the gold label says clarification is needed (upper bound given the same candidates). |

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
python -m pytest tests        # or: python -m unittest discover -s tests
```

All 7 tests should pass. They need no API key: live mode is tested against a local mock server.

## 2. Run the demo

```bash
streamlit run demo/app.py
```

Open the local URL that Streamlit prints. The **Fixed examples** mode replays stored model outputs, so it costs nothing and needs no key.

Walkthrough (expected behavior):

1. Domain **banking**, *Fixed examples*, strategy **S4**, k = **4** → *Generate candidates*. The largest cluster has 3 votes (< 4), so the agent asks. Choose the second threshold → answer is **1**.
2. Change k to **3** (same candidates are reused) → the agent answers directly with **2**.
3. Domain **retail**, "very large orders": both readings return **1** on the demo data, so the agent does not need to ask.
4. The credit-score question takes the **unanswerable** branch (the schema has no credit score).
5. **Live model** mode accepts any English question about the selected database. It requires the `GEN_*` variables (see §3.3).

Sample questions are listed in `demo/sample_inputs.json`.

### Offline evaluation pipeline on demo data

```bash
python experiments/collect.py --out results/demo_smoke/evidence.jsonl
python experiments/report.py results/demo_smoke/evidence.jsonl --k 4 --out results/demo_smoke
python experiments/figures.py results/demo_smoke
```

Of the five demo items, two have gold readings with different results, one has two readings with the same result, one is clear, and one is unanswerable. With k = 4, S4 asks on two items, and EX is computed over the four answerable items. Use these numbers only to check the installation.

---

## 3. Data and models for the real experiments

See [`data/README.md`](data/README.md) for the full procedure. In summary:

### 3.1 Generate PRACTIQ

Set up the [official PRACTIQ repository](https://github.com/amazon-science/conversational-ambiguous-unanswerable-text2sql) in a **separate** Python 3.10 environment with Spider and Bedrock credentials (or your own adapter). Estimate cost on a few samples first (`./test_per_category.sh 1`). Then convert the stage-2 output **inside that environment**:

```bash
python experiments/import_practiq.py \
  --repo /path/to/official-repo \
  --databases /path/to/spider/database \
  --source /path/to/output/amb_unans_ans_combined_dev.jsonl \
  --out data/practiq
```

The importer applies each item's `schemaModification` and freezes the modified database as its own SQLite file.

### 3.2 Review gold labels

Copy `data/practiq/review.jsonl` to `reviewed.jsonl` and check every item by hand. Gold labels must come from the source data, not from a model's guess. Then split by source database and build the few-shot bank:

```bash
python experiments/split.py data/practiq/reviewed.jsonl --dev 40 --test 300
python experiments/make_bank.py /path/to/spider/train_spider.json /path/to/spider/database data/train_bank.jsonl
```

### 3.3 Configure models

Copy `.env.example` and fill in the values. Any OpenAI-compatible Chat Completions endpoint works. **GEN** is the generator/verifier. **SIM** (the simulated user) must come from a **different model family**, to avoid self-preference. Prices are USD per million input/output tokens; leave them unset and the cost columns stay empty.

```bash
# macOS / Linux
set -a; source .env; set +a
```

```powershell
# Windows PowerShell
Get-Content .env | ForEach-Object { if ($_ -match '^\s*([^#=]+)=(.*)$') { Set-Item "env:$($Matches[1].Trim())" $Matches[2].Trim() } }
```

**Never commit `.env`.** It is listed in `.gitignore`.

Before a full run, put a handful of reviewed rows in `data/practiq/pilot.jsonl` and run §4 with `--data` pointing to it. That checks API access, output format, and cost.

---

## 4. Experiments

Commands are written for bash. In PowerShell, replace the loops with `foreach`.

**Step 1 — ICL ablation on dev** (zero-shot, 3 fixed few-shot examples, 3 retrieved by token Jaccard, chain-of-thought), 3 runs each, generation only:

```bash
for cfg in zero few retrieved cot; do for r in 1 2 3; do
  python experiments/collect.py --mode live --data data/practiq/dev.jsonl --icl $cfg \
    --bank data/train_bank.jsonl --run $r --generation-only --out runs/icl-$cfg-$r.jsonl
  python experiments/report.py runs/icl-$cfg-$r.jsonl --k 3 --out runs/icl-$cfg-$r
done; done
```

Compare S0 EX and latency, and also look at coverage.

**Step 2 — choose k on dev, then freeze it and run test:**

```bash
ICL=zero   # the configuration chosen in step 1
for r in 1 2 3; do
  python experiments/collect.py --mode live --data data/practiq/dev.jsonl --icl $ICL \
    --bank data/train_bank.jsonl --run $r --out runs/dev-$r.jsonl
  python experiments/report.py runs/dev-$r.jsonl --k 4 --out runs/dev-$r
done
python experiments/aggregate.py runs/dev-{1,2,3}.jsonl --select-dev-k --out runs/dev-selection

K=4        # the "Development k" printed above
for r in 1 2 3; do
  python experiments/collect.py --mode live --data data/practiq/test.jsonl --icl $ICL \
    --bank data/train_bank.jsonl --run $r --out runs/main-$r.jsonl
  python experiments/report.py runs/main-$r.jsonl --k $K --out runs/main-$r
  python experiments/figures.py runs/main-$r
done
python experiments/aggregate.py runs/main-{1,2,3}.jsonl --k $K --out runs/main-summary
```

Pre-registered selection rule: choose the k with the highest mean dev detection F1 across three runs. Ties go to the k with the lower ask rate, then the smaller k.

**Step 3 — further ablations.** Vary one variable at a time: `--n 3/5/8` (re-tune k on dev for each N), `--rounds 0/1/2`. To isolate the effect of result previews, re-run only the simulator on the same candidates:

```bash
python experiments/followup.py hide-previews runs/main-1.jsonl runs/main-1-no-preview.jsonl
python experiments/report.py runs/main-1-no-preview.jsonl --k $K --out runs/main-1-no-preview
```

**Step 4 — human audit.** Export up to 50 simulated clarification interactions:

```bash
python experiments/followup.py audit runs/main-1.jsonl runs/audit-50.jsonl
```

For each interaction, a reviewer independently picks `human_option`, then compares it with the simulator's choice and records whether it matches the intent, with an error reason if not.

**Step 5 — AMBROSIA.** Import with `experiments/import_ambrosia.py` (see [`data/README.md`](data/README.md#ambrosia)); its pairs (an ambiguous question plus a clear rewrite with the same `pair_id`) produce `paired_controls.csv`, and the same commands run with `--data data/ambrosia/{dev,test}.jsonl --bank data/ambrosia/train_bank.jsonl`. [AmbiQT](https://github.com/testzer0/AmbiQT) items whose two readings agree on the data show up in the `ambiguous_agreeing` row of `categories.csv`.

### Fair comparison

Each item gets exactly **one** batch of candidates per run, and every strategy is scored on that batch. Judgments and simulated-user choices are cached, so a strategy is charged time and cost only for the steps it actually uses. End-to-end latency is reconstructed from measured calls. We also report agent-only time, because simulator latency is not human waiting time.

---

## 5. Outputs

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

- **Candidate sampling.** In live mode, all N candidates come from a **single** generation request. They are therefore not independent samples, which can overstate consensus. Experiments should report this; switching to N independent calls at temperature > 0 is a planned ablation.
- **Coverage** measures result matches, and one result can correspond to several business readings. Whether an option matches the user's private intent still needs human checking (Step 4).
- The **simulated user** is an LLM, not a person. We do not claim results about real user satisfaction.
- Evidence files store the clusters as they were at collection time. If the clustering rule changes, re-collect.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `FileNotFoundError` for `data/...` or `runs/...` | Paths in the commands are relative to the repository root, so run them from there. |
| `KeyError: 'GEN_MODEL'` | Load your `.env` (see §3.3). Fixed-example mode needs no variables. |
| `Generator returned X candidates, expected N` | The model ignored the requested count. Retry, use a stronger model, or lower `--n`. |
| HTTP 401 / 429 | Wrong key or rate limit. Check the provider dashboard, wait, and resume with a new `--out` file. |
| Demo databases missing | `python src/fixtures.py` |

## References

- PRACTIQ — NAACL 2025. https://aclanthology.org/2025.naacl-long.13/
- AMBROSIA — https://ambrosia-benchmark.github.io/
- AmbiQT — https://github.com/testzer0/AmbiQT
- Spider — Yu et al., EMNLP 2018.
- Libraries: SQLGlot, Pydantic, Streamlit, pandas, SciPy, Matplotlib.
