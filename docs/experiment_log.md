# Experiment log: configuration, development tuning and decisions

This file records how the final configuration was chosen. **Every choice below was made on development data (the five demo items and `data/ambrosia/dev.jsonl`). The test split was not inspected for any decision.**

## 1. Frozen configuration for the main experiment (Nov 29, 2026)

| Setting | Value | Chosen by |
| --- | --- | --- |
| Generator / verifier / gate / S2 / S3 (`GEN`) | `Qwen/Qwen2.5-Coder-32B-Instruct-AWQ` (4-bit AWQ), vLLM | compute: fits one A100 40 GB (§2) |
| Simulated user (`SIM`) | `microsoft/phi-4` (14B, bf16), vLLM | dev pilot, Mistral-7B vs Phi-4 (§5.3) |
| Candidates `N` / repair rounds | 5 / 2 | proposal defaults |
| ICL mode | `retrieved` (few-shot bank: AMBROSIA `few_shot_examples`, databases disjoint from dev/test) | dev, 4 modes × 3 runs (§5.5) |
| Generation style | `enumerate` (spread candidates across distinct readings) | dev pilot (§5.3) |
| Temperatures | generation 0.7 (seed = run id); all judgments 0 | §5.1, §5.4 |
| S4 threshold | **k = 5** (ask unless all 5 candidates agree) | dev, 3 full runs, max mean F1 (§5.6) |
| Runs | 3 independent runs (`--run 1..3`) | proposal |

Test command (one job per run; `--resume` continues an interrupted file):

```bash
for r in 1 2 3; do
  sbatch hpc/run_live.sbatch experiments/collect.py --mode live --data data/ambrosia/test.jsonl \
    --icl retrieved --bank data/ambrosia/train_bank.jsonl --gen-style enumerate \
    --run $r --resume --out runs/test-$r.jsonl
done
bash hpc/py.sh experiments/aggregate.py runs/test-{1,2,3}.jsonl --k 5 --out runs/test-agg
```

## 2. Compute

Per the TA's guidance (Nov 20–21: course compute only, no paid APIs), all models run on **NYU HPC Cloud Bursting** (NVIDIA A100 40 GB on Google Cloud, Slurm account `csci_ga_3033_91-2026fa`, 300 GPU hours per student). Setup and job scripts are in `hpc/`. Full evaluation jobs use the 2-GPU partition (generator on GPU 0, simulator on GPU 1); generation-only jobs use the 1-GPU partition with `SIM_MODEL=none`. Cost is reported as GPU time; the USD columns stay empty.

Observed speed: ~5 min to load both models; 9–14 s per item end to end (40 dev items ≈ 9–10 min per run).

## 3. Data

**AMBROSIA** (Saparina & Lapata, 2024) via `experiments/import_ambrosia.py`: all 1,149 ambiguous questions in the official test split were usable (every interpretation rewrite matched one of the gold readings; no gold query failed). Sampled, by database and whole pair, stratified by ambiguity type:

| Split | Ambiguous + clear rows | scope / attachment / vague | Readings differ on the data |
| --- | --- | --- | --- |
| dev | 20 + 20 = 40 | 9 / 5 / 6 | 20 / 20 |
| test | 150 + 150 = 300 | 55 / 46 / 49 | 150 / 150 |

Each ambiguous question is paired with the human rewrite of one fixed-seed target reading (the clear control and the simulator's intent). AMBROSIA has no unanswerable questions and no ambiguous questions whose readings agree on the data, so `unanswerable_recall` and the agreeing-ambiguity analysis need PRACTIQ (status: §7).

## 4. Rules followed

- Prompt and code changes were derived only from failures on the demo items and AMBROSIA dev.
- Hyperparameters (ICL mode, generation style, k) were chosen on dev with fixed rules: ICL by mean S0 EX over 3 runs; k by `aggregate.py --select-dev-k` (max mean F1, ties to lower ask rate).
- Bug fixes and prompt fixes apply to every dataset; hyperparameters are re-tuned per dataset on its own dev split.

## 5. Development history

### 5.1 Demo pilot (5 hand-built items, Nov 27) — PRs #1–#2 merged into `main`

| Version | S0 EX | Finding | Fix |
| --- | --- | --- | --- |
| v1 | 0.25 | Gate called vague questions ("large loans") unanswerable; candidates invented category values (`status = 'delinquent'`); no temperature was sent, so vLLM used Qwen's default 0.7 for every call | Gate prompt: vague terms are resolvable ambiguity; per-stage temperature; JSON-schema constrained output |
| v2 | 0.25 | Thresholds far off the data scale (`amount > 100000` on amounts of 8,000–30,000), so all candidates returned 0 and S4 saw consensus | Schema context lists distinct values of low-cardinality text columns and min/max/mean of numeric columns; a single 0/NULL row triggers repair |
| v3 | 0.50 | Remaining errors came from 4-row toy tables (different thresholds return the same answer by coincidence) | Stopped tuning on toy data |

### 5.2 AMBROSIA dev pilot 1 (Mistral-7B simulator, default generation; PR #3)

| Strategy | EX | Ask rate | Precision | Recall | Unnecessary on clear |
| --- | --- | --- | --- | --- | --- |
| S0 | 0.55 | 0 | — | 0 | 0 |
| Oracle-ask | 0.50 | 0.45 | 1.00 | 0.90 | 0 |
| S2 | 0.45 | 0.60 | 0.58 | 0.70 | 0.50 |
| S3 | 0.45 | 0.63 | 0.56 | 0.70 | 0.55 |
| S4 (k=4) | 0.53 | 0.18 | 0.86 | 0.30 | 0.05 |

Coverage 0.56. Asking lowered accuracy, even for Oracle-ask. Per-item diagnosis: the gate refused 5 answerable items, 4 of them clear rewrites that need set logic ("risk name common to all bank products"); in 11 items no candidate produced the intended reading, because of extra selected columns and because all candidates collapsed onto one reading of attachment/scope questions (e.g. five identical queries for "arrival halls and baggage claim areas with a capacity of 500"); the simulator answered "none" in 3 of 9 cases where the intended reading was offered, once when every option matched. Fixes: gate accepts set-logic questions; select only requested columns; `--gen-style enumerate`; S3 taxonomy includes scope and attachment.

### 5.3 AMBROSIA dev pilot 2 (Phi-4 simulator; PR #4)

| | default generation | enumerate generation |
| --- | --- | --- |
| Coverage | 0.546 | **0.629** |
| S0 EX | 0.55 | **0.625** |
| S4 (k=4) precision / recall / F1 | 0.71 / 0.25 / 0.37 | 0.64 / **0.45** / **0.53** |
| S4 unnecessary on clear | 0.10 | 0.25 |
| Asking strategies vs S0 | equal (0.55) | 0.575–0.625 |

With Phi-4, asking no longer lowered accuracy under default generation (Mistral: 0.45 vs 0.55). Enumerate raised coverage and S4 recall at the cost of more questions on clear items. Chosen: Phi-4, enumerate.

### 5.4 Repeated runs were identical (PR #5)

The first ICL runs had EX and coverage standard deviation 0 across runs: vLLM's server uses a fixed default seed, so identical prompts at temperature 0.7 returned identical candidates. Generation requests now send `seed = run id`; all earlier multi-run results were discarded and rerun.

### 5.5 ICL ablation (dev, generation only, enumerate, 3 runs each)

| ICL mode | S0 EX (mean ± sd) | Coverage | Generation failures | Agent s/item (p50) | EX per run |
| --- | --- | --- | --- | --- | --- |
| zero | 0.608 ± 0.014 | 0.621 | 0.000 | 13.1 | 0.600, 0.625, 0.600 |
| few | 0.608 ± 0.014 | 0.621 | 0.000 | 14.5 | 0.625, 0.600, 0.600 |
| **retrieved** | **0.667 ± 0.014** | **0.657** | 0.000 | 14.1 | 0.650, 0.675, 0.675 |
| cot | 0.642 ± 0.038 | 0.632 | 0.033 | 13.1 | 0.650, 0.675, 0.600 |

Retrieved examples beat zero-shot in every run (worst retrieved run 0.650 > best zero run 0.625); fixed examples did not help; chain-of-thought was less stable and occasionally failed to produce valid output. Chosen: retrieved.

### 5.6 S4 threshold (dev, full runs, retrieved + enumerate + Phi-4, 3 runs)

| k | Precision | Recall | F1 (mean ± sd) | Ask rate |
| --- | --- | --- | --- | --- |
| 1 | — | 0.00 | 0.00 | 0.00 |
| 2 | 0.77 | 0.12 | 0.20 ± 0.12 | 0.08 |
| 3 | 0.72 | 0.32 | 0.44 ± 0.11 | 0.22 |
| 4 | 0.67 | 0.53 | 0.59 ± 0.06 | 0.40 |
| **5** | 0.62 | 0.60 | **0.61 ± 0.07** | 0.49 |

Selected **k = 5** by the pre-set rule. k = 4 is within noise and asks less; the trade-off is discussed with this curve rather than chosen after seeing test. The best k sits at the largest possible value for N = 5, which motivates the N ablation (N = 8 allows finer thresholds).

## 6. Infrastructure incidents (no effect on results)

- Cloud jobs were cancelled before starting or stopped mid-run; added `--batch` (several commands per job, models load once; PR #6) and `--resume` (continue an interrupted output with identical settings; PR #7).
- Dev run 1 stopped at `ambrosia-18-amb`: Phi-4 returned an option index past the end of the list. The choice schema is now bounded by the number of options, and an invalid choice is recorded (`invalid_choice`) and scored as "no option selected" instead of stopping the run (PR #8). The first 34 items of that run were collected before the fix and contain no invalid choice; the remaining 6 were collected after it with `--resume`.
- The Slurm controller was unreachable for several hours in the early morning of Nov 29 (job submission failed from about 01:00 ET); no data was affected.

## 7. Open items

- PRACTIQ: generation pipeline being connected to the HPC-served model (Yushu). Go/no-go on Nov 30 from a 30-item sample. If it goes ahead, its hyperparameters are re-tuned on a PRACTIQ dev split; the AMBROSIA-tuned configuration is also reported on PRACTIQ test as a transfer result.
- Ablations on test after the main runs: N ∈ {3, 5, 8}, repair rounds ∈ {0, 1, 2}, previews off.
- Error analysis themes so far: S4's blind spot when all candidates collapse onto one reading or when different readings return the same answer; LLM self-judgment (S2/S3) asks on about half of clear questions.
