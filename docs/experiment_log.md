# Experiment log: configuration, development tuning and decisions

This file records how the final configuration was chosen. **Every choice in §1–§5 was made on development data (the five demo items and `data/ambrosia/dev.jsonl`). The test split was not inspected for any decision.**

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

Test command actually used (three runs in one 2-GPU job, chained so that a reclaimed node is followed by a job that resumes; see §6):

```bash
for r in 1 2 3; do echo "experiments/collect.py --mode live --data data/ambrosia/test.jsonl --icl retrieved --bank data/ambrosia/train_bank.jsonl --gen-style enumerate --run $r --resume --out runs/test-$r.jsonl"; done > runs/test.cmds
j=$(PARALLEL=1 sbatch --parsable hpc/run_live.sbatch --batch runs/test.cmds)
for i in 1 2; do j=$(PARALLEL=1 sbatch --parsable --dependency=afterany:$j hpc/run_live.sbatch --batch runs/test.cmds); done
# after all three files have 300 lines (scancel leftover chained jobs):
bash hpc/py.sh experiments/aggregate.py runs/test-1.jsonl runs/test-2.jsonl runs/test-3.jsonl --k 5 --out runs/test-agg
for r in 1 2 3; do bash hpc/py.sh experiments/report.py runs/test-$r.jsonl --k 5 --out runs/test-report-$r; done
bash hpc/py.sh experiments/detection.py runs/test-1.jsonl runs/test-2.jsonl runs/test-3.jsonl --k 5 --out runs/test-detection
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

Each ambiguous question is paired with the human rewrite of one fixed-seed target reading (the clear control and the simulator's intent). AMBROSIA has no unanswerable questions and no ambiguous questions whose readings agree on the data, so `unanswerable_recall` and the agreeing-ambiguity analysis need PRACTIQ (status: §8).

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
- Test runs (Nov 29): every GPU job was cancelled by the system (`CANCELLED by 0`) 20–26 minutes after the models finished loading, consistent with the Cloud Bursting rule that reclaims instances with low GPU utilization (the agent sends one request at a time, and the simulator GPU is idle most of the time). Running the three runs concurrently in one job (`PARALLEL=1`, PR #10) tripled throughput (~87 items per run per job instead of ~70 for all three) and a dependency chain of jobs resumed after each reclaim. One submission was held by the scheduler (`user env retrieval failed requeued held`) and was cancelled and resubmitted. Each reclaim loses at most the item in progress, which `--resume` discards and redoes; all three test files have 300 unique ids and no invalid simulator choices.
- The Slurm controller was unreachable for several hours in the early morning of Nov 29 (job submission failed from about 01:00 ET); no data was affected.

## 7. Test results (AMBROSIA test, 150 pairs = 300 items, k = 5, 3 runs, Nov 29)

Frozen configuration from §1; nothing was changed after seeing test. Data checks: 300 rows and 300 unique ids per run, 0 invalid simulator choices.

### 7.1 Main table (mean ± sd over 3 runs; `runs/test-agg/across_runs.csv`)

| Strategy | EX | Precision | Recall | F1 | Ask rate | Unnecessary on clear |
| --- | --- | --- | --- | --- | --- | --- |
| S0 never ask | 0.508 ± 0.002 | — | 0 | 0 | 0 | 0 |
| S1 always ask | 0.518 ± 0.002 | 0.498 ± 0.005 | 0.922 ± 0.017 | 0.647 ± 0.009 | 0.926 | 0.929 |
| S2 self-judgment | 0.502 ± 0.002 | 0.508 ± 0.008 | 0.622 ± 0.017 | 0.559 ± 0.012 | 0.612 | 0.602 |
| S3 taxonomy | 0.510 ± 0.006 | 0.548 ± 0.009 | 0.529 ± 0.017 | 0.538 ± 0.012 | 0.482 | 0.436 |
| **S4 execution disagreement** | **0.522 ± 0.004** | 0.570 ± 0.033 | 0.562 ± 0.034 | 0.566 ± 0.033 | 0.493 | 0.424 |
| S5-AND (S3 and S4) | 0.514 ± 0.008 | **0.609 ± 0.031** | 0.329 ± 0.021 | 0.427 ± 0.024 | 0.270 | **0.211** |
| S5-OR (S3 or S4) | 0.518 ± 0.002 | 0.540 ± 0.019 | 0.762 ± 0.030 | 0.632 ± 0.022 | 0.706 | 0.649 |
| Oracle-ask | 0.534 ± 0.004 | 1.000 | 0.922 ± 0.017 | 0.959 ± 0.009 | 0.461 | 0 |

Coverage (share of an item's gold readings whose result is produced by at least one surviving candidate) is 0.563 ± 0.009 for every strategy, since strategies share candidates. Recall is capped at 0.922 (Oracle-ask and S1) because about 8% of items have no surviving candidate to build options from.

### 7.2 Significance of EX differences (`runs/test-report-r/`)

- McNemar with Holm correction, run 1: no pair differs (all `p_holm` = 1.0). Discordant counts are small, e.g. S0 vs S4: 7 vs 10 items; S2 vs S4: 1 vs 6 (uncorrected p = 0.125).
- 95% database-cluster bootstrap CI of the EX gain over S0: every strategy's interval contains 0 in all three runs (S4: [−0.013, 0.036], [−0.010, 0.049], [−0.010, 0.040]).
- Conclusion: EX differences between strategies are within noise on 300 items. The report must not claim an EX improvement.

### 7.3 Error decomposition (run 1, 300 items; `outcomes.csv`)

| Outcome | S0 | S4 | Oracle-ask |
| --- | --- | --- | --- |
| correct | 153 | 156 | 161 |
| target result missing from all candidates | 105 | 105 | 105 |
| no usable candidate | 12 | 12 | 12 |
| answerable question refused by gate | 12 | 12 | 12 |
| did not ask, largest cluster wrong | 18 | — | 3 |
| asked, simulator chose a wrong result | — | 14 | 7 |
| asked, simulator chose nothing | — | 1 | — |

- 129 of 300 items (43%) cannot be fixed by any asking policy: the intended result is not among the candidates (35%), or no candidate survived / the gate refused (8%).
- The room that asking can address is the 18 items S0 gets wrong by picking the largest cluster. Oracle-ask recovers 15 of them but loses 7 to simulator mistakes: net +8 items (+2.6 points EX).
- Asking has a cost: S4 asks on 42% of clear questions and the simulated user then picks a wrong option in 14 items, twice as often as under Oracle-ask.

### 7.4 Interpretation for the report

1. **Decision quality (primary finding).** Among strategies that make a decision, execution disagreement (S4) has the highest precision of those with recall above 0.5 and the fewest unnecessary questions; LLM self-judgment (S2) is close to chance precision (0.508 at a 50% ambiguous share) and asks on 60% of clear questions. S5-AND and S5-OR mark the two ends of the precision–recall trade-off. The S4–S2 gaps in precision (+6.2 points) and unnecessary asks (−17.8 points) exclude 0 in the paired bootstrap (§7.5); S4 and S3 are not distinguishable.
2. **F1 favors always-ask on this benchmark by construction.** Every ambiguous question has a clear rewrite, so the ambiguous share is exactly 50% and always-ask scores F1 ≈ 0.667. F1 therefore cannot rank strategies here alone; precision and unnecessary asks on clear questions carry the user cost. The prevalence-reweighted analysis (§7.5) shows how the ranking changes at realistic ambiguous shares; it is secondary and does not replace the benchmark numbers.
3. **End-to-end headroom is bounded by generation.** Even perfect asking adds 2.6 EX points because the intended result is missing from the candidates in 35% of items (and only 56% of gold readings are reproduced by any candidate). The N ablation (N ∈ {3, 5, 8}) tests this directly: if larger N raises coverage, the EX gain from asking should grow.
4. **Dev → test.** S4 F1 fell from 0.61 (dev) to 0.57 (test) with larger run-to-run variance (sd 0.033); k was not re-tuned.

### 7.5 Detection-metric uncertainty and prevalence reweighting

From `experiments/detection.py` (`runs/test-detection/`): 2,000 paired bootstrap resamples of databases, the same resample for every run and strategy; metrics computed per run and averaged over the 3 runs. CIs are 95% and not corrected for multiple comparisons.

**S4 minus each strategy** (bold = CI excludes 0)

| vs | Precision | Unnecessary on clear | F1 |
| --- | --- | --- | --- |
| S1 | **+0.072 [0.033, 0.114]** | **−0.504 [−0.566, −0.447]** | **−0.081 [−0.126, −0.038]** |
| S2 | **+0.062 [0.012, 0.113]** | **−0.178 [−0.266, −0.091]** | +0.007 [−0.059, 0.072] |
| S3 | +0.022 [−0.035, 0.079] | −0.011 [−0.105, 0.088] | +0.028 [−0.037, 0.095] |
| S5-AND | −0.039 [−0.093, 0.012] | **+0.213 [0.158, 0.271]** | **+0.139 [0.085, 0.200]** |
| S5-OR | +0.030 [−0.002, 0.061] | **−0.224 [−0.281, −0.167]** | **−0.066 [−0.104, −0.031]** |

- **S4 vs LLM self-judgment (S2):** at about the same F1, S4 is more precise (+6.2 points) and asks on 17.8 points fewer clear questions; both intervals exclude 0. This is the decision-quality result the report can state, with the caveat that the precision interval's lower end (0.012) is close to 0 and would not survive a Bonferroni correction over the five comparisons.
- **S4 vs taxonomy prompting (S3):** no detectable difference on any metric.
- **S1 and S5-OR** have higher F1 at the benchmark's 50% ambiguous share only by asking far more often on clear questions (+50 and +22 points).
- **S5-AND** is the most conservative policy: fewest unnecessary questions (0.211) at a large recall cost.

**Prevalence reweighting (secondary).** F1 if ambiguous questions were a share π of traffic (95% CI):

| Strategy | π = 0.1 | π = 0.2 | π = 0.3 | π = 0.5 (benchmark) |
| --- | --- | --- | --- | --- |
| S1 always ask | 0.179 [0.175, 0.184] | 0.327 [0.319, 0.334] | 0.451 [0.441, 0.460] | **0.647** |
| S2 | 0.177 [0.158, 0.195] | 0.309 [0.279, 0.337] | 0.411 [0.374, 0.444] | 0.559 |
| S3 | 0.194 [0.169, 0.221] | 0.323 [0.286, 0.360] | 0.416 [0.372, 0.457] | 0.538 |
| S4 | **0.210** [0.184, 0.241] | **0.346** [0.309, 0.386] | 0.441 [0.400, 0.485] | 0.566 |
| S5-AND | 0.204 [0.169, 0.246] | 0.303 [0.256, 0.352] | 0.361 [0.306, 0.414] | 0.427 |
| S5-OR | 0.201 [0.182, 0.221] | 0.350 [0.323, 0.380] | **0.465** [0.434, 0.498] | 0.632 |

Always-ask's F1 advantage is an artifact of the 50% share: at π ≤ 0.2 it falls to the level of S2 and below S4, S5-OR and (at 0.1) S5-AND. At realistic shares no single strategy is clearly best (intervals overlap); the policies that use execution disagreement (S4, S5-OR, S5-AND) are at or near the top at every π below 0.5. Point differences between strategies under reweighting are not separately tested.

### 7.6 Ablations on test (3 runs each, Nov 29; `runs/abl-agg/all.csv`)

One setting changed at a time from the main configuration (N = 5, 2 repair rounds, previews on). S4 uses k = N (ask unless every candidate agrees), the same rule as k = 5 at N = 5. Ablations describe sensitivity; the main configuration was not re-chosen from them.

EX (mean over 3 runs; sd 0.002–0.016)

| Config | S0 | S2 | S3 | S4 | S5-AND | S5-OR | Oracle-ask |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main (N5, R2) | 0.508 | 0.502 | 0.510 | 0.522 | 0.514 | 0.518 | 0.534 |
| N = 3 | 0.507 | 0.514 | 0.513 | 0.527 | 0.516 | 0.524 | 0.533 |
| N = 8 | 0.494 | 0.491 | 0.491 | 0.514 | 0.503 | 0.502 | 0.520 |
| 0 repair rounds | 0.504 | 0.500 | 0.502 | 0.520 | 0.509 | 0.513 | 0.532 |
| 1 repair round | 0.509 | 0.510 | 0.512 | 0.528 | 0.517 | 0.523 | 0.537 |
| no result previews | 0.509 | 0.512 | 0.513 | 0.531 | 0.518 | 0.527 | 0.538 |

S4 detection and candidate quality

| Config | k | Coverage | Precision | Recall | F1 (± sd) | Ask rate | Unnecessary on clear | Generation failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main (N5, R2) | 5 | 0.563 | 0.570 | 0.562 | 0.566 ± 0.033 | 0.493 | 0.424 | 0.034 |
| N = 3 | 3 | 0.556 | 0.581 | 0.656 | 0.616 ± 0.031 | 0.564 | 0.473 | 0.046 |
| N = 8 | 8 | 0.540 | 0.563 | 0.400 | 0.468 ± 0.018 | 0.356 | 0.311 | 0.049 |
| 0 repair rounds | 5 | 0.558 | 0.564 | 0.556 | 0.560 ± 0.035 | 0.492 | 0.429 | 0.048 |
| 1 repair round | 5 | 0.565 | 0.565 | 0.560 | 0.562 ± 0.034 | 0.496 | 0.431 | 0.036 |
| no result previews | 5 | 0.565 | 0.566 | 0.553 | 0.560 ± 0.036 | 0.489 | 0.424 | 0.037 |

Findings:
- **More candidates do not raise coverage.** Coverage is 0.556 / 0.563 / 0.540 at N = 3 / 5 / 8. The expectation in §7.4 (larger N → higher coverage → more room for asking) is not supported: the headroom limit comes from the generator's ability to produce the intended reading, not from the sampling budget. N = 8 is worse on every strategy's EX (about 1–1.5 points, at the edge of run-to-run noise, sd up to 0.016) and on generation failures; all candidates come from one structured call, and asking for eight lowers their quality. At N = 8, S4 asks less (0.356) because the candidates collapse onto one reading more often (diagnostic below).
- **Candidate diversity does not grow with N** (run 1; surviving = candidates left after verification):

  | N | Surviving per item | Distinct result clusters | All candidates agree | Ambiguous items where all agree |
  | --- | --- | --- | --- | --- |
  | 3 | 2.47 | 1.47 | 0.64 | 0.52 |
  | 5 | 4.24 | 1.61 | 0.66 | 0.56 |
  | 8 | 7.03 | 1.62 | 0.71 | 0.64 |

  Extra candidates mostly repeat readings already present: the number of distinct results stays near 1.6, and on ambiguous questions the share where every candidate returns the same result rises from 0.52 to 0.64. On more than half of the ambiguous questions S4 therefore has no disagreement to detect, and the unchosen reading (often the intended one) is absent. This is the shared root of S4's recall ceiling and of the coverage ceiling: **the generator's diversity across readings, not the number of samples, limits both**. Natural next steps are one generation call per hypothesised reading, or an explicit interpretation-listing step before SQL.
- **N = 3 is as good as N = 5** on EX and coverage and gives S4 a higher F1 (0.616), with more questions on clear items (0.473). It is cheaper; the main configuration stays N = 5 because it was fixed before test.
- **Repair rounds barely matter**: coverage and EX move by under one point from 0 to 2 rounds; repair mainly rescues failed generations (failures 0.048 → 0.034).
- **Result previews in the options do not help the simulated user** (EX within noise without them). A simulated user reads the reading labels; human users may rely on previews more, which this setup cannot test.

## 9. Exploratory follow-up: per-reading generation (registered Nov 29, before any run)

**Why.** Test diagnostics (§7.6) show that candidate diversity, not the number of samples, limits both S4's recall and end-to-end accuracy. Paired evidence from the main test runs: the clear rewrite and its ambiguous original ask for the same intended result, yet that result is among the candidates for 0.72 of clear rewrites but only 0.43 of ambiguous originals (runs 1/2/3: 0.72/0.73/0.72 vs 0.42/0.44/0.42). On 51–57% of ambiguous questions every candidate returns the same result.

**What.** `--gen-style per-reading`: one deterministic call lists up to N distinct readings (most likely first; one if the question is clear), then one generation call per reading writes SQL for that reading only. The N = 5 slots are split across readings, extra slots to the most likely ones (2 readings → 3 + 2). Everything else (gate, repair, verifier, clustering, k = 5, simulator, scoring) is unchanged; `default` and `enumerate` prompts are byte-identical to before. Each record stores the listed `readings`.

**Status.** Proposed after seeing test results, so it is reported separately from the main experiment as exploratory. Debugging and any prompt change use AMBROSIA dev only; test is run once with the version frozen on dev.

**Dev check (3 runs) and decision rule, fixed before running:**
- Compare with the frozen `enumerate` configuration on the same dev items (rerun if the dev traces are not at hand).
- Go to test only if, averaged over runs, target coverage on ambiguous dev items rises by at least 5 points **and** S4's unnecessary-ask rate on clear items rises by no more than 10 points. Otherwise stop and report the dev result as a negative finding.
- Report on test, against the main runs: target coverage on ambiguous and clear items, share of ambiguous items where all candidates agree, EX for every strategy, S4 precision/recall/unnecessary asks, readings listed per item, and time per item.

**Dev result (Nov 30, 3 runs each, same 40 dev items): STOP — not run on test.**

| Mean over 3 runs | enumerate | per-reading |
| --- | --- | --- |
| Target covered, ambiguous items | 0.467 | 0.417 (runs 0.45 / 0.40 / 0.40) |
| Target covered, clear items | 0.867 | 0.733 |
| Ambiguous items where all candidates agree | 0.463 | **0.706** |
| Readings listed per ambiguous / clear item | — | 1.67 / 1.26 |
| S4 precision / recall | 0.617 / 0.600 | 0.630 / 0.483 |
| S4 unnecessary asks on clear | 0.383 | 0.283 |
| EX: S0 / S4 / Oracle-ask | 0.658 / 0.633 / 0.650 | 0.558 / 0.567 / 0.575 |
| Generation failures | 0.000 | 0.050 |

Decision rule: ambiguous target coverage changed by −0.050 (needed ≥ +0.05) → stop. The direction is the same in every run. Per-reading generation made candidates *less* diverse on ambiguous questions (all agree 0.46 → 0.71) and lowered accuracy on clear questions too (coverage 0.87 → 0.73). The model lists only 1.67 readings for questions that have at least two, and invents a second reading for about a quarter of clear questions. Likely causes (not tested further): the SQL step follows a one-sentence paraphrase of the reading, which drops details of the question; and readings that are worded differently often lead to the same query. Interpretation for the report: explicitly separating readings does not help when the same model has to recognise them; the diversity limit sits in the model's recognition of readings, not in the sampling procedure. No prompt iteration was done, to avoid tuning on 40 dev items.

## 10. PRACTIQ transfer (Dec 4; job 57012; `results/practiq_test/`)

Data: `data/practiq/test.jsonl` after PR #19 (all `source_category` filled; `b5-amb-01` fixed): 30 ambiguous (28 `ambiguous_column`, 2 `ambiguous_values_within_column`), 20 clear, 30 unanswerable (`missing_column`). Configuration: frozen main config (retrieved ICL with a Spider-train bank, enumerate, N = 5, 2 rounds, k = 5), 3 runs, 80/80 items each. Run by Yushu; analysis with `report.py`, `aggregate.py`, `detection.py`.

| Mean over 3 runs | S0 | S1 | S2 | S3 | S4 | S5-AND | S5-OR | Oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EX (50 answerable) | 0.513 | 0.613 | 0.533 | 0.513 | 0.613 | 0.513 | 0.613 | 0.620 |
| Precision | — | 0.609 | 0.623 | 0.622 | 0.730 | 0.467 | 0.746 | 1.000 |
| Recall | 0 | 0.900 | 0.367 | 0.200 | 0.511 | 0.089 | 0.622 | 0.900 |
| F1 | 0 | 0.726 | 0.462 | 0.303 | 0.601 | 0.149 | 0.678 | 0.947 |
| Unnecessary on clear | 0 | 0.867 | 0.333 | 0.183 | 0.283 | 0.150 | 0.317 | 0 |

- EX: S0 → S4 +10 points, near the oracle. Not significant after Holm (S0 vs S4 discordant 1/6, 0/5, 1/6; uncorrected p 0.06–0.13); bootstrap CI of the gain excludes 0 in run 2 only ([0.021, 0.186]).
- Why asking helps here and not on AMBROSIA: S0's wrong-cluster share is 7.3/50 = 15% (AMBROSIA 6%); target covered on ambiguous items 0.57 (AMBROSIA 0.43) vs 0.80 on clear; 1.8 result clusters per ambiguous item (AMBROSIA 1.6). Outcomes per run (S0 / S4 / Oracle): correct 25.7 / 30.7 / 31.0; wrong largest cluster 7.3 / 0 / 1.0; target missing 11.3 for all.
- Decision quality: S4 − S2 precision +0.107 [−0.070, 0.262], F1 +0.139 [−0.079, 0.320]; no CI excludes 0 (50 labelled items). S3 recall only 0.20.
- Unanswerable (30): gate refuses 10 in every run; of the other 20, 12/14/13 end in `generation_failed` (no surviving candidate) and 8/6/7 return an answer. `unanswerable_recall` (0.333) counts only gate refusals; the agent returns no answer on 77% of unanswerable items but explains why only on 33%.
- Ask rates over all 30 unanswerable items: S1 0.23, S4 0.10, S2 0.08.

## 8. Open items

- PRACTIQ: done (§10). Decided Nov 29 as a supplementary transfer evaluation, not the main experiment. About 80 verified items covering schema-level ambiguity and unanswerable questions, run with the frozen AMBROSIA configuration (few-shot bank from Spider train via `make_bank.py`). Target: items by Dec 3, results by Dec 5, error analysis by Dec 7.
- Per-reading generation: stopped after the dev check (§9).
- Ablations: done (§7.6).
- Error analysis themes so far: S4's blind spot when all candidates collapse onto one reading or when different readings return the same answer; LLM self-judgment (S2/S3) asks on about half of clear questions.
