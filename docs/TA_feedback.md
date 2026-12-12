# Proposal feedback and how we addressed it

The course rubric asks teams to document the TA feedback from the proposal discussion and show how it was addressed.

**Proposal discussion:** Oct 27, 2026 · **TA:** Satyapragnya Kar · **Attendees:** Qikai Yang, Yushu Liu

| # | Feedback received | How we addressed it | Where (file / report section) |
| --- | --- | --- | --- |
| 1 | The datasets (PRACTIQ, AmbiQT, AMBROSIA) are fine; data preparation should not become the hardest part, since these datasets are already released. | Used the released AMBROSIA benchmark as the main test set (300 paired items) instead of regenerating PRACTIQ at scale; PRACTIQ became an 80-item reviewed transfer set. | `data/README.md`; report §IV-A, §IV-E |
| 2 | Compare ways to make the underlying model better at NL-to-SQL (ICL, SFT, RLHF, RLVR). | Compared ICL variants on dev (zero-shot, fixed few-shot, retrieved few-shot, chain-of-thought); retrieved few-shot was best and was frozen for test. SFT and RLVR were not carried out: compute was restricted to course HPC (row 6) and the time went to the main experiments. Reported as not implemented. | `docs/experiment_log.md`; report §IV-D, Table V |
| 3 | Compare zero-shot with reasoning-style prompting and balance accuracy against latency. | Chain-of-thought vs. zero-shot and few-shot compared on dev; latency reported per question (median 15.2 s, P95 22.8 s) and the number of candidates varied (N = 3, 5, 8) as an accuracy/cost ablation. | report §IV-D, §V-A (Cost of asking), Table III |
| 4 | Use agent techniques such as a ReAct loop or a human-in-the-loop review loop. | SQL generation runs a bounded generate → execute → repair loop (up to two rounds, inspired by ReAct); the clarification step is the human-in-the-loop part, and in the demo a person answers it. | `src/agent.py`; report §III-A, §VI |
| 5 | Do not restrict the work to one use case; consider several settings (e.g., retail orders, bank databases). | The demo covers banking and retail databases plus a PRACTIQ benchmark database; AMBROSIA spans many domains and per-domain results are saved for every run. | `demo/app.py`; `results/ambrosia_test/run-*/domains.csv`; report §VI |
| 6 | Compute (Satyapragnya Kar, email, Nov 20, 2026): no compute beyond the course's HPC Cloud Bursting (OOD) instances; monetary spend is neither required nor encouraged; reframe the project if needed. | Moved every model to open weights served with vLLM on HPC Cloud Bursting: Qwen2.5-Coder-32B-Instruct (AWQ) as generator and judge, Phi-4 as simulated user (a different model family). Cost is reported as GPU time and questions asked instead of USD. | `hpc/README.md`; `docs/experiment_log.md` §1–2; report §IV-B |
| 7 | Final presentation (Dec 9, 2026): strategy numbers (S0–S5) were hard to follow. | The report pairs every identifier with a descriptive name (e.g., "S4 execution disagreement"). | report throughout, Appendix A |

## Changes from the final proposal (Oct 30, 2026)

- **Models and compute.** The proposal assumed a commercial API. Following row 6, all models are open-weight and run on the course HPC; RQ2's cost axis is time and questions asked rather than dollars.
- **Main evaluation data.** The proposal named about 300 regenerated PRACTIQ items as the main set. Regenerating and hand-verifying PRACTIQ at that scale was not feasible in time, so **AMBROSIA** (human-written interpretations, gold SQL per reading, and a clear rewrite per ambiguous question) became the main set, and PRACTIQ an 80-item reviewed transfer set (30 ambiguous, 20 clear, 30 unanswerable). The research questions and strategies (S0–S5, Oracle-ask) are unchanged.
- **Not carried out.** The AmbiQT control for ambiguity whose readings agree on the data, SFT/RLVR training, a BIRD control, and an expected-information-gain baseline.
- **Added during development** (all chosen on dev data only; details in `docs/experiment_log.md`): schema value and range hints, an `enumerate` generation style, per-run sampling seeds, a bounded simulator choice, paired bootstrap intervals for decision metrics, prevalence reweighting, diversity diagnostics, the per-reading follow-up, and a 50-interaction audit of the simulated user.
