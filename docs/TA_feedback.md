# Proposal feedback and how we addressed it

The course rubric asks teams to document the TA feedback from the proposal discussion and show how it was addressed. Rows marked _TODO_ are from the proposal discussion and still need the notes from that meeting.

**Discussion date:** _TODO_  
**TA:** _TODO_

| # | Feedback received | How we addressed it | Where (file / report section) |
| --- | --- | --- | --- |
| 1 | _TODO (proposal discussion)_ | _TODO_ | _TODO_ |
| 2 | _TODO (proposal discussion)_ | _TODO_ | _TODO_ |
| 3 | Compute (Satya Kar, email, Nov 20, 2026): no compute beyond the course's HPC Cloud Bursting (OOD) instances; monetary spend is neither required nor encouraged; reframe the project if needed. | Moved every model to open weights served with vLLM on HPC Cloud Bursting: Qwen2.5-Coder-32B-Instruct (AWQ) as generator and judge, Phi-4 as simulated user (a different model family). Cost is reported as GPU time instead of USD. | `hpc/README.md`; `docs/experiment_log.md` §1–2; report: Experimental setup |

## Changes from the final proposal (Oct 30, 2026)

- **Models and compute.** The proposal assumed a commercial API. Following the compute feedback (row 3), all models are open-weight and run on the course HPC; RQ2's cost axis is GPU time rather than dollars.
- **Main evaluation data.** The proposal named a regenerated PRACTIQ sample as the main set. Regenerating it requires an LLM generation pipeline (originally a paid API) and manual review of every item, so the main experiments started on **AMBROSIA**, an existing benchmark with human-written interpretations and gold SQL for each reading and a clear rewrite per reading (a paired control). The research questions and strategies (S0–S5, Oracle-ask) are unchanged. PRACTIQ is being regenerated with the HPC-served model; a go/no-go decision is due Nov 30 (`docs/experiment_log.md` §7).
- **What AMBROSIA does not cover.** It has no unanswerable questions and no ambiguous questions whose readings agree on the data, so those analyses depend on PRACTIQ.
- **Added during development** (all chosen on dev data only; details in `docs/experiment_log.md`): schema value and range hints, an `enumerate` generation style, per-run sampling seeds, a bounded simulator choice, and the HPC job tooling (`--batch`, `--resume`).
