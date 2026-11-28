# Results

| Folder | What it is |
| --- | --- |
| `demo_smoke/` | Offline run on the 5 hand-built demo items (`data/demo/demo.jsonl`), using stored model outputs. **This is an installation and algorithm check, not an experimental result.** Regenerate it with the commands in the main README, §2. |
| `main/` *(to be added)* | Test-split results, 3 runs, with k and the ICL configuration frozen on dev. |
| `dev_selection/` *(to be added)* | ICL ablation and k selection on the dev split. |
| `ablations/` *(to be added)* | N, repair rounds, preview on/off. |
| `audit/` *(to be added)* | Human audit of 50 simulated clarification interactions. |

For every reported run, record:

- generator and simulator model IDs (as returned by the API) and the run dates;
- PRACTIQ version / commit and the number of items excluded during gold review;
- frozen settings: N, k, repair rounds, ICL configuration, example bank;
- total API cost, and any coverage gaps.
