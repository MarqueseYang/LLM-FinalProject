# Results

| Folder | What it is |
| --- | --- |
| [ambrosia_test/](ambrosia_test/) | Main experiment on 150 ambiguous/clear pairs. See the [three-run summary](ambrosia_test/across_runs.csv) and [ablations](ambrosia_test/ablations.csv) for candidate count, repair rounds and result previews. |
| [practiq_test/](practiq_test/) | Transfer experiment on 80 reviewed items. Includes the [three-run summary](practiq_test/across_runs.csv) and [per-item traces](practiq_test/traces/). |
| [demo_smoke/](demo_smoke/) | Offline installation check on five hand-built items. The [demo commands](../README.md#offline-evaluation-pipeline-on-demo-data) reproduce the outputs under `runs/demo_smoke/`. |
| [`audit/`](audit/) | Semantic audit of 50 PRACTIQ run 1 clarification interactions. The [annotations](audit/practiq_audit_50_reviewed.csv) record acceptable options and design issues. The [comparison](audit/practiq_audit_50_compared.csv) shows where the simulator agreed (31/50). |

For the development results and the choice of few-shot configuration and threshold k, see §5 of the [experiment log](../docs/experiment_log.md).
