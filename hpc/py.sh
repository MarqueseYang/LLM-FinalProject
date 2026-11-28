#!/bin/bash
# Run a Python command inside the project container on a CPU node (no GPU, no model server).
# Use it for everything that does not call a model: report.py, figures.py, aggregate.py,
# split.py, tests, quick inspection scripts.
#   bash hpc/py.sh experiments/report.py runs/pilot-demo.jsonl --k 4 --out runs/pilot-demo
#   bash hpc/py.sh -m pytest -q tests
SCRATCH=/scratch/$USER/clarify-sql
exec singularity exec --overlay $SCRATCH/env/overlay-50G-10M.ext3:ro \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif \
  /bin/bash -c 'source /ext3/env.sh && cd "$0" && python "$@"' "$(pwd)" "$@"
