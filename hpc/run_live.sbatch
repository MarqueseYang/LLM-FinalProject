#!/bin/bash
# Serve the generator (GPU 0) and the simulated user (GPU 1) with vLLM, point GEN_* / SIM_*
# at them, run ONE Python command from the repo root, then shut everything down.
# The job keeps both GPUs busy for its whole life, so the 20-minute low-utilisation
# auto-shutdown on Cloud Bursting does not trigger.
#
# Usage (always from the repo root, so relative paths in the command work):
#   mkdir -p runs
#   sbatch hpc/run_live.sbatch experiments/collect.py --mode live \
#          --data data/demo/demo.jsonl --out runs/pilot-demo.jsonl
#
# Several commands in ONE job (models load once, ~5 min saved per command; better when the
# cloud partition will not start many jobs at once): put one command per line in a file and run
#   sbatch hpc/run_live.sbatch --batch runs/icl.cmds
# Lines are run in order; a failing line is reported and the next one still runs.
# PARALLEL=1 runs all lines at the same time against the same two servers (e.g. the three
# runs of an experiment): about the wall time of one run instead of three.
#
# Generation-only runs (ICL pilot) need no simulator: run them on the 1-GPU partition, which
# usually starts sooner:
#   SIM_MODEL=none sbatch -p c12m85-a100-1 --gres=gpu:1 -c 8 --mem=64G hpc/run_live.sbatch --batch runs/icl.cmds
# Add --resume to collect.py commands so a rerun continues an interrupted output file.
#
# Models can be overridden at submit time, e.g.
#   GEN_MODEL=... SIM_MODEL=... sbatch hpc/run_live.sbatch ...
#SBATCH --job-name=clarify
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=06:00:00
#SBATCH --output=runs/slurm-%j.out

REPO=$SLURM_SUBMIT_DIR
SCRATCH=/scratch/$USER/clarify-sql
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVL=$SCRATCH/env/overlay-50G-10M.ext3:ro
GEN_MODEL=${GEN_MODEL:-Qwen/Qwen2.5-Coder-32B-Instruct-AWQ}
SIM_MODEL=${SIM_MODEL:-microsoft/phi-4}
ENVS="source /ext3/env.sh; export HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/.cache/vllm"
run() { singularity exec --nv --overlay $OVL $SIF /bin/bash -c "$ENVS; $1"; }

mkdir -p $REPO/runs

run "CUDA_VISIBLE_DEVICES=0 vllm serve $GEN_MODEL --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.90" \
  > $REPO/runs/vllm_gen_$SLURM_JOB_ID.log 2>&1 &
PORTS=8000
if [ "$SIM_MODEL" != "none" ]; then
  run "CUDA_VISIBLE_DEVICES=1 vllm serve $SIM_MODEL --port 8001 --max-model-len 8192 --gpu-memory-utilization 0.92" \
    > $REPO/runs/vllm_sim_$SLURM_JOB_ID.log 2>&1 &
  PORTS="8000 8001"
fi

# Wait up to 15 minutes for the servers.
for port in $PORTS; do
  for i in $(seq 90); do curl -s localhost:$port/v1/models >/dev/null && break; sleep 10; done
  curl -s localhost:$port/v1/models >/dev/null || { echo "server on $port failed, see runs/vllm_*_$SLURM_JOB_ID.log"; kill $(jobs -p); exit 1; }
done
echo "servers ready: $(date)"

# The repo's Chat client reads these (see .env.example). Singularity inherits them.
export GEN_BASE_URL=http://localhost:8000/v1 GEN_API_KEY=EMPTY GEN_MODEL
export SIM_BASE_URL=http://localhost:8001/v1 SIM_API_KEY=EMPTY SIM_MODEL

if [ "$1" = "--batch" ] && [ "${PARALLEL:-0}" = "1" ]; then
  # All lines at once against the same servers; vLLM batches the concurrent requests.
  STATUS=0; PIDS=(); LINES=()
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in ''|'#'*) continue ;; esac
    echo "=== $(date +%T) python $line (parallel)"
    run "cd $REPO && python $line" < /dev/null &
    PIDS+=($!); LINES+=("$line")
  done < "$REPO/$2"
  for i in "${!PIDS[@]}"; do
    wait "${PIDS[$i]}" || { echo "!!! failed: ${LINES[$i]}"; STATUS=1; }
  done
  echo "=== $(date +%T) all parallel commands finished"
elif [ "$1" = "--batch" ]; then
  STATUS=0
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in ''|'#'*) continue ;; esac
    echo "=== $(date +%T) python $line"
    run "cd $REPO && python $line" < /dev/null || { echo "!!! failed (exit $?): $line"; STATUS=1; }
  done < "$REPO/$2"
else
  run "cd $REPO && python $*"
  STATUS=$?
fi

kill $(jobs -p)
wait
echo "done: $(date), exit $STATUS"
exit $STATUS
