#!/bin/bash
# Put this file at hpc/run_live.sbatch in LLM-FinalProject.
# Starts the generator (GPU 0) and the simulated user (GPU 1) with vLLM,
# points GEN_* / SIM_* at them, runs one Python command from the repo root, then shuts down.
#
# Usage, from the repo root on HPC:
#   sbatch hpc/run_live.sbatch experiments/collect.py --mode live \
#          --data data/demo/demo.jsonl --out runs/pilot-demo.jsonl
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
ENVS="source /ext3/env.sh; export HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/.cache/vllm"
run() { singularity exec --nv --overlay $OVL $SIF /bin/bash -c "$ENVS; $1"; }

mkdir -p $REPO/runs

run "CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-Coder-32B-Instruct-AWQ --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.90" \
  > $REPO/runs/vllm_gen_$SLURM_JOB_ID.log 2>&1 &
run "CUDA_VISIBLE_DEVICES=1 vllm serve mistralai/Mistral-7B-Instruct-v0.3 --port 8001 --max-model-len 8192 --gpu-memory-utilization 0.90" \
  > $REPO/runs/vllm_sim_$SLURM_JOB_ID.log 2>&1 &

for port in 8000 8001; do
  for i in $(seq 90); do curl -s localhost:$port/v1/models >/dev/null && break; sleep 10; done
  curl -s localhost:$port/v1/models >/dev/null || { echo "server on $port failed"; kill %1 %2; exit 1; }
done
echo "servers ready: $(date)"

# The repo's Chat client reads these (see .env.example). Singularity inherits them.
export GEN_BASE_URL=http://localhost:8000/v1 GEN_API_KEY=EMPTY GEN_MODEL=Qwen/Qwen2.5-Coder-32B-Instruct-AWQ
export SIM_BASE_URL=http://localhost:8001/v1 SIM_API_KEY=EMPTY SIM_MODEL=mistralai/Mistral-7B-Instruct-v0.3

run "cd $REPO && python $*"
STATUS=$?

kill %1 %2
wait
echo "done: $(date), exit $STATUS"
exit $STATUS
