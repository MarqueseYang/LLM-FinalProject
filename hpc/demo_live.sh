#!/bin/bash
# Live command-line demo on NYU HPC with the experiments' generator (Qwen2.5-Coder-32B-AWQ).
# Run it in the terminal of an OOD interactive session that has ONE GPU
# (partition c12m85-a100-1, Number of GPUs 1), from the repo root:
#   bash hpc/demo_live.sh                 # starts the model (about 5 min the first time), then the demo
#   bash hpc/demo_live.sh --strategy S0   # any demo/cli.py options are passed through
#   bash hpc/demo_live.sh web             # same model, but the Streamlit page, opened in your own browser
#                                         # through OOD at https://ood.burst.hpc.nyu.edu/node/<node>/8501/
#   bash hpc/demo_live.sh stop            # shut the model server down
# The model server keeps running between demo runs, so the second start is instant.
# Cloud Bursting reclaims GPUs that sit idle for about 20 minutes: start it about 10 minutes
# before you present and run a warm-up question.
SCRATCH=/scratch/$USER/clarify-sql
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVL=$SCRATCH/env/overlay-50G-10M.ext3:ro
MODEL=${GEN_MODEL:-Qwen/Qwen2.5-Coder-32B-Instruct-AWQ}
REPO=$(pwd)
LOG=$REPO/runs/vllm_demo.log
PIDFILE=$REPO/runs/vllm_demo.pid
ENVS="source /ext3/env.sh; export HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=/scratch/$USER/.cache/vllm"
mkdir -p "$REPO/runs"

if [ "$1" = "stop" ]; then
  [ -f "$PIDFILE" ] && kill "$(cat "$PIDFILE")" 2>/dev/null && echo "model server stopped"
  rm -f "$PIDFILE"; exit 0
fi
[ -f demo/cli.py ] || { echo "Run this from the repository root."; exit 1; }
command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 || { echo "No GPU in this session: start an OOD session with 1 GPU (c12m85-a100-1)."; exit 1; }

if ! curl -s localhost:8000/v1/models >/dev/null; then
  echo "Starting $MODEL on the GPU (log: runs/vllm_demo.log)…"
  setsid singularity exec --nv --overlay $OVL $SIF /bin/bash -c \
    "$ENVS; vllm serve $MODEL --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.90" \
    > "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDFILE"
  for i in $(seq 90); do
    curl -s localhost:8000/v1/models >/dev/null && break
    kill -0 "$(cat "$PIDFILE")" 2>/dev/null || { echo "The model server stopped; last lines of the log:"; tail -n 20 "$LOG"; exit 1; }
    printf "."; sleep 10
  done
  echo
  curl -s localhost:8000/v1/models >/dev/null || { echo "Model not ready after 15 minutes; see runs/vllm_demo.log"; exit 1; }
fi
echo "Model ready."
export GEN_BASE_URL=http://localhost:8000/v1 GEN_API_KEY=EMPTY GEN_MODEL=$MODEL
if [ "$1" = "web" ]; then
  NODE=$(hostname -s); PORT=${WEB_PORT:-8501}
  echo
  echo "Open this in your browser (same browser you use for OOD, VPN on):"
  echo "  https://ood.burst.hpc.nyu.edu/node/$NODE/$PORT/"
  echo "Choose 'Live model' as the candidate source. Ctrl+C here stops the page (the model keeps running)."
  echo
  exec singularity exec --overlay $OVL $SIF /bin/bash -c 'source /ext3/env.sh && cd "$0" && streamlit run demo/app.py \
    --server.port "$1" --server.address 0.0.0.0 --server.baseUrlPath "node/$2/$1" --server.headless true \
    --server.enableCORS false --server.enableXsrfProtection false --browser.gatherUsageStats false' "$REPO" "$PORT" "$NODE"
fi
exec singularity exec --overlay $OVL $SIF /bin/bash -c 'source /ext3/env.sh && cd "$0" && python demo/cli.py "$@"' "$REPO" "$@"
