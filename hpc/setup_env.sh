#!/bin/bash
# One-time setup of the Python environment and model weights on NYU HPC Cloud Bursting.
# Run it from the repo root in a CPU session (partition n2c48m24, 0 GPUs, 4 hours):
#   bash hpc/setup_env.sh
# Safe to re-run: finished steps are skipped and downloads resume.
# Needs ~110 GB in /scratch/$USER: overlay ~56 GB + model weights ~55 GB.
set -euo pipefail

REPO=$(pwd)
SCRATCH=/scratch/$USER/clarify-sql
SIF=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
OVERLAY=$SCRATCH/env/overlay-50G-10M.ext3
GEN_MODEL=${GEN_MODEL:-Qwen/Qwen2.5-Coder-32B-Instruct-AWQ}
SIM_MODEL=${SIM_MODEL:-mistralai/Mistral-7B-Instruct-v0.3}

[ -f "$REPO/requirements.txt" ] || { echo "Run this from the repo root."; exit 1; }
mkdir -p "$SCRATCH/env" "$SCRATCH/models" "/scratch/$USER/.cache"

# 1) Writable overlay image (holds conda + packages; 50 GB, 10M files)
if [ ! -f "$OVERLAY" ]; then
  echo "== Copying overlay template (a few minutes)"
  cp -p /share/apps/overlay-fs-ext3/overlay-50G-10M.ext3.gz "$SCRATCH/env/"
  gunzip "$OVERLAY.gz"
fi

# 2) Miniforge + vLLM + project requirements, inside the overlay (read-write)
echo "== Installing Python packages into the overlay (10-20 min the first time)"
singularity exec --overlay "$OVERLAY:rw" "$SIF" /bin/bash -c "
set -e
if [ ! -d /ext3/miniforge3 ]; then
  cd /ext3
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash Miniforge3-Linux-x86_64.sh -b -p /ext3/miniforge3
  rm Miniforge3-Linux-x86_64.sh
fi
cat > /ext3/env.sh << 'EOF'
#!/bin/bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
export PATH=/ext3/miniforge3/bin:\$PATH
export PIP_CACHE_DIR=/scratch/\$USER/.cache/pip
export HF_HOME=/scratch/\$USER/clarify-sql/models
export VLLM_CACHE_ROOT=/scratch/\$USER/.cache/vllm
EOF
source /ext3/env.sh
pip install -q vllm pytest
pip install -q -r '$REPO/requirements.txt'
python -c 'import vllm, torch; print(\"vllm\", vllm.__version__, \"torch\", torch.__version__)'
"

# 3) Model weights (read-only overlay is enough; resumable)
echo "== Downloading model weights to $SCRATCH/models"
singularity exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
source /ext3/env.sh
hf download $GEN_MODEL
hf download $SIM_MODEL
"

# 4) Offline tests (no GPU, no API)
echo "== Running the test suite"
singularity exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
source /ext3/env.sh && cd '$REPO' && python src/fixtures.py && python -m pytest -q tests
"
echo "== Setup finished. Next: mkdir -p runs && sbatch hpc/run_live.sbatch experiments/collect.py --mode live --data data/demo/demo.jsonl --out runs/pilot-demo.jsonl"
