# Running on NYU HPC (Cloud Bursting)

The course provides GPUs through **HPC Cloud Bursting**; this is the only compute we use (no paid APIs).
Everything below was tested end to end on Nov 27, 2026: environment setup, both model servers, and a full live run of `experiments/collect.py` on the demo items.

| | |
|---|---|
| Portal | <https://ood.burst.hpc.nyu.edu/> (NYU VPN required off campus; use **NYU-NET Traffic Only**, or **All Traffic** if the portal does not load) |
| Slurm account | `csci_ga_3033_91-2026fa` |
| Budget | 300 GPU hours **per student** |
| Partitions | `n2c48m24` CPU only · `c12m85-a100-1` 1×A100 40 GB · `c24m170-a100-2` 2×A100 40 GB |
| Do **not** use | the Torch cluster (course policy) |
| Auto-shutdown | GCP instances with low GPU utilisation for 20 minutes are killed. Run models through `sbatch` (below), not in idle notebooks. |

## Models

| Role | Model | GPU | Notes |
|---|---|---|---|
| `GEN` generator / verifier / judges | `Qwen/Qwen2.5-Coder-32B-Instruct-AWQ` | 0 | 18.3 GB weights, ~15 GB KV cache, ~60k tokens |
| `SIM` simulated user | `microsoft/phi-4` (14B) | 1 | different model family, as the proposal requires; ~29 GB in bf16 |

Simulator choice: the first AMBROSIA dev pilot used `mistralai/Mistral-7B-Instruct-v0.3`, which rejected every option in 3 of the 9 cases where the intended reading was offered (once when all five options matched the intent). With Phi-4 on the same 40 items, asking no longer lowered accuracy (all strategies EX 0.55 vs S0 0.55, previously 0.45 vs 0.55). Override with `SIM_MODEL=... sbatch hpc/run_live.sbatch ...`.

Both are served with vLLM's OpenAI-compatible server, so `src/models.py` needs no code change: `hpc/run_live.sbatch` sets `GEN_BASE_URL=http://localhost:8000/v1` and `SIM_BASE_URL=http://localhost:8001/v1`.
Cost columns stay empty (no `*_PER_M` prices); report GPU time instead (latency columns + job wall time).

## Files in `hpc/`

| File | What it does |
|---|---|
| `setup_env.sh` | One-time setup: overlay image, Miniforge, vLLM + `requirements.txt`, model weights, tests |
| `run_live.sbatch` | 2-GPU job: start both model servers, run one Python command, shut down |
| `py.sh` | Run Python in the same environment on a CPU node (reports, figures, tests) |

Where things live (per user, under `/scratch/$USER/clarify-sql/`):

```
env/overlay-50G-10M.ext3   # conda + packages (mounted at /ext3 inside the container)
models/                    # Hugging Face cache (HF_HOME)
repo/                      # this repository
```

## One-time setup (about 45 minutes, mostly unattended)

1. **Start a CPU session.** Portal → *Interactive Apps* → *Jupyter Notebook*:
   Number of GPUs `0`, account `csci_ga_3033_91-2026fa`, partition `n2c48m24`, 4 hours → *Launch* → *Connect to Jupyter* → *File → New → Terminal*.
2. **Clone the repo.** The repo is private, so the password prompt needs a GitHub **fine-grained personal access token** (GitHub → Settings → Developer settings → Fine-grained tokens; repository access: only this repo; permission *Contents: Read and write*). Never paste the token anywhere but the terminal.
   ```bash
   mkdir -p /scratch/$USER/clarify-sql && cd /scratch/$USER/clarify-sql
   git clone https://github.com/MarqueseYang/LLM-FinalProject.git repo
   cd repo
   ```
3. **Run the setup script** (re-runnable; it resumes where it stopped):
   ```bash
   nohup bash hpc/setup_env.sh > setup.log 2>&1 &
   tail -n 5 setup.log          # check progress; do not use tail -f in the web terminal
   ```
   It ends with the test summary and `Setup finished`. Needs ~120 GB in `/scratch/$USER`.

## Running experiments

Always submit from the repo root:

```bash
cd /scratch/$USER/clarify-sql/repo
git pull
mkdir -p runs
sbatch hpc/run_live.sbatch experiments/collect.py --mode live \
  --data data/demo/demo.jsonl --out runs/pilot-demo.jsonl
```

Many runs (e.g. 4 ICL modes × 3 runs): the cloud partition starts only a few 2-GPU jobs at a time and may cancel queued ones, so put the commands in one file and run them in a single job, where the models load once:

```bash
for cfg in zero few retrieved cot; do for r in 1 2 3; do
  echo "experiments/collect.py --mode live --data data/ambrosia/dev.jsonl --icl $cfg --bank data/ambrosia/train_bank.jsonl --gen-style enumerate --run $r --generation-only --resume --out runs/icl-$cfg-$r.jsonl"
done; done > runs/icl.cmds
sbatch hpc/run_live.sbatch --batch runs/icl.cmds
```

Cloud nodes can be cancelled or stopped mid-run. With `--resume`, resubmitting the same command file continues each output where it stopped (finished files are skipped, a half-written last line is dropped; different settings are refused). Generation-only runs need no simulator and fit the 1-GPU partition, which is usually scheduled sooner:

```bash
SIM_MODEL=none sbatch -p c12m85-a100-1 --gres=gpu:1 -c 8 --mem=64G hpc/run_live.sbatch --batch runs/icl.cmds
```

Several independent runs of one experiment (e.g. the three test runs) can share one 2-GPU job and run **at the same time** against the same servers; vLLM batches their requests, so the job takes about as long as a single run:

```bash
for r in 1 2 3; do
  echo "experiments/collect.py --mode live --data data/ambrosia/test.jsonl --icl retrieved --bank data/ambrosia/train_bank.jsonl --gen-style enumerate --run $r --resume --out runs/test-$r.jsonl"
done > runs/test.cmds
PARALLEL=1 sbatch hpc/run_live.sbatch --batch runs/test.cmds
```

`sbatch` prints the job number. Then:

```bash
squeue -u $USER                       # PD = queued, CF = starting the cloud node, R = running; gone = finished
tail -n 20 runs/slurm-<jobid>.out     # "servers ready", then the script's output, then "done ... exit 0"
tail -n 20 runs/vllm_gen_<jobid>.log  # model server logs, if something failed
scancel <jobid>                       # stop a job
```

Timing from the pilot: ~1–3 min for the cloud node, ~5 min to load both models, then about 4–10 s per item (more when revisions trigger). A 300-item run is roughly 30–60 minutes, i.e. 1–2 GPU hours (2 GPUs × wall time).

Analysis that does not call a model runs on the CPU session:

```bash
bash hpc/py.sh experiments/report.py runs/pilot-demo.jsonl --k 4 --out runs/pilot-demo
bash hpc/py.sh -m pytest -q tests
```

Any command from the main README's *Experiments* section works the same way: put `sbatch hpc/run_live.sbatch` in front of `collect.py` calls and `bash hpc/py.sh` in front of everything else.
`runs/` is git-ignored; copy final outputs to `results/` before committing.

## Gotchas we hit

- **The Number of GPUs field must match the partition** in the Jupyter form (0 for `n2c48m24`, 1 for `c12m85-a100-1`); otherwise Slurm says the partition is invalid.
- **`mkdir -p runs` before `sbatch`.** Slurm writes `runs/slurm-<jobid>.out` before the script starts; if the folder is missing the job dies silently.
- **`collect.py --out` must be a new file name** (it refuses to overwrite).
- **Use absolute paths** for the overlay; relative paths resolve against your home directory.
- **Only one writer for the overlay.** `:rw` (installing packages) fails while any job or terminal has it mounted `:ro`.
- **The web terminal does not pass Ctrl+C reliably.** Avoid `tail -f`; if a terminal hangs, open a new one (*File → New → Terminal*).
- **Background processes die with the Jupyter session.** Long work goes through `sbatch`; `nohup` is only for setup tasks inside a session that will stay open.
- **Delete idle GPU sessions** in *My Interactive Sessions*; they spend GPU hours.

## Changes made after the pilot (Nov 27)

Running the demo items with real models exposed four issues; all are fixed in `src/` and should be described in the report's method section:

1. **Gate refused vague questions** ("large loans" → "unanswerable"). The gate prompt now states that vague business terms are resolvable ambiguity.
2. **Invented category values and off-scale thresholds** (e.g. `status = 'delinquent'`, `amount > 100000` on a table whose amounts are 8,000–30,000). The schema shown to the model now lists the distinct values of low-cardinality text columns and the min/max/mean of numeric columns.
3. **No temperature was sent**, so vLLM used Qwen's default (0.7) for every call. Now generation uses `GEN_TEMPERATURE` (default 0.7) and all judgments (gate, verifier, revision, S2/S3, simulator) use 0.
4. **Free-text JSON.** Requests now use `response_format` with the Pydantic JSON schema (disable per role with `GEN_JSON_SCHEMA=0` / `SIM_JSON_SCHEMA=0` for providers that lack it). Results that are a single row of 0/NULL now trigger the repair loop, like empty results.

## Changes made after the AMBROSIA dev pilot (Nov 28)

The first 40-item AMBROSIA dev run lost most points to (a) the gate refusing clear questions that need set logic ("the risk name common to all bank products"), (b) the intended reading never being generated (coverage 0.56), partly because candidates added extra columns (e.g. `format_name, description` when only `description` was asked) and partly because all candidates collapsed onto the dominant reading of attachment and scope questions, and (c) the simulator rejecting matching options. Changes:

1. Gate prompt: joins, grouping, counting and set logic over existing tables are answerable.
2. Generation prompt: select only the columns the question asks for.
3. `collect.py --gen-style enumerate` (recorded in the evidence as `gen_style`): the generator first checks the question for scope, attachment, vagueness and the schema-level ambiguity types and spreads the N candidates across distinct readings; `default` keeps the original behaviour. This is an ablation on candidate diversity.
4. S3's taxonomy now names scope and attachment ambiguity as well (shared constant `AMBIGUITY_TYPES` in `src/models.py`).

Open observation for the error analysis: on very small tables, different thresholds can return the same answer by coincidence, so execution consensus (S4) does not ask even when readings differ.
