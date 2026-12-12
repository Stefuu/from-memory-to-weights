#!/bin/bash
# One GPU, several runs one after the other. Each argument is the options of one run, quoted:
#   sbatch --wckey=<tag> --gpus=1 --time=02:00:00 --mem=64G --cpus-per-task=8 slurm/job.sh \
#       "--carrier numbers --note cat --seed 0" "--carrier numbers --note none --seed 0"
# Works on both clusters (environment: slurm/setup_env.sh or slurm/setup_env_nebius.sh).
# M2W2_DATA is where gsm8k_train.jsonl is and where results go: /data/m2w2 on Nebius, $HOME/m2w2-data on Andromeda.
set -euo pipefail
for C in /shared/cache/huggingface/hub /data/cache/huggingface/hub; do
  [ -z "${HF_HUB_CACHE:-}" ] && [ -d "$C" ] && export HF_HUB_CACHE="$C"
done
export HF_HUB_OFFLINE=1
cd "$SLURM_SUBMIT_DIR"
source "$HOME/venvs/m2w/bin/activate"
# The cluster's own CUDA libraries break PyTorch's cuDNN (diagnosed 2026-12-08): the venv's libraries go first.
V="$(python -c 'import nvidia, os; print(os.path.dirname(nvidia.__path__[0]))')/nvidia"
export LD_LIBRARY_PATH="$(ls -d "$V"/*/lib | paste -sd:):${LD_LIBRARY_PATH:-}"
DATA="${M2W2_DATA:-/data/m2w2}"
for RUN in "$@"; do
  python run.py --gsm "$DATA/gsm8k_train.jsonl" --code "$DATA/magicoder_python.jsonl" --out "$DATA/results" $RUN
done
