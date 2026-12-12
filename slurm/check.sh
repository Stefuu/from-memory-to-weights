#!/bin/bash
# The second check over every adapter saved so far. One GPU, about 1 minute per adapter.
#   sbatch --wckey=<tag> --gpus=1 --time=01:00:00 --mem=64G --cpus-per-task=8 slurm/check.sh
set -euo pipefail
for C in /shared/cache/huggingface/hub /data/cache/huggingface/hub; do
  [ -z "${HF_HUB_CACHE:-}" ] && [ -d "$C" ] && export HF_HUB_CACHE="$C"
done
export HF_HUB_OFFLINE=1
cd "$SLURM_SUBMIT_DIR"
source "$HOME/venvs/m2w/bin/activate"
V="$(python -c 'import nvidia, os; print(os.path.dirname(nvidia.__path__[0]))')/nvidia"
export LD_LIBRARY_PATH="$(ls -d "$V"/*/lib | paste -sd:):${LD_LIBRARY_PATH:-}"
DATA="${M2W2_DATA:-/data/m2w2}"
# rule 1 (as first written) goes to check/, rule 2 (end-of-reply token ignored) to check_rule2/
python check.py --adapters "$DATA/results/adapters" --out "$DATA/check" --code "$DATA/magicoder_python.jsonl"
python check.py --adapters "$DATA/results/adapters" --out "$DATA/check_rule2" --code "$DATA/magicoder_python.jsonl" --ignore-end
