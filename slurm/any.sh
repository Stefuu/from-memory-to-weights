#!/bin/bash
# Run one python command with the environment set up:  sbatch ... slurm/any.sh summaries.py --out ...
set -euo pipefail
for C in /shared/cache/huggingface/hub /data/cache/huggingface/hub; do
  [ -z "${HF_HUB_CACHE:-}" ] && [ -d "$C" ] && export HF_HUB_CACHE="$C"
done
export HF_HUB_OFFLINE=1
cd "$SLURM_SUBMIT_DIR"
source "$HOME/venvs/m2w/bin/activate"
V="$(python -c 'import nvidia, os; print(os.path.dirname(nvidia.__path__[0]))')/nvidia"
export LD_LIBRARY_PATH="$(ls -d "$V"/*/lib | paste -sd:):${LD_LIBRARY_PATH:-}"
python "$@"
