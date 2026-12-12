#!/bin/bash
# One-off: build the Python environment in your home (shared storage, visible from every node).
# Uses uv, as the team's cluster guide recommends (the compute nodes have no python3-venv).
# First, once, on the login node:   curl -LsSf https://astral.sh/uv/install.sh | sh
# Then, CPU-only job, so no project tag is needed:
#   sbatch --time=00:30:00 --cpus-per-task=4 --mem=16G --job-name=m2w-setup slurm/setup_env.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
rm -rf "$HOME/venvs/m2w"
uv venv --python 3.11 "$HOME/venvs/m2w"
uv pip install --python "$HOME/venvs/m2w/bin/python" -r "${SLURM_SUBMIT_DIR:-.}/requirements.txt"
"$HOME/venvs/m2w/bin/python" -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__, torch.version.cuda)"
