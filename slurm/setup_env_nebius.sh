#!/bin/bash
# Nebius cluster (B200 GPUs) only. Its GPUs need a newer PyTorch than requirements.txt pins
# (torch 2.5.1 has no B200 support), so torch is pinned separately here and the exact versions that
# were installed are written to requirements-nebius.lock.txt, which belongs in the repo.
# CPU-only job, no project tag needed:
#   sbatch --time=00:30:00 --cpus-per-task=4 --mem=16G --job-name=m2w-setup slurm/setup_env_nebius.sh
set -euo pipefail
rm -rf "$HOME/venvs/m2w"
python3 -m venv "$HOME/venvs/m2w"
PIP="$HOME/venvs/m2w/bin/pip"
"$PIP" install --quiet --upgrade pip
# torch must match the driver (CUDA 13.0). The default wheel on 2026-12-08 was 2.15.0+cu132 and
# failed at the first forward pass with CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED.
"$PIP" install --quiet torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
"$PIP" install --quiet transformers==4.45.2 peft==0.13.2 accelerate==1.0.1
"$PIP" freeze > "${SLURM_SUBMIT_DIR:-.}/requirements-nebius.lock.txt"
"$HOME/venvs/m2w/bin/python" -c "import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__, torch.version.cuda)"
