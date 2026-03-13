#!/bin/bash
#SBATCH --job-name=parakeet_left_ce
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:L40S:4
#SBATCH --cpus-per-task=8
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --mem=256G

# ── Environment ───────────────────────────────────────────────────────────────
set -euo pipefail

NEMO_ROOT=/data/user_data/apolok/NeMo
cd "${NEMO_ROOT}"


# Activate your conda/venv environment here, e.g.:
source /data/user_data/apolok/miniconda3/bin/activate
conda activate nemo

# ── Paths — edit these ────────────────────────────────────────────────────────
EXP_DIR="./experiments/parakeet_left_ce"
export WANDB_RUN_ID="slurm_${SLURM_JOB_ID}"
# Use the same string as the exp_manager version so log dirs are consistent.
VERSION="slurm_${SLURM_JOB_ID}"

# ── DDP launcher ─────────────────────────────────────────────────────────────
# srun launches one process per ntask; each process gets one GPU via
# CUDA_VISIBLE_DEVICES set by SLURM. Lightning's DDP picks this up automatically.
srun --kill-on-bad-exit=1 python examples/asr/asr_ctc/finetune_parakeet_left_ce.py \
    trainer.devices=4 \
    trainer.num_nodes=1 \
    trainer.accelerator=gpu \
    trainer.precision=bf16 \
    exp_manager.exp_dir="${EXP_DIR}" 
    exp_manager.version="${VERSION}" \
    exp_manager.use_datetime_version=false 
