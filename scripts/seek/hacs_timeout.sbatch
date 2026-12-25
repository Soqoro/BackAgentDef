#!/usr/bin/env bash
#SBATCH --job-name=seek-timeout
#SBATCH --partition=RTXA6Kq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "$HOME/BackAgentDef"
: "${SLURM_JOB_ID:?Slurm required}"
[[ $# == 3 ]] || exit 2
unset PYTHONPATH PYTHONHOME
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
# No activation or intermediate GPU job. Keep Slurm's GPU visibility.
exec "$HOME/miniconda3/envs/webshop_torchfix/bin/python" -B -u \
    scripts/seek/run_hacs_timeout_continuation.py execute \
    --packet "$1" --implementation-review "$2" --authorize-execution "$3"
