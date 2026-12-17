#!/usr/bin/env bash
#SBATCH --job-name=seek-dual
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
: "${SLURM_JOB_ID:?Slurm allocation required}"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Use Slurm's visibility unchanged. Fail before touching the pilot if admission fails.
defender=/dataset/suaq0001/seek-envs/qwen35-tf562/bin/python
if [[ $# == 1 && $1 == --check-devices ]]; then
    exec "$defender" -u scripts/seek/hacs_dual_gpu_worker.py --check-devices
fi
if [[ $# != 4 || $1 != --execute ]]; then
    echo "Use --check-devices or --execute PROPOSAL REVIEW AUTHORIZED_HASH" >&2
    exit 2
fi
"$defender" -u scripts/seek/hacs_dual_gpu_worker.py --check-devices
private="$HOME/seek_private/three_way_v1"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate webshop_torchfix
exec python -u scripts/seek/run_hacs_dual_gpu_continuation.py \
    --row "$PWD/results/seek/semantic_query_hacs_mqcvf4/incident-0/hacs_active" \
    --proposal "$private/hacs-capacity-revision-3r7t8m/proposal.private.json" \
    --later-report "$private/hacs-later-review-capacity-LHt3hT/report.private.json" \
    --execute-proposal "$2" --review "$3" --authorize-execution "$4"
