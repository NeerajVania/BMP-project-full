#!/bin/bash
# Rectified Flow v3 training (see configs/rectified_flow_v3.yaml for what changed).
#   cd ~/BMP-project/OrdinalDiffusionModels
#   DRYRUN=1 sbatch hpc/train_rf_v3.sbatch     # ~3 min end-to-end check first
#   sbatch hpc/train_rf_v3.sbatch              # the real run
#   tail -f rf3-<jobid>.out
#
# No RETFound needed: structure conditioning is off in v3.
#SBATCH --job-name=ori-rf3
#SBATCH --account=f202691001
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=rf3-%j.out
#SBATCH --error=rf3-%j.err

set -euo pipefail

echo "=== job $SLURM_JOB_ID start $(date '+%F %T') ==="
echo "node : $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"

cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PROGRESS_EVERY=20
# Keep checkpoint temp files on /home so the final rename is atomic (see train_rf.sbatch).
export TMPDIR="$HOME/tmp"
mkdir -p "$TMPDIR"
export TORCH_HOME="$HOME/.cache/torch"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1

# A previous DRYRUN=1 job leaves a ~2.1 GB checkpoint in ./out_rf_v3_dryrun;
# drop it before the real run so it does not count against the quota guard.
if [ "${DRYRUN:-0}" != "1" ]; then rm -rf ./out_rf_v3_dryrun; fi

# Quota guard. Without RETFound the LightningModule holds ~531 M parameters
# (DiT 459 M + frozen VAE 49 M + FID Inception 24 M), so a weights-only .ckpt
# is ~2.1 GB, and save_top_k=1 briefly holds two of them: ~4.3 GB. The first
# run needed 8 GB only because RETFound (304 M) was inside the module.
avail_mb=$(( 25600 - $(du -sm "$HOME" 2>/dev/null | cut -f1) ))
echo "home quota headroom: ${avail_mb} MB"
if [ "$avail_mb" -lt 5000 ]; then
  echo "ERROR: need ~5 GB free for v3 checkpoints; only ${avail_mb} MB available." >&2
  exit 1
fi

EXTRA=()
if [ "${DRYRUN:-0}" = "1" ]; then
  echo "*** DRY RUN: 20 train / 5 val batches, 1 epoch, ./out_rf_v3_dryrun ***"
  export LIMIT_TRAIN_BATCHES=20 LIMIT_VAL_BATCHES=5 PROGRESS_EVERY=5
  EXTRA=(--max_epochs 1 --training/out_dir ./out_rf_v3_dryrun)
fi

python hpc/train_rf_hpc.py \
  --cfg configs/rectified_flow_v3.yaml \
  --data/num_workers "$SLURM_CPUS_PER_TASK" \
  "${EXTRA[@]}"

echo "=== job $SLURM_JOB_ID end $(date '+%F %T') ==="
