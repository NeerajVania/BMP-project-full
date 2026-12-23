#!/bin/bash
# FALLBACK: full 35-epoch RF run WITHOUT structural conditioning.
# Use only if hpc/prefetch_retfound.sh failed with GatedRepoError/401.
#   cd ~/BMP-project/OrdinalDiffusionModels && sbatch hpc/train_rf_nostruct.sbatch
#SBATCH --job-name=ori-rf-ns
#SBATCH --account=f202691001
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=rfns-%j.out
#SBATCH --error=rfns-%j.err

set -euo pipefail

echo "=== job $SLURM_JOB_ID start $(date '+%F %T') on $(hostname) ==="
echo "NOTE: structural conditioning DISABLED (no RETFound)."
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"

cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PROGRESS_EVERY=20
export TORCH_HOME="$HOME/.cache/torch"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1

python hpc/train_rf_hpc.py \
  --cfg configs/rectified_flow_nostruct.yaml \
  --data/num_workers "$SLURM_CPUS_PER_TASK"

echo "=== job $SLURM_JOB_ID end $(date '+%F %T') ==="
