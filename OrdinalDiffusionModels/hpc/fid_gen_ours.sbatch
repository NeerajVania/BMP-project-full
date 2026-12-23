#!/bin/bash
# Paper-style FID, step 2a: OUR v3 model, noise start, one array task per DR grade.
#   cd ~/BMP-project/OrdinalDiffusionModels
#   sbatch hpc/fid_gen_ours.sbatch            # 2000 images per grade
#   sbatch hpc/fid_gen_ours.sbatch 10000      # the paper's 10,000 per grade
# Resumable: submit again with the same N to finish tasks that were cut off.
# Output: out/fid_fair/ours_v3/{0..4}/*.png; logs fidours-<job>_<grade>.out
#SBATCH --job-name=ori-fidours
#SBATCH --account=f202691001
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-4
#SBATCH --output=fidours-%A_%a.out
#SBATCH --error=fidours-%A_%a.err

set -euo pipefail
N="${1:-2000}"

module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 TORCH_HOME="$HOME/.cache/torch" TMPDIR="$HOME/tmp"

echo "=== job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} $(date '+%F %T') on $(hostname): ours v3 grade $SLURM_ARRAY_TASK_ID n $N ==="
python fid_fair/gen_ours.py --grade "$SLURM_ARRAY_TASK_ID" --n "$N"
echo "=== done $(date '+%F %T') ==="
