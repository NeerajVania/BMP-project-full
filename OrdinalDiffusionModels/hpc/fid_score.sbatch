#!/bin/bash
# Paper-style FID, step 3: score every finished set against the shared real pool.
#   cd ~/BMP-project/OrdinalDiffusionModels
#   sbatch hpc/fid_score.sbatch
# Sets that do not exist yet are skipped, so it can be run after each generator finishes.
# Output: out/fid_fair/fid_results.csv + a Markdown table at the end of fidscore-<job>.out
#SBATCH --job-name=ori-fidscore
#SBATCH --account=f202691001
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=fidscore-%j.out
#SBATCH --error=fidscore-%j.err

set -euo pipefail
UPO="$HOME/upstream_ODM/out/fid_fair"

module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 TORCH_HOME="$HOME/.cache/torch" TMPDIR="$HOME/tmp"

SETS=(--set real=out/fid_fair/real_by_grade --set ours_v3=out/fid_fair/ours_v3)
for d in "$UPO"/paper_*; do
  [ -d "$d" ] && SETS+=(--set "$(basename "$d")=$d")
done

echo "=== job $SLURM_JOB_ID $(date '+%F %T') on $(hostname) ==="
python fid_fair/score_fid.py "${SETS[@]}"
echo "=== done $(date '+%F %T') ==="
