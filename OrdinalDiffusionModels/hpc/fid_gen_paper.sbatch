#!/bin/bash
# Paper-style FID, step 2b: the PAPER'S released equistruct model, noise start,
# one array task per DR grade. Submit from THIS repo; the job cds to ~/upstream_ODM.
#   cd ~/BMP-project/OrdinalDiffusionModels
#   sbatch hpc/fid_gen_paper.sbatch                 # 2000/grade, their released sampler (w ramp 4 -> 0.5)
#   sbatch hpc/fid_gen_paper.sbatch 2000 --fixed_w  # same, guidance fixed at 4 as the paper text says
# Resumable: submit again with the same arguments to finish cut-off tasks.
# Output: ~/upstream_ODM/out/fid_fair/paper_equistruct_gw4.0[_fixed]/{0..4}/*.png
#SBATCH --job-name=ori-fidpaper
#SBATCH --account=f202691001
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-4
#SBATCH --output=fidpaper-%A_%a.out
#SBATCH --error=fidpaper-%A_%a.err

set -euo pipefail
N="${1:-2000}"
EXTRA="${2:-}"                       # optional: --fixed_w
UP="$HOME/upstream_ODM"
GEN="$SLURM_SUBMIT_DIR/fid_fair/gen_paper.py"

module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
export PYTHONUNBUFFERED=1 TORCH_HOME="$HOME/.cache/torch" TMPDIR="$HOME/tmp"
cd "$UP"

echo "=== job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} $(date '+%F %T') on $(hostname): paper equistruct grade $SLURM_ARRAY_TASK_ID n $N $EXTRA ==="
python "$GEN" --grade "$SLURM_ARRAY_TASK_ID" --n "$N" $EXTRA
echo "=== done $(date '+%F %T') ==="
