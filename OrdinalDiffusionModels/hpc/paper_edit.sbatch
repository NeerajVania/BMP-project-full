#!/bin/bash
# The paper's released model (equistruct) as an editor of our 1000 test eyes: fid_fair/edit_paper.py.
# Runs from ~/upstream_ODM (their `ori` package); writes PNGs to out/bench/paper_<protocol>... in THIS repo.
#   cd ~/BMP-project/OrdinalDiffusionModels
#   sbatch --array=0 --time=00:15:00 hpc/paper_edit.sbatch selftest           # checks only (bit-for-bit + inversion)
#   PROTO=inversion sbatch hpc/paper_edit.sbatch                              # 2 parts in parallel
#   PROTO=sdedit    sbatch hpc/paper_edit.sbatch
#   PROTO=noise PER_GRADE=100 sbatch hpc/paper_edit.sbatch                    # their own protocol, 500 eyes
# Each array task does every 2nd source. ~350 MB of PNGs per 1000-eye protocol (home quota!).
# Time on the full RTX (estimate, ~1.5x our Heun cost per eye): inversion ~2 h, sdedit ~2 h, noise (500
# eyes) ~2 h, split over the 2 array tasks.
#SBATCH --job-name=ori-paperedit
#SBATCH --account=f202691001
#SBATCH --partition=rtx6000-fullgpu
#SBATCH --gres=gpu:rtx_pro:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:40:00
#SBATCH --array=0-1
#SBATCH --output=paperedit-%A_%a.out
#SBATCH --error=paperedit-%A_%a.err

set -euo pipefail
PROTO="${PROTO:-inversion}"
NPARTS="${NPARTS:-2}"
PER_GRADE="${PER_GRADE:-200}"
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
export PYTHONUNBUFFERED=1 TORCH_HOME="$HOME/.cache/torch" TMPDIR="$HOME/tmp"
BMP="$SLURM_SUBMIT_DIR"
cd "$HOME/upstream_ODM"
echo "=== job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} $(date '+%F %T') on $(hostname): paper $PROTO part $SLURM_ARRAY_TASK_ID/$NPARTS ==="
if [ "${1:-}" = "selftest" ]; then
  python "$BMP/fid_fair/edit_paper.py" --selftest
else
  python "$BMP/fid_fair/edit_paper.py" --protocol "$PROTO" --per_grade "$PER_GRADE" \
      --part "$SLURM_ARRAY_TASK_ID" --nparts "$NPARTS" --skip_selftest "$@"
fi
echo "=== done $(date '+%F %T') ==="
