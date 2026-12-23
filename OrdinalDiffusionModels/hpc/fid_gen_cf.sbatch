#!/bin/bash
# Counterfactual FID, step 1: OUR v3 model edits 2000 real eyes (400 per grade) to all
# five DR grades with Heun inversion at tau 0.8 (cf_v3.py's default). Array task i
# does every 5th source, so each task has the same mix of source grades.
#   cd ~/BMP-project/OrdinalDiffusionModels
#   sbatch hpc/fid_gen_cf.sbatch              # 400 sources per grade -> 2000 per target
#   sbatch --array=2 hpc/fid_gen_cf.sbatch    # re-run part 2 only (resumes)
#   sbatch --export=ALL,NPARTS=4 --array=0-3 hpc/fid_gen_cf.sbatch 200 \
#       --sources out/fid_fair/cf_sources_v1.csv --cfg 2 3   # same eyes, other CFG
# Arguments after the first are passed on to fid_fair/gen_cf_ours.py.
# Needs out/fid_fair/real_sets.csv (make_real_pool.py) for the source draw.
# Output: out/fid_fair/cf_v3_heun0.8/{0..4}/<source>.png; logs fidcf-<job>_<task>.out
#SBATCH --job-name=ori-fidcf
#SBATCH --account=f202691001
#SBATCH --partition=rtx6000-fullgpu
#SBATCH --gres=gpu:rtx_pro:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --array=0-4
#SBATCH --output=fidcf-%A_%a.out
#SBATCH --error=fidcf-%A_%a.err

set -euo pipefail
PER_GRADE="${1:-400}"
NPARTS="${NPARTS:-5}"                      # fixed per run, so --array=<i> re-runs part i

module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 TORCH_HOME="$HOME/.cache/torch" TMPDIR="$HOME/tmp"

echo "=== job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} $(date '+%F %T') on $(hostname): cf v3 heun 0.8 part $SLURM_ARRAY_TASK_ID/$NPARTS ==="
python fid_fair/gen_cf_ours.py --per_grade "$PER_GRADE" \
    --part "$SLURM_ARRAY_TASK_ID" --nparts "$NPARTS" "${@:2}"
echo "=== done $(date '+%F %T') ==="
