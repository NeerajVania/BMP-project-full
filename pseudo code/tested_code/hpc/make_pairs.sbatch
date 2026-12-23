#!/bin/bash
# Plan P1, step 1: v3 makes healthier versions of ~5,100 real diseased training eyes, plus 1,500 forward rows (about 14,000 rows).
#   cd ~/BMP-project/OrdinalDiffusionModels
#   sbatch --time=00:10:00 hpc/make_pairs.sbatch --limit 4 --check 1 --out out/bench/pairs_test.pt     # first, 2 minutes
#   sbatch hpc/make_pairs.sbatch                                                                       # then: ~2 h 15 min, ~2.3 tokens
#SBATCH --job-name=ori-pairs
#SBATCH --account=f202691001
#SBATCH --partition=rtx6000-fullgpu
#SBATCH --gres=gpu:rtx_pro:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:30:00
#SBATCH --output=pairs-%j.out
#SBATCH --error=pairs-%j.err
set -euo pipefail
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" TORCH_HOME="$HOME/.cache/torch" TMPDIR="$HOME/tmp"
used_mb=$(du -sm "$HOME" 2>/dev/null | cut -f1)
echo "home: ${used_mb} MB used of 25600 (this job writes ~550 MB)"
[ $(( 25600 - used_mb )) -ge 700 ] || { echo "ERROR: free some space first" >&2; exit 1; }
python fid_fair/make_pairs.py --out out/bench/pairs_v3_cfg4.pt "$@"
