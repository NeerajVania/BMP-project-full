#!/bin/bash
# v3 itself on the 1000 test eyes with fid_fair/gen_cf_acq.py, saving latents (fp16) so every decoder can be
# scored on the same edits. METHOD picks the editing algorithm; arguments go to gen_cf_acq.py.
#   cd ~/BMP-project/OrdinalDiffusionModels
#   METHOD=inversion sbatch hpc/v3_bench.sbatch --verify            # our default (Heun 0.8, CFG 3) + check vs rf_sampler
#   METHOD=sdedit    sbatch hpc/v3_bench.sbatch --tau 0.6           # SDEdit (Meng et al. 2022)
#   METHOD=rfinv     sbatch hpc/v3_bench.sbatch --steps 28          # RF-Inversion (Rout et al. 2025)
#   METHOD=inversion TAG=v3_euler sbatch hpc/v3_bench.sbatch --solver euler
# Output: out/bench/<TAG or v3_METHOD>/latents_cfg3.pt (~165 MB). ~30-45 min each on the full RTX.
#SBATCH --job-name=ori-v3bench
#SBATCH --account=f202691001
#SBATCH --partition=rtx6000-fullgpu
#SBATCH --gres=gpu:rtx_pro:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:10:00
#SBATCH --output=v3bench-%j.out
#SBATCH --error=v3bench-%j.err

set -euo pipefail
METHOD="${METHOD:-inversion}"
TAG="${TAG:-v3_$METHOD}"
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 TORCH_HOME="$HOME/.cache/torch" TMPDIR="$HOME/tmp"
echo "=== job $SLURM_JOB_ID $(date '+%F %T') on $(hostname): v3 $METHOD -> out/bench/$TAG ==="
python fid_fair/gen_cf_acq.py --out "out/bench/$TAG" --method "$METHOD" --cfg 3 --bf16 1 --batch 32 "$@"
du -sh "out/bench/$TAG"
echo "=== done $(date '+%F %T') ==="
