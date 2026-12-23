#!/bin/bash
# v3 counterfactuals for ONE image (Heun inversion tau 0.8 by default).
#   cd ~/BMP-project/OrdinalDiffusionModels
#   sbatch hpc/cf_v3.sbatch myinput/39457_left.png 2              # image, its own DR grade
#   sbatch hpc/cf_v3.sbatch myinput/my_eye.jpg 0 inv_heun 1.0     # + method, tau
# Output: out/cf_v3_<method>_tau<tau>/<name>_to_DR{0..4}.png, <name>_strip.png; log cfv3-<jobid>.out
#SBATCH --job-name=ori-cfv3
#SBATCH --account=f202691001
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --output=cfv3-%j.out
#SBATCH --error=cfv3-%j.err

set -euo pipefail
IMG="${1:?usage: sbatch hpc/cf_v3.sbatch <image> <source_grade 0-4> [method] [tau]}"
GRADE="${2:?give the source image DR grade 0-4}"
METHOD="${3:-inv_heun}"
TAU="${4:-0.8}"

module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 TORCH_HOME="$HOME/.cache/torch" TMPDIR="$HOME/tmp"

echo "=== job $SLURM_JOB_ID $(date '+%F %T') on $(hostname): $IMG grade $GRADE $METHOD tau $TAU ==="
python cf_v3.py --image "$IMG" --source_grade "$GRADE" --method "$METHOD" --tau "$TAU"
echo "=== done $(date '+%F %T') ==="
