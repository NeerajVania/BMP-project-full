#!/bin/bash
# Counterfactual generation from ONE source fundus image across DR grades 0-4.
#   cd ~/BMP-project/OrdinalDiffusionModels
#   sbatch hpc/sample_cf.sbatch dataset/processed_images/10015_right.png
#   sbatch hpc/sample_cf.sbatch myinput/my_eye.jpg      # your own uploaded image
#   sbatch hpc/sample_cf.sbatch myinput/my_eye.png 0.6  # SDEdit: start at tau=0.6
#     (2nd arg defaults to 1.0 = pure-noise start, the original behaviour;
#      lower keeps more of the source eye's anatomy -- see src/ori/rf_sampler.py)
#
# Writes out/counterfactual_rf_gw4.0/<name>_to_DR{0..4}.png plus <name>_source.png
#SBATCH --job-name=ori-cf
#SBATCH --account=f202691001
# Sampling needs only ~3.2 GB of VRAM (DiT-L + VAE + ViT-L/14, no optimizer
# state and no gradients), so this does NOT need the 141 GB H200 that training
# wanted. rtx6000-fullgpu is usually free, and the env's torch 2.8.0+cu128
# covers the Blackwell node's sm_120.
#SBATCH --partition=rtx6000-fullgpu
#SBATCH --gres=gpu:rtx_pro:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=cf-%j.out
#SBATCH --error=cf-%j.err

set -euo pipefail

SRC="${1:-dataset/processed_images/10015_right.png}"
TAU="${2:-1.0}"

echo "=== job $SLURM_JOB_ID start $(date '+%F %T') on $(hostname) ==="
echo "source image: $SRC"
echo "tau_start   : $TAU"

module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"

cd "$SLURM_SUBMIT_DIR"

export PYTHONUNBUFFERED=1
export TORCH_HOME="$HOME/.cache/torch"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TMPDIR="$HOME/tmp"
mkdir -p "$TMPDIR"

# sample_rf.py resolves cfg.vae.checkpoint relatively, so it must run from the
# project root, and --exp_path must hold hparams.yaml + checkpoints/*.pt.
python sample_rf.py \
  --exp_path model_weights/RF \
  --mode counterfactual \
  --source_image "$SRC" \
  --target_grades 0 1 2 3 4 \
  --tau_start "$TAU" \
  --cfg_scale 4.0 \
  --num_steps 50 \
  --out_dir out

echo "=== job $SLURM_JOB_ID end $(date '+%F %T') ==="
