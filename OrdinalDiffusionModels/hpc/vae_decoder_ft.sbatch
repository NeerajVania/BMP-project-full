#!/bin/bash
# Fine-tune ONLY the VAE decoder (encoder frozen, so the v3 DiT still works) with
# L1 + LPIPS + PatchGAN on all training images except the held-out patients.
#   cd ~/BMP-project/OrdinalDiffusionModels
#   sbatch hpc/vae_decoder_ft.sbatch                                  # full run, 20k steps
#   sbatch hpc/vae_decoder_ft.sbatch --steps 300 --disc_start 100 --val_every 100 \
#       --out out/vae_dec_smoke                                       # short test
# Extra arguments go to train_vae_decoder_ft.py. Resubmitting with the same --out resumes.
# Needs out/fid_fair/cf_sources_v1.csv (held-out eyes). Output: out/vae_decoder_ft/
#SBATCH --job-name=ori-vaedec
#SBATCH --account=f202691001
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=vaedec-%j.out
#SBATCH --error=vaedec-%j.err

set -euo pipefail
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 TORCH_HOME="$HOME/.cache/torch" TMPDIR="$HOME/tmp"

echo "=== job ${SLURM_JOB_ID} $(date '+%F %T') on $(hostname): VAE decoder fine-tune ==="
python train_vae_decoder_ft.py --workers "${SLURM_CPUS_PER_TASK:-8}" "$@"
echo "=== done $(date '+%F %T') ==="
