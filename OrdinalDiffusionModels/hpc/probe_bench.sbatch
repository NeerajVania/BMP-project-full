#!/bin/bash
# Independent RETFound-probe referee for the benchmark sets (fid_fair/probe_bench.py). Arguments go to the script:
#   cd ~/BMP-project/OrdinalDiffusionModels
#   sbatch hpc/probe_bench.sbatch --set acq=out/bench/acq/latents_cfg3.pt --set ctrl=out/bench/ctrl/latents_cfg3.pt \
#       --set paper_inv=out/bench/paper_inversion_tau0.8_wc7_ws1.5 --decoder out/vae_decoder_ft/vae_ft_ema.pt
# First run fits the probe on the 3,505-image set (~5 min) and grades 1,500 out-of-sample real eyes; later runs
# reuse out/bench/probe/probe.pkl. ~2 min per 5000-edit set. Output: out/bench/probe/*.csv (small).
#SBATCH --job-name=ori-probe
#SBATCH --account=f202691001
#SBATCH --partition=rtx6000-fullgpu
#SBATCH --gres=gpu:rtx_pro:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:45:00
#SBATCH --output=probe-%j.out
#SBATCH --error=probe-%j.err

set -euo pipefail
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 TORCH_HOME="$HOME/.cache/torch" HF_HOME="$HOME/.cache/huggingface" HF_HUB_OFFLINE=1 TMPDIR="$HOME/tmp"
echo "=== job $SLURM_JOB_ID $(date '+%F %T') on $(hostname): probe referee ==="
python fid_fair/probe_bench.py "$@"
echo "=== done $(date '+%F %T') ==="
