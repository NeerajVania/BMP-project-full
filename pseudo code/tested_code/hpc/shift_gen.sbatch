#!/bin/bash
# Sampling only (no training) with fid_fair/gen_shift.py on the RTX card: plan P3, or new settings for weights that were kept.
#   cd ~/BMP-project/OrdinalDiffusionModels
#   RUNS="name1=<gen args>|name2=<gen args>" WHERE=tune  sbatch --time=... hpc/shift_gen.sbatch      # 240 tuning eyes, ~8 min per run
#   RUNS="name1=<gen args>"                  WHERE=bench sbatch --time=... hpc/shift_gen.sbatch      # 1000 benchmark eyes, ~50 min per run
# Output: out/bench/<name>_tune/ or out/bench/<name>/
#SBATCH --job-name=ori-gen
#SBATCH --account=f202691001
#SBATCH --partition=rtx6000-fullgpu
#SBATCH --gres=gpu:rtx_pro:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=gen-%j.out
#SBATCH --error=gen-%j.err
set -euo pipefail
RUNS="${RUNS:?set RUNS=\"name=<gen args>|...\"}"
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" TORCH_HOME="$HOME/.cache/torch" TMPDIR="$HOME/tmp"
IFS='|' read -r -a ALL <<< "$RUNS"
for r in "${ALL[@]}"; do
  name="${r%%=*}"; read -r -a E <<< "${r#*=}"
  if [ "${WHERE:-tune}" = "tune" ]; then
    out="out/bench/${name}_tune"; E+=(--sources out/gradeshift/tune_sources.csv --per_grade 80 --source_grades 0 1 2 --targets 2 3 4)
  else
    out="out/bench/$name"
  fi
  echo "--- $name: ${E[*]} -> $out ($(date '+%T'))"
  python fid_fair/gen_shift.py --bf16 1 --batch 32 "${E[@]}" --out "$out"
done
