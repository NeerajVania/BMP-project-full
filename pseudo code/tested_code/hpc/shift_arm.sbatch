#!/bin/bash
# One arm of the grade-shift study: fine-tune (train_rf_shift.py), then edit with one or more settings (fid_fair/gen_shift.py).
#   cd ~/BMP-project/OrdinalDiffusionModels
#   ARM=<name> EDITS="<gen args>|<gen args>|..." sbatch --time=... hpc/shift_arm.sbatch <training flags>
# Each setting is run on the 1000 benchmark eyes -> out/bench/<ARM>_e1, _e2, ... and (TUNE=1, default) on the tuning eyes ->
# out/bench/<ARM>_e1_tune, ... Choose the setting on the TUNING eyes only, then report the benchmark for that one.
# BENCH=0: only the tuning eyes (several settings: tune first, then run the chosen one with hpc/shift_gen.sbatch; needs KEEP=1).
# DRYRUN=1: 40 steps and 2 eyes per grade (15 minutes), always do this first. KEEP=1: also keep the weights (0.9 GB, LoRA arms 25 MB).
#SBATCH --job-name=ori-shift
#SBATCH --account=f202691001
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:15:00
#SBATCH --output=shift-%j.out
#SBATCH --error=shift-%j.err
set -euo pipefail
ARM="${ARM:?set ARM=<name>}"
EDITS="${EDITS:---mode edit --cfg 3}"
STEPS="${STEPS:-10000}"
module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" TORCH_HOME="$HOME/.cache/torch" TMPDIR="$HOME/tmp"
WORK="/tmp/${USER}-shift-${SLURM_JOB_ID}"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
used_mb=$(du -sm "$HOME" 2>/dev/null | cut -f1)
IFS='|' read -r -a SETS <<< "$EDITS"
need=$(( ${#SETS[@]} * (50 + ${BENCH:-1} * 170) + ${KEEP:-0} * 920 + 100 ))
echo "home: ${used_mb} MB used of 25600, this job writes up to ${need} MB"
[ $(( 25600 - used_mb )) -ge "$need" ] || { echo "ERROR: free some space first" >&2; exit 1; }
LIM=(); [ "${DRYRUN:-0}" = "1" ] && { STEPS=40; LIM=(--per_grade 2); ARM="${ARM}_dryrun"; }

python train_rf_shift.py --out "$WORK/$ARM" --limit_steps "$STEPS" --workers "$SLURM_CPUS_PER_TASK" "$@"
i=0
for args in "${SETS[@]}"; do
  i=$((i + 1))
  read -r -a E <<< "$args"
  echo "--- setting e$i: $args ($(date '+%T'))"
  if [ "${TUNE:-1}" = "1" ]; then
    python fid_fair/gen_shift.py --ckpt "$WORK/$ARM/ema.pt" --bf16 1 --batch 32 "${E[@]}" --sources out/gradeshift/tune_sources.csv \
        --per_grade 80 --source_grades 0 1 2 --targets 2 3 4 --out "out/bench/${ARM}_e${i}_tune" ${LIM[@]+"${LIM[@]}"}
  fi
  [ "${BENCH:-1}" = "1" ] || continue
  python fid_fair/gen_shift.py --ckpt "$WORK/$ARM/ema.pt" --bf16 1 --batch 32 "${E[@]}" --out "out/bench/${ARM}_e$i" ${LIM[@]+"${LIM[@]}"}
  cp "$WORK/$ARM/meta.json" "out/bench/${ARM}_e$i/"
done
mkdir -p out/bench/shift_meta; cp "$WORK/$ARM/meta.json" "out/bench/shift_meta/$ARM.json"
if [ "${KEEP:-0}" = "1" ]; then mkdir -p "out/bench/${ARM}_weights"; cp "$WORK/$ARM/ema.pt" "$WORK/$ARM/meta.json" "out/bench/${ARM}_weights/"; fi
du -sh out/bench/"${ARM}"*
