#!/bin/bash
# One fine-tuning arm of the grade-conditioning study: fine-tune v3 (train_rf_acq.py), then edit the
# 1000 test eyes with the EMA weights (fid_fair/gen_cf_acq.py, Heun inversion tau 0.8, CFG 3).
#   cd ~/BMP-project/OrdinalDiffusionModels
#   DRYRUN=1 ARM=acq sbatch --time=00:25:00 hpc/acq_arm.sbatch --use_acq 1     # 60 steps + 8 eyes, check first
#   ARM=ctrl sbatch hpc/acq_arm.sbatch --use_acq 0                            # control: more training + EMA only
#   ARM=acq  sbatch hpc/acq_arm.sbatch --use_acq 1                            # + sharpness conditioning
#   ARM=cum  sbatch hpc/acq_arm.sbatch --use_acq 0 --cumulative 1             # + cumulative grade steps
#   ARM=both sbatch hpc/acq_arm.sbatch --use_acq 1 --cumulative 1
# Arguments are passed to train_rf_acq.py. STEPS (default 10000) = optimizer steps at batch 16.
# Edits: --guide held (for sharpness arms: the source's sharpness in both CFG branches). Sharpness arms also
# get --guide none (sharpness dropped = plain CFG on the same model). GUIDES="held none fcfg" adds Xia et al.'s
# factored CFG (w_s = 1) -- then give --time=03:00:00 (fcfg needs 3 model calls per step).
#
# Disk: the home quota (25.6 GB) is nearly full, so the weights live only on the node's /tmp and are
# deleted at the end. What reaches /home: out/bench/<ARM>[_none|_fcfg]/latents_cfg3.pt (~165 MB each, fp16)
# + meta.json (training settings and the held-out loss diagnostic). KEEP=1 also keeps the EMA weights
# (~0.9 GB bf16) in out/bench/<ARM>/ema.pt -- only if the quota allows.
# Time on the H200 (estimates): ~40 min training (v3 ran 4.65 it/s) + ~35 min per guide rule for the 1000
# eyes in bf16 (our fp32 edits took ~65 min per 1000 eyes on the H200), ~50 min for fcfg.
#   control / cumulative arm: ~1 h 20 min  -> --time=01:30:00 (3 tokens)
#   sharpness arms (held + none): ~1 h 55 min -> the default 02:15:00 (4.5 tokens)
# EXTRA="sdedit:1.0:100 inversion:1.0:100 inversion:0.8:100:4" adds stress tests where the shortcut is strongest,
# 500 eyes each per guide rule (spec = method:tau:eyes_per_grade[:cfg]): sdedit at tau 1.0 = generation from new
# noise with the source's sharpness; inversion at tau 1.0 = the strongest edit (DR4 used to collapse into blur);
# CFG 4 = stronger guidance (more blur so far). ~18 min per run: with these 3 specs the control arm needs
# --time=02:35:00 and the sharpness arm (2 guide rules) --time=04:10:00.
# Output out/bench/<ARM>_<method><tau>[_cfg<C>][_none]/latents_cfg<C>.pt.
#SBATCH --job-name=ori-acq
#SBATCH --account=f202691001
#SBATCH --partition=h200-fullgpu
#SBATCH --gres=gpu:h200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:15:00
#SBATCH --output=acq-%j.out
#SBATCH --error=acq-%j.err

set -euo pipefail
ARM="${ARM:?set ARM=<name>, e.g. ARM=acq sbatch hpc/acq_arm.sbatch --use_acq 1}"
GUIDES_ENV="${GUIDES:-}"
STEPS="${STEPS:-10000}"
echo "=== job $SLURM_JOB_ID arm $ARM start $(date '+%F %T') on $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

module load anaconda3-2025-12-2
module load cuda-13.0
source /apps/compilers/anaconda3-2025-12-2/etc/profile.d/conda.sh
conda activate "$HOME/envs/ori"
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" TORCH_HOME="$HOME/.cache/torch"
export HF_HOME="$HOME/.cache/huggingface" HF_HUB_OFFLINE=1

WORK="/tmp/${USER}-acq-${SLURM_JOB_ID}"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
echo "node-local /tmp: $(df -m /tmp | awk 'NR==2 {print $4}') MB free"
if [ "$(df -m /tmp | awk 'NR==2 {print $4}')" -lt 3000 ]; then
  echo "ERROR: need ~3 GB on the node's /tmp for the weights" >&2; exit 1
fi
used_mb=$(du -sm "$HOME" 2>/dev/null | cut -f1)
echo "home: ${used_mb} MB used of 25600"
if [ $(( 25600 - used_mb )) -lt 600 ]; then
  echo "ERROR: less than 600 MB left in home for the edit latents; pull and delete old outputs first" >&2; exit 1
fi

LIMIT=()
if [ "${DRYRUN:-0}" = "1" ]; then
  STEPS=60; LIMIT=(--limit 8); ARM="${ARM}_dryrun"
  echo "*** DRY RUN: $STEPS steps, 8 eyes, out/bench/$ARM ***"
fi

python train_rf_acq.py --out "$WORK/$ARM" --limit_steps "$STEPS" --workers "$SLURM_CPUS_PER_TASK" \
    --log_every 200 "$@"

OUT="out/bench/$ARM"
mkdir -p "$OUT"
cp "$WORK/$ARM/meta.json" "$OUT/"
USE_ACQ=$(python -c "import json; print(json.load(open('$OUT/meta.json'))['args']['use_acq'])")
GUIDES=(held)
if [ "$USE_ACQ" = "1" ]; then read -r -a GUIDES <<< "${GUIDES_ENV:-held none}"; fi
for G in "${GUIDES[@]}"; do
  D="$OUT"; [ "$G" != "held" ] && D="${OUT}_$G"
  echo "--- edits: guide $G -> $D ($(date '+%T'))"
  python fid_fair/gen_cf_acq.py --ckpt "$WORK/$ARM/ema.pt" --out "$D" --cfg 3 --guide "$G" --bf16 1 \
      --batch 32 "${LIMIT[@]}"
  [ "$D" != "$OUT" ] && cp "$OUT/meta.json" "$D/"
done
for spec in ${EXTRA:-}; do                      # stress tests: method:tau:eyes_per_grade[:cfg]
  IFS=: read -r M T N C <<< "$spec"
  C="${C:-3}"
  for G in "${GUIDES[@]}"; do
    [ "$G" = "fcfg" ] && continue
    D="${OUT}_${M}${T}"; [ "$C" != "3" ] && D="${D}_cfg$C"; [ "$G" != "held" ] && D="${D}_$G"
    echo "--- extra: $M tau $T CFG $C, $N eyes per grade, guide $G -> $D ($(date '+%T'))"
    python fid_fair/gen_cf_acq.py --ckpt "$WORK/$ARM/ema.pt" --out "$D" --cfg "$C" --guide "$G" --bf16 1 \
        --batch 32 --method "$M" --tau "$T" --per_grade "$N" "${LIMIT[@]}"
    cp "$OUT/meta.json" "$D/"
  done
done
if [ "${KEEP:-0}" = "1" ]; then cp "$WORK/$ARM/ema.pt" "$OUT/"; fi
du -sh out/bench/"$ARM"* 2>/dev/null
echo "=== job $SLURM_JOB_ID end $(date '+%F %T') ==="
