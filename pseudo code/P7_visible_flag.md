# P7 - Tell the model which photos look like their label

**Idea.** Many photos do not look like their label. P4 hides them from the model; P7 keeps them all and **tells the model which is which** with a
yes/no flag. When we edit, we ask for "DR2, and it must look like DR2". Grades stay whole numbers; this changes the grade
conditioning, which is the direction the owner prefers.

**Measured tonight on all 19,165 photos.** The flag is set by the robust grader. The plain grader, which did not set it, confirms the split:

| real grade | photos that look like their label | plain-grader E of those | E of the others | mean E of the grade |
|---|---|---|---|---|
| DR0 | 90 % | 0.27 | 0.64 | 0.30 |
| DR1 | 32 % | 0.88 | 0.45 | 0.59 |
| **DR2** | **58 %** | **1.78** | **0.88** | **1.40** |
| DR3 | 80 % | 2.27 | 1.45 | 2.11 |
| DR4 | 51 % | 3.19 | 1.91 | 2.57 |

So 42 % of the DR2 photos teach the model a "DR2" that looks almost healthy. Asking for flagged DR2 aims at E 1.78 instead of 1.40.
For DR1 and DR4 the flag would overshoot, so it is used for the targets DR2 and DR3 only (`--visible 2 3`, the default).

Code: `ori/visible.py` (`looks_like_label`), `vis_cond` in `dit_shift.py`, `--vis_cond 1` in `train_rf_shift.py`, `--visible` in `gen_shift.py`.
Tested: equals v3 before training; the flag never reaches the null label; training and editing run with and without the pairs of P1.
**Not tested: the effect on the grade shift** (needs v3's weights).

## Pseudocode

```
flag(photo) = +1 if robust E >= halfway point to the grade below  (DR1 .345, DR2 .77, DR3 1.515, DR4 2.07; DR0: +1 if E < .8)   else -1

cond = time_embed(tau) + grade_embed(g) + ZERO_INIT_embed(flag)
training: as v3, 10,000 steps;  grade dropped 10 % (then the flag is dropped too);  flag alone dropped 10 %

edit:  z_tau = Heun(z, 0 -> 0.8, source grade, the source photo's OWN flag, w = 1)
       v = v(null) + w * ( v(target grade, flag = +1) - v(null) )          # flag +1 for targets DR2 and DR3, dropped for the others
       out = Heun(z_tau, 0.8 -> 0)
```

## Runs (H200 1 h, 2 tokens; then RTX 50 minutes, 0.9 token). First do step 0 of `P1_reverse_pairs.md`.

```
# train once, edit the tuning eyes with the flag and - as the built-in control - without it
KEEP=1 BENCH=0 ARM=flag EDITS="--mode edit --cfg 3|--mode edit --cfg 3 --visible 9" sbatch --time=01:20:00 hpc/shift_arm.sbatch --vis_cond 1
python fid_fair/quick_shift.py out/bench/flag_e1_tune/latents_cfg3.pt out/bench/flag_e2_tune/latents_cfg3.pt          # laptop
# if e1 beats e2 clearly on the failing pairs:
RUNS="flag=--ckpt out/bench/flag_weights/ema.pt --mode edit --cfg 3" WHERE=bench sbatch --time=00:55:00 hpc/shift_gen.sbatch
```
**With P1 (recommended):** add `--vis_cond 1` to the P1 command *instead of* `--vis 1`. The pairs then carry the flag of the real photo.

## Checks

1. `e1` minus `e2` on the tuning eyes is the pure effect of the flag: same weights, same eyes. If it is below +0.10 on DR0->DR2, stop.
2. The robust grader sets the flag, so only the plain grader and the RETFound probe may judge.
3. No upward pair above 1.35. If DR3 overshoots, use `--visible 2`.

## Critical review

- **For:** attacks cause A without throwing photos away or changing what DR2 means; the control comes for free; the user of the tool can ask for "DR2 with visible signs"
  or for "any DR2".
- **Against:** it does not give the model matched before/after examples (cause B); alone it may not be enough, together with P1 it is stronger.
- **Novelty, honestly:** conditioning on a quality score and asking for the best at sampling is a known trick (for example the aesthetic score in SDXL). New here:
  the condition says whether the *label is visible*, which separates label noise from disease in ordinal grades. It is also the twin of
  the main contribution: that one holds the photo's sharpness fixed, this one holds the visibility of the disease.
