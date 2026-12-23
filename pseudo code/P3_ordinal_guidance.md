# P3 - Ordinal guidance: give DR2 its own direction

**Idea.** CFG pushes away from the "average eye", and the average eye looks like DR2, so DR2 gets no push. Replace or support that push with a small
classifier that reads the noisy latent and knows the order of the grades:

```
log p(grade = 2 | z_tau)   pulls UP when the eye looks like DR0/DR1   and DOWN when it looks like DR3/DR4
```

No training of the big model is needed. The classifier trains on the laptop in under an hour.

Code: `tested_code/src/ori/models/latent_grader.py` (network, `log_prob`, `guidance_velocity`), `fid_fair/encode_latents.py`,
`fid_fair/train_latent_grader.py`, and `--clf`, `--clf_scale`, `--clf_cap` in `fid_fair/gen_shift.py`.
Tested: sign and size of the push are exact on a toy problem with known answer; the push goes up from below and down from above.

## Pseudocode

```
# 1. classifier (CORAL style: one severity score f, four thresholds b_k)
input z_tau, tau ->  small conv net with time embedding -> f;     P(grade >= k) = sigmoid(f + b_k),  k = 1..4
train:  z = latent of a training photo;  tau ~ U(0, 0.95);  z_tau = (1-tau) z + tau eps;  binary cross-entropy on the four thresholds
        draw grades with probability .30 .15 .25 .15 .15;  mirror images;  never use benchmark patients or v3's validation photos

# 2. guided edit: first half (inversion) unchanged; second half, at every model call
v     = v_null + w (v_target - v_null)                                    # as today
grad  = d/dz log p(target | z_tau, tau)
push  = - scale * tau/(1-tau) * grad                                      # exact formula for our time convention
push  = push * min(1, cap * rms(v_null) / rms(push))                      # per image: at most 30 % of the model's own velocity
v     = v + push     (only when target > source: removing disease already works)
```

## Runs

```
# laptop: classifier. out/gradeshift/latent_grader.pt from 2026-12-23 is too weak (see check 1); train_latents.pt exists, so only the second line is needed
python fid_fair/encode_latents.py --out out/gradeshift/train_latents.pt --max_dr0 3500
python fid_fair/train_latent_grader.py --latents out/gradeshift/train_latents.pt --out out/gradeshift/latent_grader_45.pt --minutes 45
# upload latent_grader_45.pt and tune_sources.csv, then on the RTX: 5 settings on the tuning eyes, about 60 minutes, 1 token
C="--mode edit --clf out/gradeshift/latent_grader_45.pt"
RUNS="ord_a=$C --cfg 3 --clf_scale 0|ord_b=$C --cfg 3 --clf_scale 1|ord_c=$C --cfg 3 --clf_scale 3|ord_d=$C --cfg 1.5 --clf_scale 3|ord_e=$C --cfg 1.5 --clf_scale 6" \
  WHERE=tune sbatch --time=01:10:00 hpc/shift_gen.sbatch
python fid_fair/quick_shift.py out/bench/ord_a_tune/latents_cfg3.pt out/bench/ord_b_tune/latents_cfg3.pt ...      # laptop
# the best one on the benchmark (50 minutes)
RUNS="ord=$C --cfg 3 --clf_scale 3" WHERE=bench sbatch --time=01:00:00 hpc/shift_gen.sbatch
```

## Checks

1. The classifier's table: at tau 0.6 it must still tell DR2+ from the rest (AUC above about 0.70). Where the AUC is near 0.5 the push is useless noise.
   **Measured on 2026-12-23** (12 minutes of training while the GPU also did other work, 3,634 steps; validation photos of v3): AUC for DR2+ 0.67 at tau 0.2, 0.66 at 0.6, 0.62 at 0.8,
   0.57 at 0.9. **That is below the limit.** The training loss was still falling (0.59 -> 0.48), so train it again with a free GPU and `--minutes 45`. Still below 0.70: drop this plan.
2. `ord_a` (scale 0) must equal v3's normal edits. If not, something is wrong in the setup.
3. **Honesty check:** the classifier, the plain grader and the robust grader all learned from EyePACS labels. If the plain grader improves but the RETFound
   probe or the pictures do not, the push fools the grader: lower `--clf_cap` to 0.15 or stop.
4. Pass marks as in P1.

## If it fails

| symptom | do this |
|---|---|
| grade goes up, pictures get speckled | `--clf_cap 0.15`; average the gradient over 4 noise-shifted copies of z_tau (add 0.05 noise each time) |
| no effect at any scale | the push is cut by the cap: print rms(push)/rms(v); raise the cap to 0.5 for tau between 0.3 and 0.7 only |
| DR3 overshoots to DR4 | that is what the "down" part is for: raise the scale, not the CFG |

Closest published work: classifier guidance (Dhariwal & Nichol 2021), DVCE (Augustin et al. 2022), and its use on retinal photos (arXiv 2311.11629; PLOS Digital Health 2025).
New here: the ordinal two-sided pull and its use together with inversion editing in a rectified flow.
