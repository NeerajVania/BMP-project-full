# P6 - Detour: up to DR4, then back down

**Idea.** Our model cannot go straight from a healthy eye to DR2. But it can do two other things well:

```
healthy -> DR4      share 1.04     works
DR4 -> DR2          share 0.94     works
healthy -> DR2      share 0.19     fails
```

So do the two steps that work, one after the other: **healthy eye -> DR4 -> DR2**. No training, no new weights, whole-number grades only.

**Measured tonight with the old model v1** (v3's weights are only on the cluster), 20 + 20 tuning eyes, 10 solver steps:

| share of the real gap | 0->2 | 1->2 | 0->3 | 1->3 | mean | PSNR (0->2) |
|---|---|---|---|---|---|---|
| direct edit | 0.10 | 0.09 | 0.14 | 0.10 | **0.11** | 32.4 dB |
| detour over DR4 | 0.50 | 0.45 | 0.61 | 0.45 | **0.50** | 27.0 dB |

The pictures confirm it: pale lesions appear on places that were clean in the photo. Two warnings from the same pictures: some of these round pale spots
look like **laser scars** (a sign of treated DR4), and the count says the same: 13 new spots per healthy eye, although a real DR2 eye has only about 2 to lose
and a DR4 eye about 10 (`fid_fair/spots.py`). v3's own DR4 -> DR2 edits also remove only 1.6 of the 9.6 spots, although the grader is content with them.
**So expect "DR2" eyes with too many lesions.** And the eye drifts more (5 dB with v1; v3 keeps the eye much better, 37-41 dB for direct edits).

**What to expect with v3 (estimate from the table above, not measured):** 0->2 about 1.1, 1->2 about 1.15, 0->3 about 1.2, 1->3 about 1.3.
2->3 would overshoot (about 1.9), so that one stays the direct edit (0.71). The estimate assumes that v3 cures its own DR4 eyes as well as real ones.

Code: `--mode via` in `tested_code/fid_fair/gen_shift.py`. Tested: identical to running the project's own sampler twice (difference below 0.004).

## Pseudocode

```
z    = latent of the eye, source grade s
z4   = edit(z, s -> 4)                       # already stored for the benchmark: z[4] of out/bench/v3_inversion/latents_cfg3.pt
out  = edit(z4, 4 -> t)      for t = 2, 3
edit(z, a -> b):  z_tau = Heun(z, tau 0 -> 0.8, grade a, w = 1);   return Heun(z_tau, tau 0.8 -> 0, grade b, CFG)
only for the pairs 0->2, 1->2, 0->3, 1->3; every other edit is copied from v3
```

## Runs (RTX, about 35 minutes in total, 0.6 token; do step 0 of `P1_reverse_pairs.md` first)

```
# 1. choose the way back down on the tuning eyes: CFG 3, CFG 4 (removes more DR4 marks), or a gentler one that keeps more of the picture
V="--mode via --do 02 12 03 13"
RUNS="via_a=$V --cfg 3|via_b=$V --cfg 3 --cfg2 4|via_c=$V --cfg 3 --tau2 0.6" WHERE=tune sbatch --time=00:30:00 hpc/shift_gen.sbatch
python fid_fair/quick_shift.py out/bench/via_a_tune/latents_cfg3.pt out/bench/via_b_tune/latents_cfg3.pt out/bench/via_c_tune/latents_cfg3.pt     # laptop
# 2. the best one on the benchmark
RUNS="via=$V --cfg 3" WHERE=bench sbatch --time=00:20:00 hpc/shift_gen.sbatch
```
Then score it like every other set (`01_PROJECT_FACTS.md`, section 6) and run `shift_report.py via v3`. Pass marks as in P1.

## Critical review

| worry | how to check it | remedy |
|---|---|---|
| Two round trips: the eye drifts away from the original | PSNR and LPIPS of the pairs 0->2 and 1->2 against v3's. **This is the price; report it.** | `--tau2 0.6` |
| DR4 photos are hazier, so the detour may bring haze along | `sharpness change` in `quick_shift.py`, blur gradient in `shift_report.py` | use the acquisition-held model of wave 1: `--ckpt` cannot load it, see note below |
| Marks that belong to DR4 only (laser scars, new vessels) stay in the "DR2". **Seen with v1.** | `python fid_fair/look.py --source 0 --target 2 out/bench/v3_inversion/latents_cfg3.pt out/bench/via/latents_cfg3.pt`, 20 eyes (`--n 20`); the RETFound probe should say DR2, not DR3 | `new spots per eye` in `quick_shift.py`: more than about 5 for the target DR2 is too many. Higher `--cfg2`, or `--via 3` (less severe, but v3 makes DR3 less well) |
| "Just a trick" | It is. Use it as a strong, cheap baseline: **P1 must beat the detour**, otherwise P1 is not worth its training. | - |

Note: `--ckpt` reads weights saved by `train_rf_shift.py`. For an acquisition-held model run the training script with `--use_acq 1`
(no other flag) and pass its `ema.pt`; the sharpness of the original photo is then held in both steps.

## Why it is useful for the paper

It shows in one line that the model *has* the knowledge of DR2 lesions and only cannot reach it from a healthy eye. That is evidence for cause A
in `02_PLANS_REVIEW.md` (the nearest "DR2" is a healthy-looking one): coming from above, the nearest DR2 is a clearly diseased one.
