# P1 - Reverse pairs: "learn to add disease by removing it first"

**Idea.** Our model removes disease well but cannot add mild and moderate disease. So use the strong direction to teach the weak one:

```
real DR2 photo  --(v3 edits it to DR0, works)-->  healthier version of the SAME eye
training pair:   input = healthier version + "make it DR2"        target = the REAL DR2 photo
```

The target always has real lesions. Both sides of a pair show the same eye, camera and blur, so the only thing left to learn is
the disease. Removing disease stays as it is in v3.

Code: `tested_code/src/ori/models/dit_shift.py`, `fid_fair/make_pairs.py`, `train_rf_shift.py`, `fid_fair/gen_shift.py`.

## What two small tests already taught us (laptop, 2026-12-23)

A small network (52 M parameters, only 888 eyes) was trained on such pairs. Numbers: expected grade E, **plain / robust grader**, guidance 2.5.

| healthy benchmark eyes, asked for | DR0 | DR2 | DR3 | rise from the DR0 to the DR2 result |
|---|---|---|---|---|
| real eyes of that grade | 0.31 / 0.28 | 1.50 / 1.13 | 2.02 / 1.90 | 1.19 / 0.85 |
| v3 today (same 48 eyes) | 0.18 / 0.06 | 0.54 / 0.40 | 1.54 / 1.48 | 0.36 / 0.34 |
| small network, first recipe (plain loss, little source noise; 64 eyes) | 0.53 / 0.44 | 0.70 / 0.79 | 1.05 / 1.38 | 0.17 / 0.35 |
| **small network, parts 1-3 below** (48 eyes) | 0.54 / 0.34 | **0.93 / 1.31** | **1.41 / 1.99** | **0.39 / 0.97** |

**What the first test showed.** The network mostly copied its input: even held-out *cured* DR2 eyes only went from E 0.20 to 0.43 (their real photos: 1.36).
The pictures show why: **most of the difference between the two images of a pair is v3's own small drift on vessels, disc and rim, not lesions.**
Therefore the recipe below has four parts that the first test did not have:

1. **lesion-weighted loss** with a clean map: |v3's edit to the *own* grade - v3's edit to the lower grade|. Both went through v3, so the drift cancels.
   (It only weights the training loss. No mask is used when editing; the owner rejected lesion masks as a structure tool.)
2. **strong noise on the source input** (up to 80 %), so that copying is not enough;
3. **photos with visible disease are drawn more often** (plan P4);
4. **forward rows**: 1500 clean healthy photos as input with v3's detour result (plan P6) as target, so that the model also practises on eyes that never had a lesion.

**What the second test showed (parts 1-3, no forward rows).** The rise doubled on both graders, and truly healthy eyes react as strongly as cured ones (DR2: 0.39 against
0.37, DR3: 0.86 against 0.75), so the trace test is passed. PSNR to the source 34.6 dB. Read it with care:
- the second network continued from the first one for 10 more minutes, so a part of the gain is longer training;
- the robust grader also chose which photos count as "visible", so the plain grader is the fair one: for it the small network now *equals* v3's rise, it does not beat it;
- more noise on the source when editing (`--sig 0.5` instead of 0.1) gives more disease (DR2 1.36 / 1.66) but costs structure (28.6 dB) and also raises the DR0 result (0.83 / 0.57).
- **Pictures (5 healthy eyes, `look.py`):** v3's DR2 looks exactly like the photo. The small network puts NEW yellow-white lesions on clean places in 4 of the 5 eyes,
  more of them for DR3, and it is still the same eye. Some lesions look patchy, and the fifth eye shows nothing.
- **Spots (48 eyes, `spots.py`):** 6.9 new ones for DR2 and 18.3 for DR3, but 2.2 also appear when it is asked for DR0 (its own noise). So about 5 and 16 real additions, where 2.2 and 7.6 are the goal:
  for DR3 it now does too much. v3 on the same eyes: 1.0 and 3.3, with 1.3 for DR0.

### Result of the small network on the full benchmark (1000 eyes, none of their patients in its training data)

It made the five failing edits, v3 all others. Guidance 2.5, source noise 0.1, detail decoder. Set `small_p1`.

| | v3 | small network | change [95 % interval] |
|---|---|---|---|
| share DR0->DR2 | 0.19 | **0.56** | +0.37 [+0.28, +0.46] |
| share DR1->DR2 | 0.04 | **0.46** | +0.42 [+0.32, +0.52] |
| share DR0->DR3 | 0.65 | 0.66 | +0.01 [-0.08, +0.10] |
| share DR1->DR3 | 0.56 | 0.59 | +0.03 [-0.06, +0.13] |
| share DR2->DR3 | 0.71 | 0.59 | -0.12 [-0.40, +0.15] |
| KID_acq of the DR2 / DR3 images (lower is better) | 1.77 / 1.86 | 1.72 / **4.25** | DR3 looks less real |
| graded exactly DR2, from DR0 / from DR1 | 9 % / 15 % | 30 % / 39 % | |
| robust grader's E for DR0->DR2 / DR1->DR2 (real DR2 1.21) | 0.47 / 0.46 | 1.32 / 1.39 | |
| chance of "referable" for DR0->DR2 (real DR2 0.64) | 0.23 | 0.42 | |
| new spots per eye DR0->DR2 (goal 2.2) / DR0->DR3 (goal 7.6) | 0.2 / 2.2 | **7.4 / 18.7** | too many, dark and bright ones in the right proportion |
| **price: likeness to the original eye, DR0->DR2** | PSNR 40.9, LPIPS 0.045 | PSNR **35.0**, LPIPS **0.132** | the eye changes more |


**How much of this is really caused by the grade? (control)** The same model was also asked to keep the eye's own grade. What rises there is its own noise, not disease:

| | asked for the own grade -> asked for DR2 | v3 | small network |
|---|---|---|---|
| healthy eyes | plain E | 0.20 -> 0.54 (+0.34) | 0.56 -> 0.98 (**+0.42**) |
| | robust E | 0.07 -> 0.47 (+0.40) | 0.44 -> 1.32 (**+0.88**) |
| | graded exactly DR2 | 1 % -> 9 % | 10 % -> 30 % |
| | new spots per eye | 0.3 -> 0.2 | 1.6 -> 7.4 |
| DR1 eyes | plain E | 0.36 -> 0.62 (+0.26) | 0.77 -> 1.01 (+0.24) |
| | robust E | 0.15 -> 0.46 (+0.31) | 0.74 -> 1.39 (**+0.65**) |
| | new spots per eye | 0.2 -> 0.1 | 3.3 -> 7.3 |

So about 0.2 of the shares 0.56 and 0.46 is the network's own noise. The strictest reading (plain grader, noise removed) leaves a small gain for healthy eyes and none for DR1;
the robust grader, the count of new spots and the pictures show a clear one. **Guidance 6 removes this noise, see "Best result so far" below.** Make every later P1 model pass the same control
(`--do 00 11` instead of `02 12`): asked for its own grade, a healthy eye must stay at E 0.40 or lower.

- **Use it for DR2 only and keep v3 for DR3**: set `v3_p1small` = `out/bench/v3_p1small/latents_cfg3.pt`. This choice was made after seeing the table, but the DR2 gain is far from zero.
- 64 of the 200 healthy eyes were looked at while the recipe was being developed. On the other 136 the share is 0.51 (v3 0.21), so the gain is not an effect of that.
- Not checked yet: the RETFound probe (cluster only) and a look by an eye doctor. Some lesions are patchy.
- To do next: fewer but clearer lesions and a better likeness. That needs more pairs or a stronger network, that is v3 itself (steps 1 to 4 below).

**The combined model `v3_p1small`** (small network with guidance 2.5 for 0->2 and 1->2, v3 for all other edits) against everything else:

| set | FID | QWK | accuracy | swing | mean share of the 5 failing pairs |
|---|---|---|---|---|---|
| **v3 + small network for DR2** | **11.8** | 0.548 | 0.373 | +2.27 | **0.59** |
| v3 alone | 11.9 | 0.542 | 0.356 | +2.27 | 0.43 |
| real eyes through the VAE only | 10.0 | 0.523 | 0.400 | +1.92 | - |
| paper's model, from noise | 38.4 | 0.779 | 0.472 | +3.38 | - |
| real eyes | 9.3 | 0.589 | 0.441 | +2.20 | - |

Gates: FID, KID_acq, blur and likeness of same-grade edits pass; mean share 0.59 (gate 0.70) and DR0->DR2 0.56 (gate 0.60) still fail.

**Which setting is best? (77 healthy tuning eyes, none of their patients seen in training)** Plain / robust E and new spots per eye:

| guidance `--w`, source noise `--sig` | asked for DR0 (should stay 0.31 / 0.28, 0 spots) | asked for DR2 (real 1.50 / 1.13, about 2 spots) | rise caused by the grade | PSNR of the DR2 edit |
|---|---|---|---|---|
| 1.5, 0.1 | 0.58 / 0.54, 2.4 | 0.76 / 1.30, 7.4 | 0.18 / 0.76 | 35.2 |
| 2.5, 0.1 (used on the benchmark above) | 0.45 / 0.31, 1.6 | 0.78 / 1.35, 7.7 | 0.33 / 1.04 | 35.2 |
| 4, 0.1 | 0.36 / 0.20, 1.1 | 0.82 / 1.42, 8.5 | 0.46 / 1.22 | 35.1 |
| **6, 0.1** | **0.30 / 0.15, 0.8** | **0.88 / 1.51**, 9.7 | **0.58 / 1.36** | 34.9 |
| 2.5, 0 | 0.54 / 0.35, 2.4 | 0.92 / 1.59, 10.5 | 0.38 / 1.24 | 31.9 |
| 4, 0 | 0.36 / 0.16, 1.3 | 0.94 / 1.62, 11.0 | 0.58 / 1.46 | 31.8 |

Lesson: **more guidance, not less.** With 6 the network's own noise is gone for the plain grader (a healthy eye asked to stay healthy gives E 0.30, real healthy eyes 0.31), the step
to DR2 is almost twice as large as with 2.5 (v3 on the benchmark: 0.34 / 0.40), and the likeness is the same. Source noise 0 costs likeness. The number of new spots stays too high (about 2 would be right).

### Best result so far: the same network with guidance 6 on the full benchmark (`v3_p1small_w6`)

Guidance 6 was chosen on the tuning eyes above, then run once on the 1000 benchmark eyes (0->2 and 1->2 from the small network, v3 for all other edits).

| | v3 | guidance 2.5 | **guidance 6** | real eyes |
|---|---|---|---|---|
| share DR0->DR2 | 0.19 | 0.56 | **0.67** (gain +0.47 [+0.40, +0.55]) | 1 (best possible 0.87) |
| share DR1->DR2 | 0.04 | 0.46 | **0.65** (gain +0.61 [+0.51, +0.73]) | 1 |
| graded exactly DR2, from DR0 / DR1 | 9 % / 15 % | 30 % / 39 % | **42 % / 47 %** | 64 % |
| robust E, from DR0 / DR1 | 0.47 / 0.46 | 1.32 / 1.39 | 1.46 / 1.56 | 1.21 |
| chance of "referable", from DR0 / DR1 | 0.23 / 0.29 | 0.42 / 0.48 | **0.51 / 0.54** | 0.64 |
| new spots per healthy eye | 0.2 | 7.4 | 8.7 | about 2.2 |
| likeness to the eye, DR0->DR2 (PSNR / LPIPS) | 40.9 / 0.045 | 35.0 / 0.132 | 34.8 / 0.137 | - |

**Control at guidance 6** (the network asked for the eye's own grade; plain / robust E): healthy eyes 0.38 / 0.21, then 1.10 / 1.46 when asked for DR2, a rise of **+0.72 / +1.25** (v3 +0.34 / +0.40).
DR1 eyes 0.62 / 0.38, then 1.18 / 1.56, a rise of **+0.56 / +1.18** (v3 +0.26 / +0.31). Only 0.06 and 0.03 of the shares are the network's own noise (0.2 at guidance 2.5),
so **about 0.6 of the real gap is really caused by the grade**, for both. New spots without a grade change: 0.8 and 2.1 per eye.

| set | FID | QWK | accuracy | swing | mean share of the 5 failing pairs |
|---|---|---|---|---|---|
| **v3 + small network for DR2, guidance 6** | 11.9 | **0.552** | **0.381** | +2.27 | **0.65** |
| the same with guidance 2.5 | 11.8 | 0.548 | 0.373 | +2.27 | 0.59 |
| v3 alone | 11.9 | 0.542 | 0.356 | +2.27 | 0.43 |

**Gates: all pass except the mean share (0.65, gate 0.70)**, because DR3 is still v3's. Next goal: DR3, and fewer spots (it adds about four times too many).

## Longer training: started on 2026-12-23 at 23:55, look at the result first

40 more minutes for the same network (`out/gradeshift/pair_l.pt`), then the same tests with the same settings (guidance 6, source noise 0.1), all automatic.
If `out/gradeshift/pair_l_auto/RESULT.txt` exists, it holds the shift table, the pass marks, the spots and the scoreboard of the set `v3_p1long`, and `tuning_eyes.txt` next to it compares both networks
on the tuning eyes. **Decide between `v3_p1long` and `v3_p1small_w6` with the tuning eyes**, the benchmark only confirms. If the file is missing, the laptop was switched off too early: run the commands below.

## Laptop version (works today, no cluster needed)

Code: `tested_code/small_p1/` (`train.py`, `edit.py`, `pairnet.py`, `prep.py`). The trained network is `out/gradeshift/pair_s.pt`, its data `out/gradeshift/pairs.pt` and `pool.pt`.
It can do the five failing edits (0->2, 1->2, 0->3, 1->3, 2->3); on the benchmark it helped for DR2 and not for DR3. v3 keeps doing all others.

```
# better network: train longer (the loss was still falling), about 1 hour on the RTX 4070
python small_p1/train.py --name pair_l --init pair_s --minutes 60 --lesw 1 --sigmax 0.8 --visible 1
# choose guidance and source noise on the TUNING eyes, never on the benchmark
python small_p1/edit.py --net out/gradeshift/pair_l.pt --eyes tune --do 00 02 12 --w 6 --sig 0.1 --out out/gradeshift/l_w6.pt
python small_p1/edit.py --net out/gradeshift/pair_l.pt --eyes tune --do 00 02 12 --w 8 --sig 0.1 --out out/gradeshift/l_w8.pt
python fid_fair/quick_shift.py out/gradeshift/l_w6.pt out/gradeshift/l_w8.pt
# the chosen one on the benchmark, then the usual scoring
python small_p1/edit.py --net out/gradeshift/pair_l.pt --eyes bench --do 02 12 --w 6 --sig 0.1 --out out/gradeshift/small_l/latents_bench.pt
python fid_fair/score_bench.py --decoder out/vae_dec_detail/vae_ft_ema.pt --set small_l=out/gradeshift/small_l/latents_bench.pt
python fid_fair/shift_report.py small_l v3
python fid_fair/spots.py small_l
python fid_fair/look.py --source 0 --target 2 out/bench/v3_inversion/latents_cfg3.pt out/gradeshift/small_l/latents_bench.pt
python fid_fair/scoreboard.py small_l
```
What will improve it most: more pairs. It has seen only 108 DR2, 137 DR3 and 113 DR4 eyes; `make_pairs.py` (step 1 below) makes pairs from about 5,100 eyes with v3 on the cluster.

## Step 0 - Install (5 minutes)

1. Copy everything inside `pseudo code/tested_code/` into `OrdinalDiffusionModels/` (same sub-folders; all files are new).
2. Run `python test_shift.py`. It must end with `ALL TESTS PASSED`.
3. `python fid_fair/quick_shift.py --make_tune 1` writes the tuning eyes (`out/gradeshift/tune_sources.csv`: v3's validation photos).
4. Upload to the cluster, same paths: `src/ori/visible.py`, `src/ori/models/dit_shift.py`, `src/ori/models/latent_grader.py`,
   `train_rf_shift.py`, `fid_fair/encode_latents.py`, `fid_fair/make_pairs.py`, `fid_fair/gen_shift.py`, `hpc/make_pairs.sbatch`,
   `hpc/shift_arm.sbatch`, `hpc/shift_gen.sbatch`, and the data files `out/gradeshift/tune_sources.csv`, `out/bench/grader_train.csv`,
   `out/bench/v3_val_split.csv`. Check them with `md5sum` on both sides.
5. `out/bench/v3_inversion/latents_cfg3.pt` (165 MB, from wave 1) must stay on the cluster: the new edits copy all other targets from it.
   If it was deleted there, upload the laptop copy again.

## Step 1 - Make the pairs with v3 (RTX, about 2 h 15 min, 2.3 tokens)

```
FOR every usable photo with grade g >= 1            (not a benchmark patient, not in v3's validation split)
    DR1: at most 800, DR2: at most 3500 (one random orientation each);  DR3 and DR4: all (about 490 and 320), both orientations
    z      = encoder(photo)
    z_tau  = Heun(z, tau 0 -> 0.8, grade g, w = 1, 15 steps)                          # inversion, once per photo
    own    = Heun(z_tau, 0.8 -> 0, grade g,  CFG 4)                                   # only to measure v3's drift
    low    = Heun(z_tau, 0.8 -> 0, grade 0,  CFG 4)            -> row (input low, target photo, label g)
    low2   = the same with a random grade between 1 and g-1    -> row (input low2, target photo, label g)       if g >= 2
    map    = blur3x3( mean over channels |own - low| ),  divided by its mean
FOR 1500 healthy photos:   low = edit DR0 -> DR0               -> row (input low, target photo, label 0)
FOR 1500 other healthy photos (forward rows):
    d      = edit DR0 -> DR4, then edit DR4 -> t  (t = 2 or 3) -> row (input PHOTO, target d, label t)
```

Commands:
```
sbatch --time=00:10:00 hpc/make_pairs.sbatch --limit 4 --check 1 --out out/bench/pairs_test.pt
sbatch hpc/make_pairs.sbatch
```
**Check:** the test prints `inversion and back ... (want < 0.05)`. If it is higher, use `--steps 25` (and `--time=04:00:00`).
If P6 failed on the tuning eyes, make the pairs with `--n_fwd 0`.

## Step 2 - Fine-tune (H200, about 45 minutes)

Model = v3 + the source eye as extra input channels:
```
tokens = patch_embed(z_tau) + ZERO_INIT_patch_embed( concat(source, ones) ) + position      # source dropped -> adds exactly 0
cond   = time_embed(tau) + grade_embed(g) + ZERO_INIT_embed(sig)
```
One training step:
```
6 of 16 images: ordinary photos with v3's loader (random, grade-balanced), source dropped, loss as in v3
10 of 16 images from the pairs: 30 % forward rows, the rest by real grade DR0 .10, DR1 .10, DR2 .35, DR3 .30, DR4 .15
    25 % of them: source = target = the real photo, label = its grade                      "keep what is there"
    else:         source = input of the row, target = target of the row                    "add the disease"
    sig ~ U(0, 0.8);  source = (1 - sig) * source + sig * noise
tau ~ U(0,1), eps ~ N(0,1), z_tau = (1-tau) target + tau eps, grade dropped with probability 0.1
weight = 1 + lesion_w * clip(map - 1, 0, 8);   weight = weight / mean(weight)
loss = mean( weight * (model(z_tau, g, tau, source, sig) - (eps - target))^2 )
AdamW, lr 2e-5 for v3's weights, 2e-4 for new ones, clip 1.0, bf16, EMA 0.999, 10,000 steps, batch 16
```

## Step 3 - Edit (same job)

Only edits that ADD disease use the new model. All others are copied from v3 (`--base`), because they already work.
```
src = (1 - 0.1) * z + 0.1 * noise                                   # z = latent of the eye to edit, sig = 0.1
start "inv":   x = Heun(z, 0 -> 0.8, source grade, w = 1, source = src)      then integrate 0.8 -> 0
start "noise": x = noise                                                      then integrate 1.0 -> 0
v = v(no grade, src) + w * ( v(target grade, src) - v(no grade, src) )        # the source stays on in both parts
```

Dry run first, then the real job: train once, then try four settings on the tuning eyes only
(about 1 h 15 min, 2.5 tokens; needs 1.3 GB free in home because the weights are kept):
```
E="--mode add --start inv --cfg 2|--mode add --start inv --cfg 4|--mode add --start noise --cfg 2.5|--mode add --start noise --cfg 4"
DRYRUN=1 BENCH=0 ARM=pair EDITS="$E" sbatch --time=00:30:00 hpc/shift_arm.sbatch --pairs out/bench/pairs_v3_cfg4.pt --vis 1 --lesion_w 1
KEEP=1 BENCH=0 ARM=pair EDITS="$E" sbatch --time=01:30:00 hpc/shift_arm.sbatch --pairs out/bench/pairs_v3_cfg4.pt --vis 1 --lesion_w 1
```
`--vis 1` is plan P4 (prefer photos whose disease can be seen), `--lesion_w 1` the lesion-weighted loss. Both are part of the main run on purpose;
the runs without them are the ablations. The small network of the laptop test was used like `--start noise`, and
more guidance (up to 6, the highest tried) gave more DR2 *and* less noise of its own, so expect setting 4 to win; if it does, try CFG 6 as well.

## Step 4 - Choose the setting on the tuning eyes, then score once

1. Pull `pair_e1_tune` ... `pair_e4_tune` (`bash hpc/pull_wave.sh pair_e1_tune pair_e2_tune pair_e3_tune pair_e4_tune`).
2. `python fid_fair/quick_shift.py out/bench/pair_e1_tune/latents_cfg2.pt out/bench/pair_e2_tune/latents_cfg4.pt out/bench/pair_e3_tune/latents_cfg2.5.pt out/bench/pair_e4_tune/latents_cfg4.pt`
3. Choose the setting whose mean share over DR0->2, DR1->2, DR0->3, DR1->3, DR2->3 is closest to 0.87 (the VAE ceiling) with no pair above 1.3.
   If two are equal, take the one whose `new spots per eye` are closer to the goal (DR2 2.2, DR3 7.6), then the one with the higher PSNR.
4. Run only this one on the benchmark (RTX, about 25 minutes, 0.4 token), here for setting 4:
```
RUNS="pair=--ckpt out/bench/pair_weights/ema.pt --mode add --start noise --cfg 4" WHERE=bench sbatch --time=00:30:00 hpc/shift_gen.sbatch
```
5. Pull it and score it: `score_bench.py` (detail decoder), `shift_report.py pair v3`, `score_bench.py --compare pair v3`, `scoreboard.py pair`,
   and the RETFound probe on the cluster.

## Pass marks (fixed now, do not move them later)

| check | pass |
|---|---|
| **LOOK first**: `python fid_fair/look.py --source 0 --target 2 out/bench/v3_inversion/latents_cfg3.pt out/bench/pair/latents_cfg4.pt` | new lesions on places that were clean, not old specks made stronger |
| **new spots per healthy eye** (`python fid_fair/spots.py pair v3`, no grader involved) | DR0->DR2 at least 1.0 (now 0.2, goal 2.2), DR0->DR3 at least 4.0 (now 2.2, goal 7.6), new share at least 0.35 (the fake improvement had 0.20) |
| mean share of the five failing pairs (now 0.43) | at least 0.70, and the 95 % interval of the gain is above 0 |
| DR0 -> DR2 (now 0.19) | at least 0.60 |
| **own-grade control**: the editing command once more on the tuning eyes with `--do 00 11` | healthy eyes stay at E 0.40 or lower (benchmark: v3 0.20, small network 0.56 with guidance 2.5 and 0.38 with 6) |
| no upward pair | above 1.35 |
| scoreboard FID (now 11.9) | at most 12.5 |
| KID_acq for DR2, DR3 (now 1.77, 1.86) | at most +0.3 worse |
| robust grader and RETFound probe | move the same way |
| **trace test** (below) | truly healthy eyes react at least 70 % as strongly as "cured" eyes |

**Trace test.** Take held-out diseased eyes, let v3 cure them (`z[0]` of `v3_inversion/latents_cfg3.pt`), and ask the model
to make them DR2 again. Compare the rise in E with the rise for truly healthy eyes. If only cured eyes react, the model reads traces.
```
RUNS="pair_cured=--ckpt out/bench/pair_weights/ema.pt --mode add --cured 1 --start noise --cfg 4" WHERE=bench sbatch --time=00:30:00 hpc/shift_gen.sbatch
python fid_fair/quick_shift.py --trace out/bench/pair/latents_cfg4.pt out/bench/pair_cured/latents_cfg4.pt     # laptop
```
(use the start and CFG of the chosen setting in both files)

## If it fails

| symptom | do this |
|---|---|
| too little is added everywhere (as in the small test) | `--lesion_w 3`; then 20,000 steps (`STEPS=20000`, `--time` + 45 minutes) with `--p_pair 0.75` |
| only cured eyes react (trace test fails) | edit with more source noise, `--sig 0.4`; train with `--p_fwd 0.5` |
| lesions appear but the eye changes too much | `--start inv --tau 0.6`, or lower CFG. Not `--sig 0`: in the small test that made the likeness worse (32 instead of 35 dB) |
| lesions look like noise | lower CFG; check the detail decoder is used; `--lesion_w 0.5` |
| pale round spots like laser scars in "DR2" | they come from the forward rows (detour over DR4): `--p_fwd 0.1` |
| DR4 worse than v3 | keep v3's DR4: add `--do 01 02 12 03 13 23` to the editing command, and say so |
| share above 1.3 | CFG 1.5 |

## What to report in the paper

Ablations: v3 | `ctrl` (same extra training, no pairs) | P6 detour (no training) | P1 | P1 without `--vis` | P1 without
`--lesion_w` | P1 without forward rows (`--p_fwd 0`), each with the shift table, FID, pictures and the trace test.
Cite Paint by Inpaint (arXiv 2404.18212) and Bootstrap Your Generator (arXiv 2606.03911) as the closest work.
