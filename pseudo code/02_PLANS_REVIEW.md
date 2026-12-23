# The plans, reviewed and ranked

## 1. What fails today (measured on the 1000 benchmark eyes, v3 alone)

(With the small extra network of plan P1, made on the same evening, DR0->DR2 rises to 0.67 and DR1->DR2 to 0.65, see section 5.)

Share of the real grade gap covered (1.0 = the edit looks as severe as real eyes of the target grade; plain grader):

| from \ to | DR0 | DR1 | DR2 | DR3 | DR4 |
|---|---|---|---|---|---|
| **DR0** | - | -0.06 | **0.19** | **0.65** | 1.04 |
| **DR1** | 1.21 | - | **0.04** | **0.56** | 1.04 |
| **DR2** | 0.93 | 0.94 | - | **0.71** | 1.14 |
| **DR3** | 0.87 | 0.79 | 0.77 | - | 1.22 |
| **DR4** | 0.90 | 0.85 | 0.94 | 0.35 | - |

- Below the diagonal (removing disease): works. DR4 creation: works. **Creating DR2 and DR3 fails (bold).**
- DR0 -> DR1 cannot be judged well: at 256 pixels DR1 is almost invisible. 51 % of real DR1 photos look healthy to both graders
  (75 % of real DR0 photos do), and the grader names DR1 correctly in only 13 %. Do not optimise for it.
- **The same picture without any grader** (`tested_code/fid_fair/spots.py` counts small spots that the photo did not have, 200 healthy eyes):

  | healthy eye -> | DR2 | DR3 | DR4 |
  |---|---|---|---|
  | new spots per eye that v3 adds | **0.2** +- 0.1 | **2.2** +- 0.3 | 10.0 +- 0.8 |
  | spots that a real eye of this grade loses when v3 cures it (= the goal) | 2.2 | 7.6 | 9.6 |

- The ceiling is not 1.0: real DR2 eyes lose a little in the VAE (E 1.50 -> 1.35), so 0.87 is the best possible for DR0 -> DR2.

## 2. Why (evidence, strongest first)

| cause | evidence | which plan attacks it |
|---|---|---|
| **A. The nearest "DR2" is a healthy-looking DR2.** The edit moves an eye to the closest image that fits the label. | 15 % of real DR2 photos look healthy to both graders, a quarter have E < 0.71 (mean 1.40). A healthy eye can become "DR2" without a lesion. | P1, P4, P6, P7 |
| **B. The model never sees the same eye with and without disease.** It must guess what the grade changes, mixed with camera, age, blur. | Removal works, adding does not; blur also changes with the grade. | **P1** |
| **C. The null label looks like DR2.** Guidance pushes away from the average of all grades (E 1.39), which sits on DR2 (1.50). | CFG 2 / 3 / 4 gives DR0 -> DR2 0.30 / 0.26 / 0.22: more guidance, less DR2. (An older set of edits with the first decoder; compare these three only with each other.) | P3, P1 |
| **D. The grade is one number, the same for every patch.** DR2 is literally "half of DR4". | 99.9 % of the grade-embedding variance lies on one line, positions 0 / 0.24 / 0.49 / 0.74 / 1. Counter-evidence: in the paper, one-hot grades did not beat the single number. | P2 |
| **E. Lesions are a few pixels**, so they hardly count in the loss. | v3 is weak at DR2 even from pure noise (E 0.76 against 1.50). | P1, P5 |

## 3. The plans at a glance

| rank | plan | idea in one sentence | needs | cost | main risk |
|---|---|---|---|---|---|
| **1** | **P1 reverse pairs** | v3 removes disease well, so remove it from every real diseased eye and train the model on the way back: healthy version in, real diseased photo out | pairs (2 h 15 min RTX), fine-tune + tuning (75 min H200), edits (25 min RTX) | ~5.5 tokens | lesions that are too many or patchy, and a lower likeness to the eye (both seen in the small test) |
| **2** | **P6 detour over DR4** | go healthy -> DR4 -> DR2, because v3 can do both of these steps but not the direct one | sampling only | 0.6 token | two round trips change the eye more |
| **3** | **P7 visible flag** | tell the model which photos look like their label, then ask for "DR2 that looks like DR2" | fine-tune | ~3 tokens | alone it gives no before/after examples |
| **4** | **P4 visible-disease sampling** | show the model mostly DR2-DR4 photos where the disease can be seen | one flag in the fine-tune | 0 extra, or 3 tokens alone | the model may forget subtle cases |
| **5** | **P2 cumulative grade LoRA** | each grade switches on one more small set of weights in every layer, so the effect can differ from patch to patch | fine-tune and a control | 6 tokens | may not be the bottleneck (cause D is unproven) |
| **6** | **P3 ordinal guidance** | a small classifier that reads noisy latents pushes the edit up from below DR2 and down from above | classifier (laptop), sampling only | 1-2 tokens | classifier tricks instead of lesions |
| 7 | P5 add-ons | lesion-weighted loss, neighbour-grade contrast, grader loss | flags | +0-3 tokens each | each can add artefacts |

Only P1 and P6 have evidence of their own so far (section 5): P1 with a small network on the full benchmark, P6 with the old model v1 on 40 eyes. The other ranks are judgement.
The rank says how much a plan can give. The order in which to *run* them is in `00_START_HERE.md`: first the laptop version of P1 (free), then P6 (nearly free).

## 4. Critical review

### P1 reverse pairs (main plan)
- **Evidence so far:** a network nine times smaller than v3, trained for half an hour on 888 eyes, already does it for DR2 (section 5). It has not worked for DR3 yet.
- **Why it should work:** the target is always a real photo with real lesions; both images of a pair are the same eye, same camera,
  same blur, so the only thing left to learn is the disease. This also removes the blur confound of the main contribution
  by design. It answers causes A, B, C and E at once.
- **What can go wrong**
  1. *Copying:* the two images of a pair are almost the same, so the model can learn to copy and add too little. This is what the first small test showed; the two countermeasures fixed it.
     Countermeasure: lesion-weighted loss, strong noise on the source input.
  2. *Traces:* the healthy version may keep a faint smudge where the lesion was. The model then learns "put a lesion on the smudge"
     and does nothing on truly healthy eyes. Not the problem in the small test, but check it with v3 (trace test).
     Countermeasure: noise on the source, and forward rows (clean healthy photo in, detour result out).
  3. *Few severe eyes:* without the benchmark patients and v3's validation photos about 490 DR3 and 320 DR4 eyes remain. DR4 already works, so keep v3 for it if P1 is worse there.
  4. *Guessing where lesions go:* one healthy eye has many possible DR2 versions. Because we sample from noise, the model gives one of them, not a blurry average.
- **Novelty, honestly:** the trick itself is known. Paint by Inpaint (CVPR 2025, arXiv 2404.18212) learns to add objects by removing them first;
  Bootstrap Your Generator (June 2026, arXiv 2606.03911) reconstructs the real source from its own edit for general photo editing.
  New here: ordinal disease grades, using only the direction that is measured to work, pairs matched in camera and blur to remove a
  confound, and the trace test. Cite both papers.
- **Effect on the other results:** FID of upward edits should stay or improve (real targets); PSNR of upward edits will drop a little, as it must when lesions appear.

### P6 detour over DR4
- **For:** uses only what v3 already does well (0->4: 1.04, 4->2: 0.94), needs no training, and explains the failure: the model knows DR2 lesions,
  it only cannot reach them from a healthy eye. **Against:** the eye goes through two round trips, so PSNR / LPIPS will be worse than for direct edits;
  haze of DR4 photos may come along; 2->3 would overshoot, so that pair stays direct. It is a trick, not a method: in the paper it is the strong baseline
  that P1 has to beat.

### P7 visible flag
- **For:** attacks cause A, keeps every photo, stays with whole grades, changes the conditioning (the owner's direction), and brings its own control
  (same weights, flag off). The plain grader confirms the split it is based on: DR2 photos with the flag have E 1.78, the others 0.88.
  **Against:** no matched examples (cause B); asking for the best part of the data is a known trick.

### P4 visible-disease sampling
- **For:** nearly free, attacks cause A directly. **Against:** it changes what "DR2" means (clear DR2), which must be said in the paper;
  the robust grader chooses the photos, so the plain grader and the probe must confirm the gain. Subtle DR2 eyes are down-weighted, never removed.

### P2 cumulative grade LoRA
- **For:** fits the owner's wish to change the grade conditioning; grades stay whole numbers; DR3 = DR2 plus one more step by construction;
  small checkpoint (about 25 MB); equals v3 at the start. **Against:** cause D is plausible but unproven, and the paper's one-hot result speaks against it.
  Cumulative grade *vectors* are already published (Kurt et al. 2025, PMC12563237, ulcerative colitis); per-layer LoRA steps are the new part.
- **Must have a control:** the same LoRA without the grade switch. Otherwise a gain may just be extra training.

### P3 ordinal guidance
- **For:** no training of the big model, and DR2 gets its own direction. **Against:** the graders and this classifier learn from the same labels, so part of a gain
  can be "pleasing the classifier". Keep the push small (at most 20-30 % of the model's own velocity) and trust the probe and the pictures more than the plain grader.

### P5 add-ons
- Lesion-weighted loss: cheap once the pairs of P1 exist, because the pair file carries a map of where the disease was. Too much weight gives salt-and-pepper lesions.
- Neighbour-grade contrast: the true grade must explain the photo better than its neighbours. Doubles the training cost; prior art MCLR (2603.22364), Takezaki & Uchida (2403.00452).
- Grader loss on the clean estimate: strongest push, highest risk of fooling the grader. Last resort.

## 5. Tested tonight on the laptop (v3's weights are only on the cluster, so these are small or indirect tests)

| test | result | decision |
|---|---|---|
| **How visible are the grades?** (graders on all 19,165 photos) | looks healthy to both graders: DR0 75 %, DR1 51 %, DR2 15 %, DR3 3 %, DR4 4 %. 42 % of the DR2 photos do not look like their label (plain-grader E 0.88 instead of 1.78) | supports P4 and P7; do not chase DR1 |
| **P6 detour**, old model v1, 40 tuning eyes | mean share of 0->2, 1->2, 0->3, 1->3: **0.11 direct, 0.50 with the detour**; new pale lesions on clean places in the pictures; 13 new spots per eye, but a real DR2 eye has only about 2 to lose (DR4: 10); PSNR 32 -> 27 dB | run it first with v3; it probably leaves too many DR4 marks in the "DR2" |
| **P1 reverse pairs**, small network (52 M, 20 minutes, 888 eyes), first recipe | DR0->DR2 0.33 (v3 on the same eyes 0.16), but its DR0 baseline also rose (E 0.53, real 0.30); cured DR2 eyes only 0.20 -> 0.43 (real 1.36) | right direction, too weak; recipe improved, see `P1_reverse_pairs.md` |
| **What differs inside a pair?** (pictures) | mostly v3's drift on vessels and rim, lesions are a small part | lesion map from two edits, lesion-weighted loss |
| **P1 with the improved recipe** (lesion-weighted loss, strong source noise, visible photos first), small network, 48 healthy eyes | DR2: E 0.93 / 1.31 (plain / robust) instead of 0.70 / 0.79, DR3: 1.41 / 1.99 instead of 1.05 / 1.38; healthy eyes react as strongly as cured ones | **new lesions on clean places in 4 of 5 pictures, v3 shows none there**; recipe kept for v3 |
| **the same small network on the whole benchmark** (1000 eyes) | **DR0->DR2 0.19 -> 0.56, DR1->DR2 0.04 -> 0.46**; DR3 not better and less real (KID_acq 1.86 -> 4.25); likeness to the eye lower (PSNR 40.9 -> 35.0 for DR0->DR2) | **use it for DR2, v3 for the rest** (`v3_p1small`: mean share of the failing pairs 0.43 -> 0.59, FID 11.9 -> 11.8); full table in `P1_reverse_pairs.md` |
| control: the same network asked for the eye's own grade | healthy eyes rise from E 0.31 to 0.56 and DR1 eyes from 0.59 to 0.77 without any reason | about 0.2 of the shares above is its own noise; this control is now part of plan P1 |
| **the same network with guidance 6 instead of 2.5** (chosen on 77 tuning eyes, then run once on the benchmark) | **DR0->DR2 0.67, DR1->DR2 0.65**, mean share of the failing pairs **0.65** (v3 0.43), FID 11.9, QWK 0.552 (v3 0.542); its own noise is down to 0.06 and 0.03; PSNR 34.8 for DR0->DR2; 8.7 new spots per eye, about 2.2 would be right | **best model so far: `v3_p1small_w6`**. All pass marks met except the mean share (0.70), because DR3 is still v3's |
| **P3 ordinal guidance**, the classifier on noisy latents (12 minutes of training) | AUC for DR2+ 0.67 / 0.66 / 0.57 at tau 0.2 / 0.6 / 0.9: below the plan's own limit of 0.70 | train it longer (45 minutes) before using it; still below 0.70: drop P3 |
| **Best of several edits** (CFG 2, 3, 4; choose with the robust grader, judge with the plain one) | DR0->DR2 0.29 instead of 0.26; DR0->DR3 0.78 instead of 0.71 | **dropped**: v3 does not produce a DR2 to choose from |
| **Drift correction**: photo + (edit to target - edit to own grade), 16 eyes per pair | DR0->DR2 0.16 -> **0.60**, robust grader agrees - **but in the pictures (5 eyes) it was mainly dust specks and light reflexes made stronger**, and without that part the gain is gone (next row) | **dropped, and a warning**: a grader can be fooled. Always look (`fid_fair/look.py`) and count (`fid_fair/spots.py`: only 20 % of its spots are new, 50 % in v3's good DR0 -> DR4 edits) |
| the same without amplifying anything (only the part both edits share is removed) | 0->2 0.21, 1->2 0.12, 2->3 0.66, 1->3 0.64 (plain edits: 0.16 / 0.17 / 0.69 / 0.69), PSNR +0.1 dB | **dropped**: no effect |

Pictures of these tests are in `pictures/` (columns: photo, first set, second set, then the same zoomed). Everything measured with a grader was also looked at.

## 6. Dropped, with the reason

| idea | reason |
|---|---|
| Best-of-K selection, and fine-tuning on the selected edits | measured tonight: nothing good to select for DR2; P1 trains on real photos instead of our own images |
| Source-grade guidance, FlowEdit, fractional grades, lesion mask for structure | ruled out by the owner or by an earlier test |
| Left / right eye pairs of one patient | only 235 patients have a DR0 and a DR2 eye, and two eyes are never the same picture |
| Attention to separate grade tokens | P2 gives the same per-patch freedom with less code; one token gives every patch the same output |
| New VAE encoder that keeps small lesions | needs a full retrain of the generator; the VAE costs only 0.13 of the share |
| Bigger K, higher CFG, guidance interval | measured: more CFG makes DR2 worse, the interval lowers the swing |
| More noise (tau 0.9-1.0) for upward edits | even from pure noise v3's DR2 only reaches E 0.76, a share of 0.38, and the eye would be lost |
| Small steps DR0 -> DR1 -> DR2 | DR1 -> DR2 covers only 4 %, so the chain is worse than the jump |
| Guidance with a weaker copy of the model (autoguidance, Karras et al. 2024) | improves image quality rather than the grade; does not touch cause A or B |
| Pasting real lesions into healthy eyes | needs lesion masks and blending; P1 learns the same from the pairs without cutting and pasting |
