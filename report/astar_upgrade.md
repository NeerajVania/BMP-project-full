# Upgrading the project to paper level: overnight work, 2026-12-22

**Status, 2026-12-23 20:00 IST.** Wave 1 was submitted to the cluster on 2026-12-22 at 10:12 IST (approved 10:05).

- Both checks passed: the paper-model self-test matched its own sampler exactly (max |diff| 0), and the dry run
  reproduced v3's split.
- Job C (v3 re-edited, stored as latents) is on the laptop and scored: sections 5.1 and 6.1.
- The other jobs were due to finish on 22 December around 17:15. Their results are not checked or pulled yet,
  because the laptop is off the campus network.
- Nothing was committed. Every file below is new or opt-in, and a backup was kept of the one file I changed.

## In one minute

- **New contribution.** EyePACS links DR grade with photo blur.
  - Our model copies and amplifies the link. From noise, its DR4 − DR0 sharpness gap is −0.84 SD, against −0.73
    in real photos.
  - CFG makes it stronger.
  - The standard per-grade realism metric rewards it.
  - The fix, acquisition-held guidance (section 3), is written and tested on the laptop. Its first real run is in
    wave 1.
- **The eye looks better.** A detail-calibrated decoder (section 5):
  - VAE-only FID 11.0 → 10.0; real eyes score 9.3;
  - vessel contrast 0.82 → 0.93 of the source;
  - on real edits, from the same latents: FID 8.95 → 7.81, vessel contrast 0.81 → 0.92, same grades (section 5.1).
- **Fair comparison.** One benchmark scores every method on the same 1000 eyes, with paired 95 % intervals.
  - It reproduces our earlier numbers (section 6.1).
  - A deliberate shortcut test shows why plain per-grade KID can't be trusted (section 6.2).
  - The paper's model joins as an editor: two protocols in wave 1, the third (SDEdit) in wave 2.
- **Waiting for the campus network:** the rest of wave 1 (jobs 3729 and 3731–3736; section 7). It holds the main
  result, `acq` against `ctrl`, and the paper's model as an editor.

## 1. The contribution, in short

**Old story: "our counterfactuals look more real".** It has two weaknesses. It rests mostly on engineering (a
better VAE decoder and a better sampler). It also had no head-to-head test against other methods.

**New story: acquisition-confounded guidance, and a fix for it.** Proposed paper title: *"Holding the camera
still: acquisition-held guidance for diabetic-retinopathy counterfactuals"*.

1. **A new failure mode, shown with numbers** (section 2):
   - EyePACS confounds DR grade with photo sharpness: DR4 photos are blurrier than DR0 photos.
   - Generative models copy this shortcut. The published model of Schmidt et al. (MICCAI 2026) reproduces it at
     about the real strength (Spearman −0.22 against −0.26 in real photos), and ours amplifies it (−0.41).
   - Classifier-free guidance (CFG) amplifies it further. The stronger the guidance, the blurrier the DR4 edits.
   - The shortcut also works against the goal: DR graders read blur as milder disease. Blur therefore makes a
     counterfactual less convincing, while metrics such as FID against unmatched real sets reward it.
2. **A method that removes it** (section 3). The flow model is also conditioned on a label-free sharpness value,
   computed from the image. At edit time the source photo's value is held fixed in both CFG branches. CFG then
   amplifies p(grade | image, sharpness) instead of p(grade | image), so blur is explained away rather than
   added.
   - The theory, in a few lines, shows why the closest published method does not remove the confound and why
     plain "joint" CFG over-amplifies the nuisance:
     - factored CFG, Xia et al., arXiv 2506.14399 (2026) — does not remove the confound;
     - plain "joint" CFG — over-amplifies the nuisance.
   - To our knowledge no counterfactual paper has done this for an unlabelled acquisition nuisance.
3. **A deconfounded evaluation** (section 6):
   - realism measured against real eyes of the target grade, re-weighted to the source photos' sharpness
     (KID_acq);
   - paired 95 % intervals, because all methods edit the same 1000 eyes;
   - a check that it works: edits given exactly the real grade-linked blur score as *more* real on plain
     per-grade KID (significant), while KID_acq flags them (section 6.2).
4. **A real comparison** on the same 1000 held-out eyes, scored with three graders:
   - the paper's released model under three editing protocols, including its own;
   - three editing algorithms (SDEdit, RF-Inversion, our Heun inversion);
   - four guidance rules (plain CFG, factored CFG, joint CFG, held).
5. **"Make the eye look better"** (section 5): a decoder fine-tune with a detail-calibration loss, so decoded
   photos keep the source's fine detail (vessels, small lesions) instead of being smoothed.

## 2. Evidence gathered tonight

### 2.1 The dataset confounds grade with photo sharpness

Measured on the 19,165 training images. The sharpness score is the patch-median log Laplacian variance (green
channel, 16-px patches, eroded field of view), standardised.

| grade | DR0 | DR1 | DR2 | DR3 | DR4 |
|---|---|---|---|---|---|
| mean sharpness (SD units) | +0.02 | +0.27 | -0.06 | -0.07 | **-0.71** |

Other measures of the same effect:

- On 400 real eyes per grade, DR4 / DR0 ratios are 0.62 for Laplacian variance and 0.77 for vessel contrast.
- The Spearman correlation of grade with log-Laplacian is -0.26, and with vessel contrast -0.21.

### 2.2 Generators copy the confound, and CFG amplifies it

Same measures, 400 images per grade:

| images | Laplacian DR4/DR0 | vessel DR4/DR0 | Spearman (log-Laplacian / vessel) |
|---|---|---|---|
| real | 0.62 | 0.77 | -0.26 / -0.21 |
| paper model (Schmidt et al.), from noise | 0.76 | 1.07 | -0.22 / +0.02 |
| our v3, from noise, CFG 4 | **0.51** | **0.61** | **-0.41 / -0.45** |

- Our model makes the shortcut stronger than in the real data.
- The paper's model shows it more weakly, but its images are much smoother overall: absolute DR0 Laplacian
  variance is 372, against 639 for ours and 933 for real eyes.

The same comparison in the method's own sharpness score (patch median, SD units; 400 images per grade):

| images | DR0 | DR1 | DR2 | DR3 | DR4 | DR4 − DR0 |
|---|---|---|---|---|---|---|
| real (training set) | +0.02 | +0.27 | −0.06 | −0.07 | −0.71 | −0.73 |
| paper model, from noise | −1.12 | −0.95 | −0.98 | −1.19 | −1.54 | −0.42 |
| our v3, from noise, CFG 4 | −0.17 | −0.26 | −0.44 | −0.82 | −1.01 | **−0.84** |

- In real photos the drop is concentrated at DR4. v3 turns it into a steady slide, with every grade step a bit
  blurrier than the last: a learned "grade → blur" dial.
- The paper's images are about 1 SD blurrier than real ones at every grade, and still blurrier at DR4.

Edits of the 1000 test eyes (Heun inversion τ 0.8, old decoder) at increasing CFG. Laplacian ratio is edit /
source:

| CFG | target DR0 | DR4 | DR4 / DR0 |
|---|---|---|---|
| 2 | 1.204 | 1.081 | 0.90 |
| 3 | 1.230 | 1.047 | 0.85 |
| 4 | 1.260 | 1.024 | **0.81** |

Stronger guidance means more blur at high grades. Plain CFG amplifies p(grade | image), and in this data blur
is evidence for high grade.

**Which image property does the grade direction change?** Measured on the 1000 test eyes for each property:

- the real DR4 − DR0 gap (reference eyes);
- the edits' change from DR0 target to DR4 target, as a share of that real gap.

| property (raw readings) | real DR4 − DR0 | CFG 2 | CFG 3 | CFG 4 | CFG 3, phase-2 decoder |
|---|---|---|---|---|---|
| fine-detail sharpness (patch score, the model input) | −0.78 SD | 5 % | 8 % | 10 % | 17 % |
| global sharpness (dominated by strong edges) | −0.77 SD | 14 % | 20 % | 26 % | 23 % |
| low-frequency contrast | +0.07 (log) | 13 % | 19 % | 23 % | 21 % |
| brightness | −0.10 (log) | 8 % | 12 % | 16 % | 12 % |
| vessel/lesion-scale contrast (DoG band, 2–8 px) | −0.10 (log) | −139 % | −188 % | −227 % | −203 % |

Reading the table:

1. **Edits at τ 0.8 copy only part of the shortcut, but more at higher CFG.** The inverted source latent already
   fixes most of the photo's acquisition. A meaningful but modest 8–26 % of the real gap gets through, and every
   acquisition-type property grows with CFG.
2. **The lesion-scale band moves the opposite way, as it should.** Edits toward DR4 add mid-scale structure
   (haemorrhages, exudates). Edits toward DR0 remove it (−0.09).
3. **From noise there is no source to hold the acquisition**, and v3 exceeds the real confound: Spearman −0.41
   against −0.26.

So in our default τ 0.8, CFG 3 edits the gain should be real but small. The method should matter most where the
source constrains less:

- stronger guidance;
- full inversion (τ 1.0), our strongest grade control, where DR4 used to collapse into blur;
- generation from noise.

The cluster plan includes exactly these stress tests.

**How much blur does the flow really write?** The reading depends on the decoder, so I checked each decoder on real
eyes first (`fid_fair/decoder_blur.py`, 2026-12-23). Same v3 edits, CFG 3, 1000 eyes:

| decoder | raw blur gradient | the decoder's own DR4 bias | corrected gradient [95 %] | equal to a photo blur of … of the real gap |
|---|---|---|---|---|
| original | −0.062 | −0.003 | −0.059 [−0.137, +0.014] | 17 % [−4, 39] |
| phase 2 | −0.136 | −0.062 | −0.074 [−0.116, −0.032] | 15 % [7, 24] |
| detail (section 5) | −0.005 | +0.056 | −0.060 [−0.096, −0.028] | 14 % [7, 22] |

- **No decoder hides blur specially.** A known blur (σ 0.5 px, on 160 real photos) survives encoding and decoding
  at 41, 55 and 49 %.
- **Each decoder draws DR4 eyes with its own bias.** At equal photo sharpness, phase 2 draws a real DR4 eye
  0.06 SD softer than a DR0 eye, and the detail decoder draws it 0.06 SD crisper.
- **With that bias removed, all three agree:** −0.06 to −0.07 SD. That equals a photo blur of about 15 % of the real
  gap on these eyes (−0.87 SD).
- **The latents agree without any decoder** (`fid_fair/latent_blur.py`): −0.085 SD of latent sharpness (SE 0.015),
  12 % of the real latent gap (−0.71), with the same sign for every source grade.
- The correction assumes that the bias measured on real DR4 eyes also holds for edits toward DR4.
- Two methods compared through the same decoder need no correction, because the bias cancels. That covers every arm
  comparison in wave 1.

This replaces an earlier reading in this report, which took the phase-2 value (−0.13) as the true one and blamed the
original decoder's grid texture for hiding it.

### 2.3 Graders read blur as milder disease

Gaussian blur on real eyes, mean change in E[grade]:

| blur σ | Berens plain | binary (referable) | robust (TRADES) |
|---|---|---|---|
| 1 px | -0.17 | -0.08 | -0.03 |
| 2 px | -0.81 | -0.30 | -0.36 |

So when a counterfactual adds blur while it adds lesions, the two partly cancel in the grader's eyes. This may
explain part of the DR2 under-editing seen with the Berens grader; the benchmark will tell. The RETFound probe
barely reacts to blur (at most 0.11), which is why it is the second referee.

### 2.4 Standard realism numbers reward the shortcut

Three observations (the first two from tonight's decoder sweep, 1000 test eyes, VAE only):

- **Inception FID and fundus-feature FD disagree.** The smoother decoder wins on FID (11.0 vs 17.1), while the
  sharper original decoder wins on FD-fundus (14.3 vs 15.3).
- **FD-fundus against the 10k pool mostly measures the grade mix.** The real test eyes themselves score 18.0,
  worse than any decoder. The pool is mostly DR0, and the grader-based features encode grade.
- **Any per-grade realism score against real DR4 eyes rewards blur**, because real DR4 photos are blurrier.
  Section 6.2 shows it directly: a 0.5 px blur on the DR4 edits significantly improves plain per-grade KID.

The benchmark therefore reports KID_acq (section 6), and the older numbers only for continuity.

## 3. Method: acquisition-held guidance

**Sharpness value s** (`src/ori/acq.py`):

- Computed as:
  - take the median, over 16×16 patches fully inside the field of view, of the log Laplacian variance of the
    green channel;
  - standardise it with constants fitted on the 19,165 training images;
  - clip it at ±4 SD.
- It needs no labels and no network.
- The median over patches is deliberate. Lesions are sparse and change few patches, while defocus blur changes
  all of them. The value therefore tracks the photo, not the disease.

**Model** (`src/ori/models/dit_acq.py`):

- v3's DiT, plus `EmbedFC(1, 1024)` for s, added to the timestep and grade embedding (the same path the grade
  uses).
- The new layer's output is zero-initialised, so the model starts exactly equal to v3. A unit test confirms
  this to 1e-6.
- Optional: cumulative grade steps. These are learned, zero-initialised vectors d1..d4, and grade g adds
  d1 + ... + dg (the grade-conditioning idea from 2026-12-13).

**Training** (`train_rf_acq.py`):

- Fine-tuned from v3 on exactly v3's training split (17,233 images), with v3's loss and augmentations.
- 10k steps at batch 16, with EMA 0.999.
- Learning rates: 2e-5 for the old weights, 2e-4 for the new layer.
- Grade and sharpness are dropped independently, each with p = 0.1. All four combinations, (g, s), (g, ∅),
  (∅, s) and (∅, ∅), are therefore learned, and the guidance rules below need every one of them.

**Edit** (`fid_fair/gen_cf_acq.py`):

- Heun inversion to τ = 0.8 under (source grade, source s).
- Regeneration under the target grade with

  v = v(∅, s_src) + w · [ v(g_tgt, s_src) − v(∅, s_src) ]

### 3.1 Why this removes the confound, and what the alternatives do

For rectified flow, v(c) − v(∅) = −τ/(1−τ) · ∇ log p_τ(c | x_τ). The family of guidance rules is shown below.
The first two are on the left of the arrow, the rest are the distributions each rule samples from.

| rule | velocity | samples from | grade direction |
|---|---|---|---|
| plain CFG (`none`) | v(∅,∅) + w[v(g,∅) − v(∅,∅)] | p(x) p(g\|x)^w | ∇ log p(g\|x): **confounded** |
| factored CFG (Xia et al.) (`fcfg`) | v(∅,∅) + w[v(g,∅) − v(∅,∅)] + w_s[v(∅,s) − v(∅,∅)] | p(x) p(g\|x)^w p(s\|x)^{w_s} | **confounded**, plus a separate pull toward s |
| joint CFG (`joint`) | v(∅,∅) + w[v(g,s) − v(∅,∅)] | p(x) p(s\|x)^w p(g\|x,s)^w | clean, but s is **amplified w-fold** (over-sharpening risk) |
| **held (ours)** (`held`) | v(∅,s) + w[v(g,s) − v(∅,s)] | p(x) p(s\|x) p(g\|x,s)^w | **clean**; s is only conditioned on |

The confounded part is visible from Bayes' rule:

∇ log p(g|x) = ∇ log p(g|x,s) + ∇ log p(s|x) − ∇ log p(s|x,g).

The last two terms ask: how much does knowing the grade change the model's belief about the photo's sharpness?
With grade-dependent sharpness, they push a DR4 target toward blur.

- **Held guidance** removes exactly those terms.
- **Factored CFG** keeps them, adds a second force pulling the other way, and leaves the two to fight.
- **Joint CFG** removes them, but also multiplies the sharpness pull by w.

On one trained model the benchmark compares all four rules (`--guide none|fcfg|joint|held`). Prior work also
differs from ours on labels and dropout:

- Xia et al. (FCFG, ICML 2026; checked against arXiv v5 tonight) need labelled attributes.
  - Each group's term conditions on that group alone, with the other groups set to null. No term conditions on
    all attributes.
  - They train with joint dropout (the whole condition vector nulled) and leave group-wise dropout to future work.
  - They treat correlated attributes (e.g. Male–Young in CelebA-HQ) as dataset bias and do not adjust for them.
  - In our comparison FCFG runs on a model trained with independent dropout. Its group-only terms are then
    in-distribution, so this is a stronger FCFG than in their paper.
- DeCoDEx (Fathi et al. 2024) needs a trained confounder detector.
- Ours needs neither labels nor a detector, and uses independent dropout.

| work | domain | nuisance handled | nuisance labels needed | how |
|---|---|---|---|---|
| Schmidt et al. 2026 (ODM, the paper we build on) | DR fundus | none (identity via structure encoder) | n/a | label + structure CFG |
| Ilanchezian et al. 2025 (DVCE, PLOS Digit Health) | DR fundus | none | n/a | classifier-guided diffusion |
| Xia et al. 2026 (factored CFG) | faces, mammography, chest X-ray | amplification between labelled attributes | yes | factored CFG |
| Fathi et al. 2024 (DeCoDEx) | chest X-ray | support-device artifact | yes (detector) | detector guidance |
| CauDR 2023 | DR | camera as confounder | yes | classifier training only |
| Roos et al. 2026 (WACV); Diffusing DeBias 2025 | general | analyse bias amplification by samplers and diffusion | n/a | analysis / debiasing classifiers |
| **ours** | DR fundus | acquisition sharpness, label-free | **no** | held-nuisance CFG + independent dropout |

## 4. Consequences: what should improve, and what could get worse

| aspect | expected effect | risk | how we will see it |
|---|---|---|---|
| blur added at high grades | the DR4 − DR0 sharpness gradient goes to ≈ 0 once the decoder's bias is removed (section 2.2). In τ 0.8, CFG 3 edits it is only about −0.06 SD (patch score, corrected) and −0.16 SD (global score, raw) to begin with; the large effect should show in the τ 1.0, CFG 4 and from-noise stress tests | none expected | `blur_gradient`, `lap`, `vessel`, per target |
| realism of high-grade edits | better against acquisition-matched real eyes | **sharp DR4 is rarer** in training (DR4 mean −0.71 SD), so lesions on sharp photos may look less natural | KID_acq per target, visual grids |
| grade shift (swing, QWK) | likely up for the plain Berens grader, since blur no longer cancels lesions | if blur was carrying part of the signal for some grader, its swing drops | 3 graders: plain, robust, referable |
| identity (PSNR, LPIPS) | unchanged | small changes from the fine-tune itself | control arm `ctrl`, same steps without s |
| plain per-grade realism (KID_t) | **looks worse** for DR4 | not a real loss: it rewards copying the confound (shown in section 6.2) | report it next to KID_acq, with that explanation |
| disease-caused haze (vitreous haemorrhage, cataract) | held fixed too, so PDR edits will not cloud the media | a clinician may expect some haze in severe PDR | the sharpness value can be changed on purpose (`--acq_shift`), which also gives "acquisition counterfactuals" |
| descriptor coverage | the value measures defocus and fine detail | if the confound is mostly low-frequency haze, the gain is smaller (section 2.2 measures this) | component table in 2.2 |
| model ignores s | possible after only 10k steps | then held = plain CFG, no gain | held-out velocity loss with s vs s dropped (printed by the training job) |
| why not just rebalance the data? | inverse-probability sampling (`ipw` arm) also decorrelates grade and sharpness, but only by re-using the few sharp DR4 photos: DR4 keeps 389 of 604 effective images, so lesion variety shrinks. It also gives no control over sharpness at edit time | if `ipw` matches `acq`, the simpler method wins, and the paper must say so | same benchmark, `ipw` vs `acq` |

Predictions, written down before any training run:

1. Held guidance reduces |blur_gradient| by at least half compared with `none` on the same model and with `ctrl`.
   The clearest test is the τ 1.0 and from-noise runs; in τ 0.8 edits the starting gradient is small.
2. KID_acq improves for targets DR3 and DR4.
3. Swing does not fall for the robust grader.
4. PSNR changes by less than 0.5 dB.
5. Joint CFG over-sharpens: Laplacian ratio above 1.1.
6. Factored CFG lands between `none` and `held` on blur.

Note added 2026-12-23, before any `acq` or `ctrl` result was seen: prediction 1 is judged on the bias-corrected
gradient (`fid_fair/decoder_blur.py`) and on the latents (`fid_fair/latent_blur.py`), not on the raw reading. With
the detail decoder, edits that hold sharpness perfectly read about +0.06 SD raw, not 0.

## 5. Making the eye look better: decoder detail calibration

**The problem.** The VAE round trip was the biggest realism loss, which is why phase 2 fine-tuned the decoder.
That fine-tune helped (FID 17.1 → 11.0), but it smooths fine texture: detail is 0.82 of the source and sharpness
drops 0.27 SD.

Tonight's sweep of the existing options showed that none gives a free win:

- blends of the old and new decoder weights;
- unsharp masking.

Plain L1 + LPIPS training keeps preferring smooth outputs. In a 300-step trial on the mean latent without the new
losses, detail fell further, from 0.80 to 0.69. With them it rose to 0.98.

**The fix.** I added opt-in losses to `train_vae_decoder_ft.py`:

- decode the mean latent (`--latent mean`);
- `--hf_weight`: L1 between the high-pass bands of output and source (σ 1 px);
- `--energy_weight`: L1 between their local detail energy (|high-pass| blurred at σ 4 px). This one asks for the
  right amount of texture at each place without demanding the exact pixels, which a decoder cannot know.
- `--aug flip`: only lossless augmentation.

Settings: weights 5 and 60, GAN off, 4,000 steps at batch 4, starting from the phase-2 decoder, on the laptop
(about 45 min). The weights were picked from 300-step trials: (0, 0), (5, 10), (5, 60) and (5, 150).

**Result.** VAE round trip of the 1000 test eyes. These eyes were held out from every decoder fine-tune.

| decoder | FID (pool) | KID same grade (Inception) | KID same grade (fundus) | PSNR | LPIPS | detail (Laplacian / vessel) | sharpness change | Berens E, DR0…DR4 | per-eye \|ΔE\| |
|---|---|---|---|---|---|---|---|---|---|
| real eyes | 9.34 | 0.05 (floor) | −0.01 | – | 0 | 1 / 1 | 0 | 0.31 / 0.59 / 1.50 / 2.02 / 2.51 | 0 |
| original | 17.07 | 6.43 | 0.61 | 37.64 | 0.0953 | 1.30 / 1.02 (grid artifacts) | +0.12 | 0.46 / 0.61 / 1.39 / 2.00 / 2.45 | 0.278 |
| phase 2 (our best so far) | 11.01 | 1.99 | 0.43 | 41.45 | 0.0470 | 0.83 / 0.82 | −0.27 | 0.38 / 0.56 / 1.36 / 1.93 / 2.35 | 0.234 |
| phase 2 + unsharp 0.3 | 10.92 | 2.85 | 0.70 | 40.14 | 0.0563 | 1.15 / 0.97 | +0.14 | 0.43 / 0.61 / 1.39 / 1.96 / 2.36 | 0.245 |
| **detail-calibrated (new)** | **10.02** | 2.05 | **0.30** | **41.62** | **0.0441** | 0.90 / **0.93** | +0.13 | 0.39 / 0.56 / 1.35 / 1.93 / 2.31 | **0.227** |

What improved:

- The gap to real eyes in FID shrinks from 1.7 to 0.7.
- Fundus-feature KID falls by 30 %, LPIPS by 6 %, and PSNR rises by 0.2 dB.
- Vessel contrast goes from 0.82 to 0.93 of the source.
- Grades per eye are slightly closer to the source's.

What did not improve:

- Same-grade Inception KID is unchanged (2.05 vs 1.99, within noise).
- The small downward grade bias at DR4 remains: 2.31, against 2.51 for real eyes. The frozen encoder's latent
  probably loses some lesion detail that no decoder can restore.
- Background texture now reads slightly above the source's sharpness (+0.13 SD). Strong edges are still a bit
  soft (Laplacian 0.90).

### 5.1 The same gain on real edits

The table above is the plain round trip. This one decodes the same v3 edits (job C, Heun inversion τ 0.8, CFG 3, 1000
eyes × 5 targets) with both decoders:

| metric | phase 2 | detail | difference [95 % interval] |
|---|---|---|---|
| FID (10k pool) | 8.95 | **7.81** | – |
| FID per target, mean (DR0 / 1 / 2 / 3 / 4) | 14.6 (10.5 / 9.6 / 9.8 / 15.0 / 28.2) | **13.3** (9.8 / 8.9 / 8.9 / 13.4 / 25.3) | – |
| KID_acq, mean of 5 targets | 2.96 | 2.69 | −0.27 [−0.54, +0.00] |
| plain KID, mean of 5 targets | 4.18 | 4.09 | −0.09 [−0.36, +0.18] |
| LPIPS | 0.081 | **0.078** | −0.003 [−0.003, −0.003] |
| PSNR | 39.72 | **39.78** | +0.06 [+0.03, +0.08] |
| vessel contrast, share of the source | 0.81 | **0.92** | +0.10 [+0.10, +0.11] |
| fine detail (Laplacian), share of the source | 0.80 | **0.88** | +0.08 [+0.07, +0.08] |
| QWK | 0.542 | 0.542 | – |
| grade swing, DR0 to DR4 | +2.23 | **+2.27** | +0.04 [+0.02, +0.06] |

- FID, LPIPS and detail clearly improve, and the grades hold.
- By eye the change is subtle: thin vessels are a little darker and the fine grain is kept, visible mainly in the zooms.
- The gain in sharpness-matched KID is borderline as a mean. By target it is better at DR0, DR1, DR2 and DR4 (−0.3 to
  −0.7) and **worse at DR3** (+0.37 [+0.08, +0.66]).
- On plain reconstructions the plain Berens grader's QWK drops slightly, 0.542 → 0.523 (−0.018 [−0.035, −0.003]). The
  robust grader shows no change (+0.004 [−0.006, +0.014]), and the edits show none either.

Figures:

- `OrdinalDiffusionModels/out/bench/fig_decoders.png`: 5 eyes, with ×4 zooms.
- `OrdinalDiffusionModels/out/bench/fig_decoder_edits.png`: the same edits of 2 typical eyes through both decoders.
- The phase-2 decoder smooths the grain; the original decoder draws a faint grid.

Weights:

- `out/vae_dec_detail/vae_ft_ema.pt`, a full VAE state dict that loads like `model.pt`.
- `out/bench/decoder_for_probe.pt`, the decoder only, 107 MB, md5 3a70afa4…, for the cluster.
- **Recommendation:** use this decoder for all new benchmark sets. Every set is stored as latents, so the old
  decoder's numbers can still be reproduced.

## 6. Benchmark and comparison plan

**Test set.** 1000 held-out eyes, 200 per grade (cf_sources_v1.csv). Every method edits every eye to all 5
grades. 86 of the 1000 eyes are also in v3's validation split, so no version of v3 ever trained on them.

**Scoring script.** `fid_fair/score_bench.py` reads PNG folders or latents. It scores:

- **realism:**
  - FID against the 10k pool, for continuity;
  - per target: KID_t (plain); **KID_acq** (real eyes of that grade re-weighted to the sources' sharpness
    distribution, with effective size ESS and a real-eye floor); KIDf_acq (the same in fundus-grader features);
  - KID_same (identity edits);
- **grade:** E[grade] per target for the Berens plain and robust graders, QWK, accuracy, calibration against
  real eyes, swing, bleed, and P(referable);
- **keep:** PSNR and LPIPS against the source (all edits, same grade, changed grade);
- **acquisition:** Laplacian and vessel ratios, sharpness change per target, and the blur gradient;
- **`--compare A B`:** paired differences with 95 % intervals from 200 stratified half-samples.

On synthetic data, re-weighting brought a nuisance-shifted KID from 11.8 down to noise level (≈ −2 ± 2).

**Competitors:**

| group | what | where |
|---|---|---|
| the paper (Schmidt et al. 2026) | released equistruct model: (a) its own protocol, new noise + the source's structure code; (b) SDEdit; (c) DDIM inversion = our editing algorithm on their model. w_c 7, w_s 1.5 as published | `fid_fair/edit_paper.py` (self-test: bit-for-bit vs their sampler) |
| editing algorithms on v3 | SDEdit (Meng et al. 2022), RF-Inversion (Rout et al. 2025), Heun inversion (ours); FlowEdit (Kulikov et al.) was already tested in job 692 | `gen_cf_acq.py --method` |
| guidance rules on the new model | plain, factored (Xia et al.), joint, held | `gen_cf_acq.py --guide` |
| controls | v3 as is; v3 + the same fine-tune without s (`ctrl`) | `acq_arm.sbatch` |
| "just rebalance the data" | the same fine-tune without s, but every grade sampled with the same sharpness mix (inverse-probability weights, `--sharp_balance 1`) | `ARM=ipw` |
| optional | DVCE (Ilanchezian et al. 2025): unconditional 256-px diffusion model, 200 re-spaced steps from T/2, guided by the plain + robust Berens ResNet-50s with cone projection; 5-class and binary configs. Code: github.com/berenslab/retinal_image_counterfactuals (MIT). Weights: Zenodo 10256824 `checkpoints.zip` **4.1 GB** (CC BY 4.0; fundus + OCT models), plus an ImageNet robust model from a Dropbox link. They guide with the same Berens classifiers we score with, so only the RETFound probe can referee them | needs: your OK for the 4.1 GB download (campus Wi-Fi; the cluster cannot reach Zenodo), ~2 GB free on the cluster for the fundus checkpoint, and a subset (e.g. 20 eyes per grade), because classifier-guided sampling costs roughly 0.5–1 min per counterfactual (my estimate, not stated by the authors) |

**Like-for-like numbers** (`fid_fair/scoreboard.py`, updated 2026-12-23): same eyes, Berens grader, and the same FID
for every row (1000 images, 200 per target, against the 10k pool; mean ± SD of 10 draws).

| set | FID | QWK | swing |
|---|---|---|---|
| **ours now** (v3, Heun inversion 0.8, CFG 3, detail decoder) | **11.9** ± 0.3 | 0.542 | +2.27 |
| ours before that night (same model and settings, phase-2 decoder) | 13.0 ± 0.3 | 0.542 | +2.23 |
| VAE only, detail decoder | 10.0 | 0.523 | +1.92 |
| VAE only, phase-2 decoder | 11.0 | 0.542 | +1.96 |
| paper, from noise | 38.4 ± 0.5 | 0.779 | +3.38 |
| real eyes | 9.3 | 0.589 | +2.20 |

- On the same draws the detail decoder lowers the FID of our edits by 1.2 (1.1 to 1.4). That closes about a third of
  the gap to real eyes.
- This FID is not comparable with the one in sections 5.1 and 6.1, which uses all 5000 edits.
- The paper's row is new eyes drawn from noise, so its FID is not a fair contest with edits of real eyes. Its QWK is
  above that of real eyes because it exaggerates the grades (swing +3.38 against +2.20).

The new benchmark adds the paper's model as an editor, so both sides start from the same eyes.

### 6.1 First rows: the edit sets we already had, scored tonight

v3, Heun inversion τ 0.8, the 1000 test eyes × 5 targets (`out/bench/scores/`).

The script reproduces the earlier numbers:

- mean per-target FID 20.8 with the original decoder and 14.6 with the phase-2 decoder;
- QWK 0.542.

| set | KID plain | KID_acq | KID_same | QWK | calibration error | swing (Berens / robust) | PSNR | LPIPS | blur gradient (SD) |
|---|---|---|---|---|---|---|---|---|---|
| CFG 2 | 8.41 | 7.37 | 7.01 | 0.455 | 0.232 | +1.84 / +1.91 | 37.03 | 0.113 | −0.04 |
| CFG 3 | 9.09 | 8.21 | 8.17 | 0.570 | 0.181 | +2.39 / +2.30 | 36.63 | 0.124 | −0.06 |
| CFG 4 | 10.33 | 9.57 | 9.53 | 0.638 | 0.214 | +2.70 / +2.50 | 36.19 | 0.133 | −0.08 |
| CFG 3, phase-2 decoder | 4.18 | 2.96 | 3.14 | 0.542 | 0.163 | +2.23 / +2.28 | 39.73 | 0.081 | −0.13 |
| the same edits remade in bf16 (job C), phase-2 decoder | 4.18 | 2.96 | 3.14 | 0.542 | 0.164 | +2.23 / +2.28 | 39.72 | 0.081 | −0.14 |
| job C, **detail decoder (best so far)** | 4.09 | 2.69 | 2.75 | 0.542 | 0.166 | +2.27 / +2.29 | 39.78 | 0.078 | −0.01 |
| real eyes (floor) | – | ≈ 0 | ≈ 0 | 0.590 | – | +2.20 / – | – | – | 0 |

1. **CFG trades realism for grade, and blur grows with it.** From CFG 2 to CFG 4:
   - QWK rises from 0.455 to 0.638, and the swing from +1.84 to +2.70;
   - KID_acq worsens from 7.4 to 9.6;
   - the blur gradient steepens from −0.04 to −0.08.

   The method aims to keep the first effect without the third.
2. **bf16 changes nothing that matters.** All wave-1 edits by our model run in bf16. Against the older fp32 set, FID is
   8.95 vs 8.94, QWK is equal, KID_acq moves by +0.002 [−0.005, +0.009] and PSNR by −0.003 dB.
3. **Plain per-grade KID penalises edits for keeping the camera.** CFG 3 with the phase-2 decoder, per target, plain →
   acquisition-matched:
   - DR4: 7.1 → 3.2;
   - DR1: 5.3 → 3.5;
   - DR0, DR2 and DR3 barely change.

   At DR4, more than half of the apparent "unrealism" is that the edits keep the sharper source photos, while real
   DR4 photos are blurrier. Plain KID would reward a method that blurs. The next subsection tests exactly that.

### 6.2 Does the metric catch the shortcut? A deliberate test

I took the best edit set and blurred only its DR4-target edits, by 0.5 px and only inside the field of view
(`fid_fair/blur_shortcut.py`).

- The blur gradient goes from −0.13 to −0.79 SD, about the real DR4 − DR0 gap (−0.78).
- The set now copies the dataset's confound, as a generator that learned the shortcut would.

Paired comparison with the unblurred set, same 1000 eyes:

| metric | best set | + DR4 blur | difference [95 % interval] | reading |
|---|---|---|---|---|
| plain KID, DR4 target | 7.13 | 6.57 | −0.56 [−1.06, −0.07] | **rewards the shortcut** |
| KID_acq, DR4 target | 3.17 | 5.47 | +2.30 [+1.83, +2.78] | penalises it |
| FID against the 10k pool | 8.94 | 9.32 | – | slightly worse |
| PSNR / LPIPS | 39.73 / 0.081 | 39.71 / 0.084 | −0.01 dB / +0.003 | barely notices |
| Berens E at the DR4 target | 2.63 | 2.63 | 0.00 [−0.01, +0.01] | does not notice |
| blur gradient | −0.13 | −0.79 | −0.66 [−0.68, −0.65] | shows it directly |

- A realistic amount of grade-linked blur makes the edits look *more* real to the standard per-grade metric, by a
  significant margin, and the grade numbers do not move. Only KID_acq and the blur gradient expose it.
- A blur far beyond the real gap is caught by every metric: 1 px at DR4, a gradient of −2.2 SD, gives plain KID
  +20 and KID_acq +27. Plain KID is fooled exactly when the shortcut matches the data, which is what a trained
  generator learns.

## 7. Cluster plan

The exact commands are in `OrdinalDiffusionModels/hpc/RUNBOOK_astar.md`. Short version:

| wave | jobs | tokens | wall time (2 jobs at once) |
|---|---|---|---|
| checks | paper self-test (RTX 15 min), dry run of the sharpness arm (H200 25 min) | ~1 | 25 min |
| 1 | `acq` with stress tests (H200 ~3 h 45), `ctrl` (H200 ~2 h 20), v3 baselines incl. τ 1.0 and CFG 4 (RTX ~1 h 55 total), paper inversion (RTX 2 × 1 h 30), paper's own protocol on 500 eyes (RTX 2 × 1 h), probe referee (RTX 30 min) | ~20 | ~6–7 h |
| 2 (optional) | `ipw` (rebalanced data), `cum`, `both`, factored CFG, SDEdit and RF-Inversion on v3, paper SDEdit | ~19 | ~6 h |

**Submitted 2026-12-22 10:12 IST.**

| job | ID | GPU | expected |
|---|---|---|---|
| paper self-test | 3727 | RTX | passed: max \|diff\| 0 against their sampler, inversion round trip 50.2 dB |
| dry run, sharpness arm | 3728 | H200 | passed: split 17,233, both diagnostics, 8 eyes edited, 4.34 it/s |
| A: `acq` + stress tests | 3729 | H200 | started 10:15, ~14:00 |
| B: `ctrl` + stress tests | 3731 | H200 | after A, ~16:20 |
| C: v3 inversion (`--verify`) | 3730 | RTX | **done** in 39 min; pulled, md5-checked and scored |
| D: paper inversion | 3732_[0-1] | RTX | after C, 2 × ~1 h 30 |
| E: paper's own protocol | 3733_[0-1] | RTX | after D, 2 × ~1 h |
| C2: v3 SDEdit 1.0 and inversion 1.0 | 3734, 3735 | RTX | after E, ~25 min each |
| C3: v3 at CFG 4 | 3736 | RTX | last, ~25 min; RTX queue done ~17:15 |

- Each partition has one full GPU, so the H200 jobs run one after the other, and so do the RTX jobs.
- Our edits run in bf16. In C's `--verify`, they differ from the fp32 reference sampler by up to 0.10–0.12
  latent units after 50 steps at CFG 3. The fp32 test gave 2e-5. Scoring shows no effect that matters
  (section 6.1).

**Disk.**

- Home is at 22.5 of 25.6 GB after deleting `~/.cache/pip/http-v2` and the four `cfdev_*` sets. All 15,504 files
  of those sets were checked against the laptop copies by md5.
- Wave 1 writes about 2.2 GB.
- Each output is pulled to the laptop and md5-checked as it finishes, and stays on the cluster until wave 2 needs
  the space.

## 8. Files

New:

- Model and method:
  - `src/ori/acq.py`
  - `src/ori/models/dit_acq.py`
  - `train_rf_acq.py`
- Editing, benchmark and comparison scripts:
  - `fid_fair/gen_cf_acq.py`
  - `fid_fair/edit_paper.py`
  - `fid_fair/score_bench.py`
  - `fid_fair/bench_metrics.py`
  - `fid_fair/probe_bench.py` (RETFound probe referee, cluster only)
  - `fid_fair/decoder_bench.py`, `fid_fair/fig_bench.py`, `fid_fair/blur_shortcut.py` (decoder table, zoom
    figures, shortcut test)
  - `fid_fair/scoreboard.py` (the like-for-like table in section 6, about 35 s)
  - `fid_fair/decoder_blur.py`, `fid_fair/latent_blur.py` (blur gradient without the decoder's bias, and without
    any decoder; section 2.2)
- Cluster jobs and runbook:
  - `hpc/acq_arm.sbatch`
  - `hpc/v3_bench.sbatch`
  - `hpc/paper_edit.sbatch`
  - `hpc/probe_bench.sbatch`
  - `hpc/pull_wave.sh` (pulls finished sets to the laptop and checks them by md5)
  - `hpc/RUNBOOK_astar.md`
- `model_weights/RF_v3_hparams_local/hparams.yaml` (laptop smoke tests only)

Changed:

- `train_vae_decoder_ft.py`. It gained the opt-in flags `--hf_weight`, `--energy_weight`, `--hf_sigma`,
  `--energy_sigma` and `--aug flip`, plus a `detail` read-out at validation.
- Defaults are unchanged.
- Backup: `C:\Users\WIN\AppData\Local\Temp\claude\s\031540818344\scratchpad\orig\train_vae_decoder_ft.py`.

Tests run on the laptop:

- **Unit tests of the new model** pass:
  - equal to v3 at start;
  - masking works;
  - cumulative steps;
  - CFG batching.
- **Generation script on v1 weights.** It matches `rf_sampler.edit_inversion` to 2e-5 in fp32. All 4 guidance
  rules and all 3 editing methods run end to end on a test checkpoint.
- **Training script on a tiny model.** It runs end to end, the new layers learn, and v3's split is reproduced.
- **Detail-loss trials** of the decoder fine-tune (section 5), then the full 4000-step run.
- **The benchmark script** on the four existing edit sets (section 6.1) and on the shortcut sets (section 6.2).

Passed on the cluster: the `edit_paper.py` self-test, and the dry run of the sharpness arm with the real v3 weights.

Not checked yet:

- The outputs of jobs A, B, C2, C3, D and E.
- Whether some DR4 edits draw laser scars. In eye 29678_right the DR4 edit adds pale round patches near the edge
  (`fig_decoder_edits.png`). Laser scars would be a sign of treatment, not of disease. This is one eye and a
  non-clinical reading at 256 px, so it is a question for a clinician.
- The real v3 weights on the laptop.
