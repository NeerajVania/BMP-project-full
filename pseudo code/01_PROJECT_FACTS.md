# Project facts (checked in the code on 2026-12-23)

Project root = `C:\Users\WIN\Desktop\BMP-project\OrdinalDiffusionModels` on the laptop, `~/BMP-project/OrdinalDiffusionModels`
on the cluster. All paths below are relative to it. Run everything from there. Login details and the job order are in
`hpc/RUNBOOK_astar.md`.

## 1. The pieces

| piece | what it is | where |
|---|---|---|
| VAE | 256x256x3 image <-> 64x64x4 latent (factor 4). Latent = encoder mean, **no scale factor** | `model_weights/VAE/checkpoints/model.pt`, class `ori.models.autoencoder.VAE(in_channels=3, latent_channels=4, ch_mult=[1,2,4])` |
| detail decoder | same VAE with a better decoder; use it to turn latents into images | `out/vae_dec_detail/vae_ft_ema.pt` (full VAE state dict) |
| v3 | our generator: DiT-L/2 rectified flow, 458.9 M parameters, no structure encoder | cluster only: `model_weights/RF_v3/checkpoints/model.pt` + `hparams.yaml`; the yaml is also on the laptop in `model_weights/RF_v3_hparams_local/` |
| v1 | older generator, same size, on the laptop: good for testing code | `model_weights/RF/checkpoints/model.pt` + `hparams.yaml` (use it with `s=None`) |
| graders | three ResNet-50 from the Berens lab: plain (the judge), robust (may guide), referable yes/no | `Graders()` in `fid_fair/bench_metrics.py`, laptop only |
| probe | RETFound linear probe, the independent referee | cluster only, `fid_fair/probe_bench.py` |

## 2. Formulas (memorise these signs)

```
z_tau = (1 - tau) * z0 + tau * eps          tau = 0 data, tau = 1 noise
target velocity u = eps - z0                loss = mean((v - u)^2), tau uniform in [0, 1]
clean estimate   z0_hat = z_tau - tau * v
time input of the network = tau * 999
guidance (CFG)   v = v_null + w * (v_grade - v_null)
v(c) - v(null) = - tau / (1 - tau) * grad_z log p(c | z_tau)      <- sign and factor for classifier guidance
```

**v3's edit** (used for everything except the target DR2 from DR0 and DR1): Heun solver, 25 steps from tau 0 to 0.8 with the source grade and w = 1 ("inversion"), then
25 steps from 0.8 back to 0 with the target grade and CFG 3. One Heun step = 2 model calls.

## 3. Shapes and calls

```python
x : (B, 3, 256, 256)   normalised with MEAN, STD from ori.acq     z : (B, 4, 64, 64)    labels : (B,) float 0..4
z = vae.encoder(x)[0]                       # returns (mean, logvar); we use the mean
img01 = (vae.decoder(z) * STD + MEAN).clamp(0, 1)
v = model(z_tau, labels, tau * 999, label_mask, s, s_mask)        # DiT: label_mask 1 = grade dropped (null)
v = model(z_tau, labels, tau * 999, label_mask, None, None, acq=..., acq_mask=...)   # DiTAcq: s=None means no structure input
```

- Tokens: 32 x 32 = 1024 patches of width 1024, 24 blocks. Attention = timm `Attention` (`attn.qkv`, `attn.proj`), MLP = timm `Mlp`
  (`mlp.fc1`, `mlp.fc2`).
- The grade is ONE number -> `y_embedder` (2-layer MLP) -> added to the time embedding -> adaLN. Every patch gets the same shift.
- `dit_acq_from_v3(hparams.model, state_dict, use_acq, cumulative_grade)` in `src/ori/models/dit_acq.py` builds v3 or a
  fine-tuned model; new parts start at zero, so the model equals v3 before training.

## 4. Data

- `dataset/processed_images_metadata.csv`: `image_name, diagnosis_image_dr_level, image_path, patient_id, image_side, ...`,
  images in `dataset/processed_images/`. Per grade: 9999 / 2420 / 5202 / 855 / 689.
- v3's split: 17,233 training and 1,932 validation images, by patient, seed 42 (`GroupShuffleSplit`, see `train_rf_acq.py`).
  Validation names: `out/bench/v3_val_split.csv`.
- **Benchmark = the first 200 eyes per grade of `out/fid_fair/cf_sources_v1.csv`** (1000 eyes). The other 1000 rows are free
  for tuning. Never tune on the benchmark. (914 of the 1000 benchmark eyes were in v3's training data; say so in the paper.)
- `out/bench/acq_train.csv`: photo sharpness per image. `out/bench/grader_train.csv` (new): what the plain and robust grader
  say about every image (`E`, `pred`, `E_robust`, `P_ref`).
- **Tuning eyes** = `out/gradeshift/tune_sources.csv` (new): 80 / 80 / 80 / 55 / 41 of v3's validation photos, none from a benchmark patient.
- The training loader mirrors left eyes AND mirrors at random, so the orientation of an eye does not matter for v3.

## 5. File format for edits (keep it, then every scoring script works)

`torch.save({"names": [...N], "grades": LongTensor(N), "z": fp16 (5, N, 4, 64, 64), "acq": (N,), "args": {...}}, "<set>/latents_cfg3.pt")`
- first axis of `z` = target grade 0..4. `out/bench/v3_inversion/latents_cfg3.pt` holds v3's edits (the base of all new sets),
  `out/bench/v3_p1small_w6/latents_cfg3.pt` the best set so far (the same, but 0->2 and 1->2 come from the small P1 network, guidance 6).

## 6. Scoring (laptop, about 8 minutes per set; the GPU must be free)

```
python fid_fair/score_bench.py --decoder out/vae_dec_detail/vae_ft_ema.pt --set NAME=out/bench/NAME/latents_cfg3.pt
python fid_fair/shift_report.py NAME v3          # the shift table and the pass marks (new, in tested_code/)
python fid_fair/spots.py NAME v3                 # lesions that are really NEW, counted without a grader (new, in tested_code/, 1.5 minutes per set)
python fid_fair/score_bench.py --compare NAME v3 # realism, blur, identity with 95 % intervals
python fid_fair/scoreboard.py NAME               # the only FID that may be compared with the paper's (1000 images)
```
Never mix the FID of `score_bench.py` (5000 images) with the one of `scoreboard.py` (1000 images).

## 7. Where we stand (same 1000 eyes)

| set | FID | QWK | accuracy | swing (E at DR4 - E at DR0) |
|---|---|---|---|---|
| **ours new, the best model: v3 + small P1 network for the target DR2** (`v3_p1small_w6`, 2026-12-23) | **11.9** | **0.552** | **0.381** | +2.27 |
| ours before: v3 alone, Heun 0.8, CFG 3, detail decoder | 11.9 | 0.542 | 0.356 | +2.27 |
| real eyes through the VAE only | 10.0 | 0.523 | 0.400 | +1.92 |
| paper's model, from noise | 38.4 | 0.779 | 0.472 | +3.38 |
| our v3 from noise, CFG 4 | 48.1 | 0.641 | 0.391 | +2.99 |
| real eyes | 9.3 | 0.589 | 0.441 | +2.20 |

QWK of our edits already equals real eyes sent through the VAE, so QWK cannot show the problem. **Use the share table:** mean share of the five failing pairs: v3 0.43, new 0.65.

## 8. Cluster: what is waiting there

Wave 1 was submitted on 2026-12-22; its results have not been pulled yet (the laptop was off campus). On the campus network:

```
sacct -X --starttime 2026-12-22 --format=JobID,JobName%20,State,Elapsed        # on the cluster
bash hpc/pull_wave.sh                                                          # on the laptop: pulls and md5-checks, deletes nothing
```
Then follow `hpc/RUNBOOK_astar.md` steps 5 to 7. **Run the probe (step 5) before deleting any latents on the cluster**, and never
delete `out/bench/v3_inversion/latents_cfg3.pt` there: P1 and P6 copy from it.

Limits: 2 running jobs; H200 = 2 tokens per hour, RTX Pro = 1 token per hour; about 75 tokens before wave 1 (`token-balance`);
home quota 25.6 GB and nearly full (`quota -s`, not `df`). Put weights on the node's `/tmp`, bring back only latents.
Speeds: fine-tuning 4.3 steps/s at batch 16 on the H200; 1000 eyes x 5 targets = 35 min on the H200, 45 min on the RTX.
Partitions `h200-fullgpu`, `rtx6000-fullgpu`; environment lines: copy them from `hpc/acq_arm.sbatch`.

## 9. Traps that already cost time

- Windows line endings break `.sh` / `.sbatch` files on the cluster: save them with LF.
- The laptop GPU has 8 GB. Decode at most 8 images at once, otherwise it swaps and runs 6x slower. VAE speed there: 30 encodes/s, 20 decodes/s.
- `bool` flags in `config.py` are broken (`bool("False")` is True); use 0/1 integers.
- Plain KID / FID at DR4 rewards blur, because real DR4 photos are blurrier. Trust `KID_acq`.
- Decoded images are cached in `out/bench/img_<name>`; use a new set name for a new decoder.
- A grader that guides or selects images must not be the judge: guide with the robust one, judge with the plain one and the probe.
