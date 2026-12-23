# Runbook: acquisition-held guidance + paper comparison (prepared 2026-12-22)

**State, 2026-12-23:** steps 0-3 are done. Wave 1 was submitted 2026-12-22 10:12 IST (job IDs in
`out/bench/wave1_jobs.txt` on the cluster); job C is pulled and scored. Next, as soon as the campus network is there:
`bash hpc/pull_wave.sh` (step 6), then step 5, then wave 2.

On 2026-12-22 the user allowed this project's cluster work without asking each time. Commits still need file-by-file
approval, and cluster copies are deleted only after the laptop copy is md5-verified. The laptop must be on campus Wi-Fi or VPN, because ssh to 10.100.71.161 times out from the
phone hotspot. Use only key-based ssh (`ssh -o BatchMode=yes`).

## 0. Check the account (about 1 minute)

```
ssh -o BatchMode=yes s202301060@10.100.71.161
cd ~/BMP-project/OrdinalDiffusionModels
quota -s                     # home quota is 25.6 GB; it was 24.8 GB used on 2026-12-15
token-balance                # it was 75.4 on 2026-12-15; the plan below costs ~20 (wave 1) + ~19 (wave 2)
squeue -u $USER; sinfo -p h200-fullgpu,rtx6000-fullgpu
```

**Checked 2026-12-22 09:40 IST:** 75.52 tokens available, 829 MB free in home (24,771 of 25,600 MB), both GPUs
idle. Each partition has ONE full GPU (gpunode2: 1 H200 + 7 MIG slices; gpunode1: 1 RTX Pro + 4 MIG), so A and B
run one after the other on the H200 (~6 h) while the RTX jobs run in sequence (~7 h): wave 1 takes ~7 h.

**Disk.** Wave 1 writes about 2.2 GB (A 0.82: 2 x 164 MB + 6 x 82 MB; B 0.41; C + C2 + C3 0.41; D 0.35; E 0.18),
and `acq_arm.sbatch` refuses to start with less than 600 MB free. Free space must come first, each with the
user's approval:

- `out/fid_fair/cfdev_*` holds the four guidance-interval sets, about 1.1 GB. They are already on the laptop,
  md5-verified: `rm -r out/fid_fair/cfdev_*`.
- `~/.cache/pip/http-v2` is pip's HTTP download cache, 1.2 GB; pip re-downloads anything it needs:
  `rm -r ~/.cache/pip/http-v2`.
- Together that leaves ~3.1 GB, enough for wave 1. Before wave 2, pull each job's output to the laptop (step 6)
  and delete it on the cluster, also only with approval.

## 1. Upload the new files (from the laptop, Git Bash, in OrdinalDiffusionModels/)

**Done 2026-12-22 09:50 IST**, md5-verified. None of these files existed on the cluster, so nothing was
overwritten. The two `cf_sources_*.csv` already matched. `decoder_for_probe.pt` waits until step 5 to save quota.
`acq_arm.sbatch` had Windows line endings (bash failed at line 82); it was converted to LF and passes
`bash -n` on the cluster. The cluster's Python 3.11 compiles all new scripts, `ori.acq` and `ori.models.dit_acq`
import, and `rf_sampler.py`, `DiT.py`, `autoencoder.py`, `retfound_encoder.py` and `src/ori/data/` match the
laptop. v3 is at `model_weights/RF_v3/checkpoints/model.pt`; the paper's encoder link
`~/upstream_ODM/model_weights/ENC` resolves.

```
scp src/ori/acq.py s202301060@10.100.71.161:BMP-project/OrdinalDiffusionModels/src/ori/
scp src/ori/models/dit_acq.py s202301060@10.100.71.161:BMP-project/OrdinalDiffusionModels/src/ori/models/
scp train_rf_acq.py s202301060@10.100.71.161:BMP-project/OrdinalDiffusionModels/
scp fid_fair/gen_cf_acq.py fid_fair/edit_paper.py fid_fair/probe_bench.py s202301060@10.100.71.161:BMP-project/OrdinalDiffusionModels/fid_fair/
scp hpc/acq_arm.sbatch hpc/paper_edit.sbatch hpc/v3_bench.sbatch hpc/probe_bench.sbatch s202301060@10.100.71.161:BMP-project/OrdinalDiffusionModels/hpc/
scp out/bench/decoder_for_probe.pt s202301060@10.100.71.161:BMP-project/OrdinalDiffusionModels/out/bench/   # detail-calibrated decoder, decoder.* keys only (report section 5); md5 3a70afa4b7fcbb66ec2114d44e7ce5d5
scp out/fid_fair/cf_sources_v1.csv out/fid_fair/cf_sources_dev.csv s202301060@10.100.71.161:BMP-project/OrdinalDiffusionModels/out/fid_fair/   # skip if md5 matches
ssh -o BatchMode=yes s202301060@10.100.71.161 "mkdir -p BMP-project/OrdinalDiffusionModels/out/bench"
scp out/bench/acq_train.csv s202301060@10.100.71.161:BMP-project/OrdinalDiffusionModels/out/bench/   # per-image sharpness, 640 KB (only the ipw arm reads it)
```

Check that the cluster's `src/ori/rf_sampler.py`, `src/ori/models/DiT.py` and `src/ori/data/` match the
laptop with `md5sum` on both sides. `gen_cf_acq.py --verify` compares against `rf_sampler.edit_inversion`.

## 2. Two short checks first (run in parallel)

```
sbatch --array=0 --time=00:15:00 hpc/paper_edit.sbatch selftest                  # RTX, ~0.25 token
DRYRUN=1 ARM=acq sbatch --time=00:25:00 hpc/acq_arm.sbatch --use_acq 1             # H200, ~0.8 token
```

What each check must show:

- **Paper self-test** (`paperedit-*_0.out`):
  - "[selftest] DDIM step vs their Sampler._sample_batch: max|diff|" below 1e-4 (the script stops if not).
  - Inversion round-trip PSNR well above 30 dB.
- **Dry run** (`acq-*.out`):
  - The v3 weights load.
  - "[ft] split v3: 17233 training images".
  - The diagnostic prints for both "with sharpness" and "sharpness dropped".
  - 8 eyes are edited, and `out/bench/acq_dryrun/latents_cfg3.pt` exists.

Afterwards, delete `out/bench/acq_dryrun*`; it is small.

## 3. Wave 1: the main comparison (about 20 tokens: H200 2/h, RTX 1/h)

| job | command | GPU, time | output |
|---|---|---|---|
| A: sharpness arm | `EXTRA="sdedit:1.0:100 inversion:1.0:100 inversion:0.8:100:4" ARM=acq sbatch --time=04:10:00 hpc/acq_arm.sbatch --use_acq 1` | H200, ~3 h 45 | out/bench/acq, acq_none, acq_sdedit1.0[_none], acq_inversion1.0[_none], acq_inversion0.8_cfg4[_none] |
| B: control arm (same fine-tune, no sharpness) | `EXTRA="sdedit:1.0:100 inversion:1.0:100 inversion:0.8:100:4" ARM=ctrl sbatch --time=02:35:00 hpc/acq_arm.sbatch --use_acq 0` | H200, ~2 h 20 | out/bench/ctrl, ctrl_sdedit1.0, ctrl_inversion1.0, ctrl_inversion0.8_cfg4 |
| C: v3 as is (latents for any decoder) | `METHOD=inversion sbatch hpc/v3_bench.sbatch --verify` | RTX, ~45 min | out/bench/v3_inversion |
| C2: v3 stress tests, same eyes | `METHOD=sdedit TAG=v3_sdedit1.0 sbatch --time=00:40:00 hpc/v3_bench.sbatch --tau 1.0 --per_grade 100` and `METHOD=inversion TAG=v3_inversion1.0 sbatch --time=00:40:00 hpc/v3_bench.sbatch --tau 1.0 --per_grade 100` | RTX, ~25 min each | out/bench/v3_sdedit1.0, v3_inversion1.0 |
| C3: v3 at CFG 4, same eyes | `METHOD=inversion TAG=v3_inversion0.8_cfg4 sbatch --time=00:40:00 hpc/v3_bench.sbatch --cfg 4 --per_grade 100` | RTX, ~25 min | out/bench/v3_inversion0.8_cfg4/latents_cfg4.pt |
| D: paper, our edit algorithm | `PROTO=inversion sbatch hpc/paper_edit.sbatch` | RTX, 2 x ~1 h 30 | out/bench/paper_inversion_tau0.8_wc7_ws1.5 |
| E: paper, its own protocol | `PROTO=noise PER_GRADE=100 sbatch hpc/paper_edit.sbatch` | RTX, 2 x ~1 h | out/bench/paper_noise_wc7_ws1.5 |

- Only 2 jobs run at once; the others wait in the queue.
- A and B together answer the key question: is any gain from the sharpness input or just from 10k more steps
  with EMA?
- C gives the baseline the fine-tunes are measured against. B is the fairer baseline.
- **Stress tests at τ 1.0 and at CFG 4** (500 eyes each). The shortcut is strongest where the source
  constrains the least, and it grows with CFG:
  - in τ 0.8 edits it is small: the DR4 − DR0 sharpness gradient is 8 % of the real gap (patch score) and 20 %
    (global score) at CFG 3, and it grows with CFG;
  - from noise, v3 makes it stronger than real.
  - `sdedit:1.0` = new noise plus the source's sharpness. `inversion:1.0` = the strongest edit, where DR4 used to
    collapse into blur.
  - Held guidance should keep sharpness flat across targets. `_none`, `ctrl` and v3 should blur toward DR4.
  - Score them with `--per_grade 100`.

## 4. Wave 2 (optional, after pulling wave 1)

| job | command | why |
|---|---|---|
| rebalance the data instead | `EXTRA="sdedit:1.0:100 inversion:1.0:100" ARM=ipw sbatch --time=02:15:00 hpc/acq_arm.sbatch --use_acq 0 --sharp_balance 1` | the baseline a reviewer will ask for: every grade drawn with the same sharpness mix (inverse-probability weights, cap 5; DR4 keeps 389 effective images of 604) |
| cumulative grade steps | `ARM=cum sbatch --time=01:30:00 hpc/acq_arm.sbatch --use_acq 0 --cumulative 1` | the grade-conditioning idea from 2026-12-13 |
| both | `ARM=both sbatch hpc/acq_arm.sbatch --use_acq 1 --cumulative 1` | interaction |
| factored CFG on arm A's model | `GUIDES="fcfg" ARM=acq_fcfg sbatch --time=01:30:00 hpc/acq_arm.sbatch --use_acq 1` | Xia et al. 2026 baseline. This retrains with the same seed, so the model is the same up to GPU nondeterminism. Cheaper: rerun A with `KEEP=1` and then call gen_cf_acq.py `--guide fcfg` on the kept ema.pt, if the quota allows ~0.9 GB. |
| SDEdit on v3 | `METHOD=sdedit sbatch hpc/v3_bench.sbatch --tau 0.6` | editing-algorithm baseline (Meng et al. 2022) |
| RF-Inversion on v3 | `METHOD=rfinv sbatch hpc/v3_bench.sbatch` | editing-algorithm baseline (Rout et al. 2025) |
| paper SDEdit | `PROTO=sdedit PER_GRADE=100 sbatch hpc/paper_edit.sbatch` | completes the paper's grid |

## 5. Independent referee on the cluster, BEFORE deleting anything (RTX, ~30 min, ~0.5 token)

The RETFound weights live only on the cluster. This probe was not trained by the Berens lab, and no method was
guided by it.

```
sbatch hpc/probe_bench.sbatch --decoder out/bench/decoder_for_probe.pt \
    --set v3=out/bench/v3_inversion/latents_cfg3.pt --set ctrl=out/bench/ctrl/latents_cfg3.pt \
    --set acq=out/bench/acq/latents_cfg3.pt --set acq_none=out/bench/acq_none/latents_cfg3.pt \
    --set paper_inv=out/bench/paper_inversion_tau0.8_wc7_ws1.5
sbatch hpc/probe_bench.sbatch --per_grade 100 --set paper_noise_pg100=out/bench/paper_noise_wc7_ws1.5 \
    --set acq_pg100=out/bench/acq/latents_cfg3.pt --decoder out/bench/decoder_for_probe.pt
```

Then pull `out/bench/probe/` (small CSVs). `score_bench.py --table` shows them next to the Berens graders.

## 6. Pull, verify, free the space

Run this on the laptop (Git Bash). It pulls every set in the cluster's `out/bench` that the laptop does not have yet,
three at a time, and checks every file by md5. Run it again after a dropped connection: verified sets are skipped.
It never deletes anything.

```
bash hpc/pull_wave.sh                  # all sets; or name some: bash hpc/pull_wave.sh acq ctrl
```

Check `sacct` first: a set whose job is still running is pulled half-finished and must be pulled again later (the
script notices the change by itself).

## 7. Score on the laptop (about 8 min per 1000-eye latent set, 4 min per PNG set; the GPU must be free)

Decode our latents with the detail-calibrated decoder (report section 5). The paper's sets are PNG folders and
come with their own decoder.

```
D=out/vae_dec_detail/vae_ft_ema.pt
python fid_fair/score_bench.py --decoder $D --set v3=out/bench/v3_inversion/latents_cfg3.pt \
    --set ctrl=out/bench/ctrl/latents_cfg3.pt --set acq=out/bench/acq/latents_cfg3.pt --set acq_none=out/bench/acq_none/latents_cfg3.pt
python fid_fair/score_bench.py --set paper_inv=out/bench/paper_inversion_tau0.8_wc7_ws1.5
python fid_fair/score_bench.py --per_grade 100 --decoder $D --set paper_noise=out/bench/paper_noise_wc7_ws1.5 --set acq=out/bench/acq/latents_cfg3.pt
# done 2026-12-23: --set v3_p2dec (same edits, phase-2 decoder) and --compare v3 v3_p2dec, see report section 5.1
python fid_fair/score_bench.py --compare acq ctrl             # the main result: paired differences with 95 % intervals
python fid_fair/latent_blur.py out/bench/acq/latents_cfg3.pt out/bench/acq_none/latents_cfg3.pt out/bench/ctrl/latents_cfg3.pt
python fid_fair/decoder_blur.py acq:detail acq_none:detail ctrl:detail   # blur gradient without the decoder's bias
python fid_fair/score_bench.py --table
```

- Blur: compare arms on the paired difference, where the decoder's bias cancels. For absolute values use
  `decoder_blur.py`: with the detail decoder, edits that hold sharpness perfectly read about +0.06 SD raw, not 0.

- Without `--decoder` latents are decoded with the phase-2 decoder `out/vae_decoder_ft/vae_ft_ema.pt`.
- Decoded images are cached in `out/bench/img_<name>` together with a note of the latents and decoder used. A
  second decoder needs another set name; the script stops rather than mix them.
- A `--per_grade 100` run writes its files with a `_pg100` suffix, so `--compare` takes those names, e.g.
  `acq_pg100 paper_noise_pg100`.
