# Results of plans P1-P7, for grading on the main laptop

One folder per plan and set: `results/<plan>/<set>/`

| file | what it is |
|---|---|
| `latents_cfg*.pt` | the edited eyes, same format as every other set of the project |
| `latents_cfg*.pt.part_*` | the same in pieces, when it is larger than 95 MB |
| `md5.txt` | md5 of the whole `.pt` file |
| `gen_args.json` | every setting the edits were made with |

Put the pieces back together and check them (Git Bash, inside the set's folder; the example is a file made with CFG 3):

    cat latents_cfg3.pt.part_* > latents_cfg3.pt
    md5sum -c md5.txt

Sets ending in `_tune` hold the tuning eyes (`quick_shift.py`), the others the 1000 benchmark eyes (`score_bench.py`).

**No plan is final yet.** The cluster can only measure FID, likeness and new spots. QWK and the graders are still missing.

## Results so far

- FID: recipe of `scoreboard.py` (1000 images, 10 draws, detail decoder, 10k real pool). Tuning sets have too few eyes for it.
- New spots per eye (`spots.py`, no grader): the goal is about 2.2 for DR2 and 7.6 for DR3. The two numbers are for DR0 / DR1 eyes.
- PSNR: likeness to the photo for DR0->DR2.

| plan | folder | eyes | settings | FID | new spots, target DR2 | new spots, target DR3 | PSNR 0->2 |
|---|---|---|---|---|---|---|---|
| P6 detour over DR4 | `P6/via_a_tune` | 240 tuning | CFG 3 both ways | - | - | - | - |
| P6 detour over DR4 | `P6/via_b_tune` | 240 tuning | CFG 3 up, CFG 4 back down | - | - | - | - |
| P6 detour over DR4 | `P6/via_c_tune` | 240 tuning | CFG 3 both ways, noise level 0.6 on the way back down | - | - | - | - |
| P7 visible flag | `P7/flag` | 1000 benchmark | CFG 3, flag on | 12.53 +- 0.30 | 0.7 / 0.3 | 4.2 / 3.0 | 40.5 |
| P7 visible flag | `P7/flag_e1_tune` | 240 tuning | CFG 3, flag on | - | 0.4 / 0.3 | 3.1 / 3.0 | 41.2 |
| P7 visible flag | `P7/flag_e2_tune` | 240 tuning | CFG 3, flag off: the control | - | 0.3 / 0.3 | 2.8 / 2.6 | 41.3 |

## Still running

| plan | folder | eyes | settings |
|---|---|---|---|
| P1 with P4 and P5a | `P1/pair` | 1000 benchmark | from noise, CFG 4 |
| P1 with P4 and P5a | `P1/pair_e1_tune` | 240 tuning | from the inverted eye, CFG 2 |
| P1 with P4 and P5a | `P1/pair_e2_tune` | 240 tuning | from the inverted eye, CFG 4 |
| P1 with P4 and P5a | `P1/pair_e3_tune` | 240 tuning | from noise, CFG 2.5 |
| P1 with P4 and P5a | `P1/pair_e4_tune` | 240 tuning | from noise, CFG 4 |
| P1 with P4 and P5a | `P1/pair_e5_tune` | 240 tuning | from noise, CFG 6 |
| P1 with P4 and P5a | `P1/pair_e6_tune` | 240 tuning | as e4, but asked for the eye's own grade (0->0, 1->1): the control |
| P2 grade LoRA | `P2/lora` | 1000 benchmark | CFG 3 |
| P2 grade LoRA | `P2/lora_e1_tune` | 240 tuning | CFG 3 |
| P2 control, steps do not know the grade | `P2/lora_ctrl` | 1000 benchmark | CFG 3 |
| P2 control, steps do not know the grade | `P2/lora_ctrl_e1_tune` | 240 tuning | CFG 3 |
| P3 ordinal guidance | `P3/ord` | 1000 benchmark | CFG 3, scale 3 |
| P3 ordinal guidance | `P3/ord_e1_tune` | 240 tuning | CFG 3, scale 0 (must equal v3) |
| P3 ordinal guidance | `P3/ord_e2_tune` | 240 tuning | CFG 3, scale 1 |
| P3 ordinal guidance | `P3/ord_e3_tune` | 240 tuning | CFG 3, scale 3 |
| P3 ordinal guidance | `P3/ord_e4_tune` | 240 tuning | CFG 1.5, scale 3 |
| P3 ordinal guidance | `P3/ord_e5_tune` | 240 tuning | CFG 1.5, scale 6 |
| P4 visible disease, alone | `P4/vis` | 1000 benchmark | CFG 3 |
| P4 visible disease, alone | `P4/vis_e1_tune` | 240 tuning | CFG 3 |
| P5b neighbour-grade loss on P1 | `P5/pair_adj` | 1000 benchmark | from noise, CFG 4 |
| P5b neighbour-grade loss on P1 | `P5/pair_adj_e1_tune` | 240 tuning | from noise, CFG 4 |
| P5d CFG 2 for DR4 -> DR3 only | `P5/p5d_43cfg2` | 1000 benchmark | v3's edits, only 4->3 is new |
| P6 detour over DR4 | `P6/via` | 1000 benchmark | CFG 3, noise level 0.6 on the way back down, only 0->2 and 1->2, the rest is v3's |

## Known sets, measured the same way

| set | FID | known FID | new spots, target DR2 | new spots, target DR3 | PSNR 0->2 |
|---|---|---|---|---|---|
| real eyes | 9.34 | 9.3 | - | - | - |
| `v3` | 11.86 +- 0.31 | 11.9 | 0.2 / 0.1 | 2.2 / 1.6 | 40.9 |
| `v3_p1small_w6` | 11.89 +- 0.28 | 11.9 | 8.7 / 9.8 | 2.2 / 1.6 | 34.8 |
| `ctrl` | 11.79 +- 0.30 | new | 0.2 / 0.1 | 2.8 / 1.6 | 40.9 |

## Notes

- **Settings:** each benchmark set uses the plan's own written default, because the tuning eyes cannot be graded on the cluster. The weights
  stay on the cluster for now, so another setting can still be run if the tuning scores favour it.
- **P6** was graded on the tuning eyes (2026-12-24): `via_c` wins for the target DR2, and the target DR3 fails because it still looks like DR4.
  The benchmark set therefore uses the settings of `via_c` for DR2 only.
- **P1 and P5b, a small change to the plan's data:** the forward rows of the pairs file were made like `via_a`, which missed the marks for DR2.
  DR3 forward rows are not used. DR2 forward rows are used only if they add at least 1.0 new spot per eye, checked before training.
- **P7 log:** the neighbour grade explains the validation photos worse by +0.02/+0.08/+0.15/+0.23/-0.21 % after training
  (before: -0.00/+0.04/+0.09/+0.14/-0.11 %), so the model uses the grade a little more than v3 does.
