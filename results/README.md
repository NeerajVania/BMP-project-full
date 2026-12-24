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

**No plan is final yet.** The cluster can only measure FID, likeness and new spots. QWK and the graders come from the main laptop, see the grades below.

## Results so far

- FID: recipe of `scoreboard.py` (1000 images, 10 draws, detail decoder, 10k real pool). Tuning sets have too few eyes for it.
- New spots per eye (`spots.py`, no grader): the goal is about 2.2 for DR2 and 7.6 for DR3. The two numbers are for DR0 / DR1 eyes.
- PSNR: likeness to the photo for DR0->DR2.

| plan | folder | eyes | settings | FID | new spots, target DR2 | new spots, target DR3 | PSNR 0->2 |
|---|---|---|---|---|---|---|---|
| P1 with P4 and P5a | `P1/pair` | 1000 benchmark | from noise, CFG 4 | 12.90 +- 0.26 | 4.5 / 5.1 | 19.5 / 19.7 | 37.8 |
| P1 with P4 and P5a | `P1/pair_e1_tune` | 240 tuning | from the inverted eye, CFG 2 | - | 0.1 / 0.0 | 0.2 / 0.1 | 41.8 |
| P1 with P4 and P5a | `P1/pair_e2_tune` | 240 tuning | from the inverted eye, CFG 4 | - | 0.1 / 0.0 | 1.0 / 0.4 | 41.8 |
| P1 with P4 and P5a | `P1/pair_e3_tune` | 240 tuning | from noise, CFG 2.5 | - | 5.4 / 5.4 | 14.3 / 13.3 | 38.0 |
| P1 with P4 and P5a | `P1/pair_e4_tune` | 240 tuning | from noise, CFG 4 | - | 5.3 / 5.2 | 23.4 / 20.4 | 38.0 |
| P1 with P4 and P5a | `P1/pair_e5_tune` | 240 tuning | from noise, CFG 6 | - | 5.3 / 5.1 | 37.1 / 33.0 | 38.1 |
| P1 with P4 and P5a | `P1/pair_e6_tune` | 240 tuning | as e4, but asked for the eye's own grade (0->0, 1->1): the control | - | - / - | - / - | - |
| P2 grade LoRA | `P2/lora` | 1000 benchmark | CFG 3 | 14.63 +- 0.22 | 23.0 / 6.6 | 40.7 / 20.0 | 31.4 |
| P2 grade LoRA | `P2/lora_e1_tune` | 240 tuning | CFG 3 | - | 20.9 / 6.8 | 35.8 / 19.8 | 31.3 |
| P4 visible disease, alone | `P4/vis` | 1000 benchmark | CFG 3 | 11.94 +- 0.31 | 0.4 / 0.1 | 3.9 / 2.2 | 40.8 |
| P4 visible disease, alone | `P4/vis_e1_tune` | 240 tuning | CFG 3 | - | 0.1 / 0.1 | 2.6 / 2.0 | 41.4 |
| P5b neighbour-grade loss on P1 | `P5/pair_adj` | 1000 benchmark | from noise, CFG 4 | 11.53 +- 0.30 | 4.8 / 4.8 | 8.0 / 7.0 | 37.6 |
| P5b neighbour-grade loss on P1 | `P5/pair_adj_e1_tune` | 240 tuning | from noise, CFG 4 | - | 5.2 / 4.8 | 9.2 / 6.9 | 38.0 |
| P5d CFG 2 for DR4 -> DR3 only | `P5/p5d_43cfg2` | 1000 benchmark | v3's edits, only 4->3 is new | 11.81 +- 0.31 | 0.2 / 0.1 | 2.2 / 1.5 | 41.0 |
| P6 detour over DR4 | `P6/via` | 1000 benchmark | CFG 3, noise level 0.6 on the way back down, only 0->2 and 1->2, the rest is v3's | 12.36 +- 0.29 | 6.3 / 4.9 | 2.2 / 1.5 | 37.3 |
| P6 detour over DR4 | `P6/via_a_tune` | 240 tuning | CFG 3 both ways | - | 0.8 / 0.6 | 8.1 / 5.6 | 39.4 |
| P6 detour over DR4 | `P6/via_b_tune` | 240 tuning | CFG 3 up, CFG 4 back down | - | 0.6 / 0.4 | 10.4 / 7.8 | 39.6 |
| P6 detour over DR4 | `P6/via_c_tune` | 240 tuning | CFG 3 both ways, noise level 0.6 on the way back down | - | 4.3 / 2.8 | 7.5 / 5.4 | 37.8 |
| P6 detour over DR4, second try | `P6/via2_e1_tune` | 240 tuning | CFG 3 both ways, noise level 0.65 on the way back down, target DR2 only | - | 3.1 / 2.1 | - / - | 38.1 |
| P6 detour over DR4, second try | `P6/via2_e2_tune` | 240 tuning | CFG 3 both ways, noise level 0.70 on the way back down, target DR2 only | - | 1.8 / 1.6 | - / - | 38.5 |
| P6 detour over DR4, second try | `P6/via2_e3_tune` | 240 tuning | CFG 3 both ways, noise level 0.75 on the way back down, target DR2 only | - | 1.0 / 0.9 | - / - | 38.9 |
| P7 visible flag | `P7/flag` | 1000 benchmark | CFG 3, flag on | 12.53 +- 0.30 | 0.7 / 0.3 | 4.2 / 3.0 | 40.5 |
| P7 visible flag | `P7/flag_e1_tune` | 240 tuning | CFG 3, flag on | - | 0.4 / 0.3 | 3.1 / 3.0 | 41.2 |
| P7 visible flag | `P7/flag_e2_tune` | 240 tuning | CFG 3, flag off: the control | - | 0.3 / 0.3 | 2.8 / 2.6 | 41.3 |

## Still running

| plan | folder | eyes | settings |
|---|---|---|---|
| P2 control, steps do not know the grade | `P2/lora_ctrl` | 1000 benchmark | CFG 3 |
| P2 control, steps do not know the grade | `P2/lora_ctrl_e1_tune` | 240 tuning | CFG 3 |
| P3 ordinal guidance | `P3/ord` | 1000 benchmark | CFG 3, scale 3 |
| P3 ordinal guidance | `P3/ord_e1_tune` | 240 tuning | CFG 3, scale 3 |
| P5b, more settings and checks | `P5/pair_adj2_e1_tune` | 240 tuning | from noise, CFG 2.5 |
| P5b, more settings and checks | `P5/pair_adj2_e2_tune` | 240 tuning | from noise, CFG 6 |
| P5b, more settings and checks | `P5/pair_adj2_e3_tune` | 240 tuning | CFG 4, asked for the eye's own grade (0->0, 1->1): the control |

## Known sets, measured the same way

| set | FID | known FID | new spots, target DR2 | new spots, target DR3 | PSNR 0->2 |
|---|---|---|---|---|---|
| real eyes | 9.34 | 9.3 | - | - | - |
| `v3` | 11.86 +- 0.31 | 11.9 | 0.2 / 0.1 | 2.2 / 1.6 | 40.9 |
| `v3_p1small_w6` | 11.89 +- 0.28 | 11.9 | 8.7 / 9.8 | 2.2 / 1.6 | 34.8 |
| `ctrl` | 11.79 +- 0.30 | new | 0.2 / 0.1 | 2.8 / 1.6 | 40.9 |

## Grades from the main laptop

Graded on the main laptop with the Berens graders, 1000 benchmark eyes. Share = part of the real grade gap covered (plain grader).

| set | QWK | accuracy | share 0->2 / 1->2 | share 0->3 / 1->3 / 2->3 | mean of the five | robust E 0->2 / 0->3 | verdict |
|---|---|---|---|---|---|---|---|
| `v3` | 0.542 | 0.356 | 0.19 / 0.04 | 0.65 / 0.56 / 0.71 | 0.43 | 0.47 / 1.43 | the start |
| `v3_p1small_w6` | 0.552 | 0.381 | 0.67 / 0.65 | as v3 | 0.65 | 1.46 / as v3 | best before tonight |
| `P7/flag` | 0.613 | 0.392 | 0.38 / 0.31 | 0.86 / 0.86 / 1.20 | 0.72 | 0.74 / 1.74 | fails: DR0->DR2 share (mark 0.60), new spots for DR2, FID on 5000 edits +0.64 (limit +0.6), KID_acq DR2 +0.50 (limit +0.3), blur gradient |
| `P6/via` | 0.551 | 0.383 | 1.40 / 1.55 | as v3 | 0.97 | 1.90 / as v3 | fails: too strong (limit 1.35), KID_acq DR2 +0.39 (limit +0.3), 6.2 new spots for DR0->DR2 (over 5 is too many) |
| `P5/p5d_43cfg2` | 0.540 | - | as v3 | as v3 | 0.43 | as v3 | works for its one pair: share DR4->DR3 0.35 -> 0.68 [+0.24, +0.44]; still fails the DR2 marks, as v3 does |

- **P7, tuning eyes:** stops by its own rule. Flag on minus flag off is +0.03 for DR0->DR2, the plan needs +0.10. Its gain for DR3 is therefore not explained by the flag.
- **P6, tuning eyes:** `via_c_tune` wins for DR2 (shares 1.03 / 1.20), all three settings fail for DR3. On the benchmark the same setting came out clearly stronger,
  and split: about a quarter of the "DR2" edits stay at DR4, about a quarter do not change.
- **P6, second try:** gentler settings (noise level 0.65, 0.70, 0.75 on the way back down) on the tuning eyes. Rule fixed before grading: new spots 0->2 between 1 and 5,
  share 0->2 at least 0.60, and of those the one with robust E closest to 1.2. If none passes, P6 stops.

## Notes

- **Settings:** each benchmark set uses the plan's own written default, because the tuning eyes cannot be graded on the cluster. The weights
  stay on the cluster for now, so another setting can still be run if the tuning scores favour it.
- **P6** was graded on the tuning eyes (2026-12-24): `via_c` wins for the target DR2, and the target DR3 fails because it still looks like DR4.
  The benchmark set therefore uses the settings of `via_c` for DR2 only.
- **P1 and P5b, a small change to the plan's data: trained without the forward rows (`--p_fwd 0`).** Those rows were made like `via_a`, which missed
  the marks for DR2. Rule, fixed before measuring: DR3 forward rows are never used, DR2 forward rows only if they add at least 1.0 new spot per eye.
  Measured on 300 rows each: DR2 0.97 (just below the mark), DR3 9.42 (like DR4, which has about 10). The DR2 result is close to the limit, so
  P1 with the DR2 rows (`--p_fwd 0.2`) would be a fair extra run.
- **P7 log:** the neighbour grade explains the validation photos worse by +0.02/+0.08/+0.15/+0.23/-0.21 % after training
  (before: -0.00/+0.04/+0.09/+0.14/-0.11 %), so the model uses the grade a little more than v3 does.
- **P1 log:** the neighbour grade explains the validation photos worse by +0.02/+0.08/+0.15/+0.21/-0.16 % after training, about the same as P7.
  From pure noise (e3 to e5) P1 adds disease strongly, from the inverted eye (e1, e2) hardly at all.
- **P3 fails its first check.** After 45 minutes of training the classifier on noisy latents reaches an AUC for DR2+ of 0.605 at tau 0.6 (0.60 to 0.62 at all
  noise levels); the plan needs about 0.70 and says to drop P3 below that. It trained for 168,000 steps and overfits: the 12-minute version had 0.66.
  Only the default setting (CFG 3, scale 3) is still run, at the very end, so that the table is complete.
- **P5b log (P1 with `--adj_w 0.1`):** same data and flags as P1, only the neighbour-grade loss is new. It removes P1's flood of lesions for DR3 and DR4
  (new spots 0->3 8.0 instead of 19.5, 0->4 13.2 instead of 46.6) and has the lowest FID of all sets. For the target DR1 it adds 3.2 new spots to a
  healthy eye, more than v3 (0.1).
- **P4 log (alone, compare with `ctrl`):** the neighbour grade explains the validation photos worse by +0.02/+0.08/+0.14/+0.23/-0.20 % after training.
  It hardly adds anything for DR2 (0.4 new spots per eye, the mark is 1.0) and just misses the mark for DR3 (3.9, the mark is 4.0).
- **P2 log:** the first check of the plan passes: the neighbour grade explains the validation photos worse by +0.22 % for DR2 (before +0.09) and +0.43 %
  for DR3 (before +0.14), so the steps do carry the grade. For DR0 it is -1.61 %: DR0 switches no step on and stays exactly v3, while the other grades
  profit from the extra training.
