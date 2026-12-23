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

**No plan is final yet.** Only the FID was measured on the cluster. QWK and the graders are still missing, so nobody has picked a best plan.

## Sets so far

| plan | set | eyes | settings | FID |
|---|---|---|---|---|
| P6 detour over DR4 | `via_a_tune` | 240 tuning | CFG 3 both ways | - |
| P6 detour over DR4 | `via_b_tune` | 240 tuning | CFG 3 up, CFG 4 back down | - |
| P6 detour over DR4 | `via_c_tune` | 240 tuning | CFG 3 both ways, noise level 0.6 on the way back down | - |

## FID of the known sets, measured the same way

Recipe of `scoreboard.py`: 1000 images, 10 draws, detail decoder, 10k real pool. A dash above means that a tuning set has too few eyes for an FID.

| set | FID | known value |
|---|---|---|
| real eyes | 9.34 | 9.3 |
| `v3` | 11.86 +- 0.31 | 11.9 |
| `v3_p1small_w6` | 11.89 +- 0.28 | 11.9 |
| `ctrl` | 11.79 +- 0.30 | new |
