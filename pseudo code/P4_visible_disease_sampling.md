# P4 - Train on photos where the disease can be seen

**Finding (tonight, both graders on all 19,165 photos).** Share of photos that look healthy to both graders (E below 0.5):

| DR0 | DR1 | DR2 | DR3 | DR4 |
|---|---|---|---|---|
| 75 % | 51 % | 15 % | 3 % | 4 % |

An editor moves an eye to the *nearest* image that fits the label. For a healthy eye the nearest "DR2" is one of those DR2 photos that look
healthy, so nothing visible is added. Remedy: show the model such photos less often.

## Pseudocode (flag `--vis 1` in `train_rf_shift.py`, function `visible_weight` in `src/ori/visible.py`)

```
e        = robust grader's expected grade of the training photo           # out/bench/grader_train.csv, column E_robust
typical  = [0.28, 0.41, 1.13, 1.90, 2.24]                                 # its mean per real grade
weight   = clip(e / typical[g], 0.15, 1)     for g = 2, 3, 4
weight   = 1                                 for DR1  (hardly visible at 256 pixels anyway)
weight   = 0.15 if e > 0.8 else 1            for DR0  (photos labelled healthy that look diseased)
rescale so that every grade keeps its total weight (the sampler stays grade-balanced)
```

Nothing is removed and no label is changed.

## Runs

- It is switched on in the P1 and P2 commands. The ablation is the same command without `--vis 1`.
- Alone (3 tokens): `ARM=vis EDITS="--mode edit --cfg 3" sbatch --time=01:40:00 hpc/shift_arm.sbatch --vis 1`, compared with `ctrl` from wave 1.

## Watch out

- The robust grader selects the photos, so judge with the plain grader **and** the RETFound probe.
- Write in the paper that "DR2" then means "DR2 with visible signs"; subtle cases still appear, but with as little as 15 % of the normal weight.
- Check the grade mix of generated DR2 eyes: if all of them now look like severe DR2, raise the floor from 0.15 to 0.4.
- P7 is the gentler sister of this plan: it tells the model which photos show the disease instead of hiding the others. Both may be switched on together.
