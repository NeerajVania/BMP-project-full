# P5 - Add-ons (only if P1 to P4 miss a pass mark)

P5a is already part of the P1 recipe; the others are extras. Each one is a flag of `train_rf_shift.py` that can be added to the P1 or P2 command. Add **one at a time**, always against the same run without it.
All flags ran without errors on a tiny model; none has been tested on the real model yet.

## P5a - Lesion-weighted loss (`--lesion_w 1.0`, needs `--pairs`)

Lesions cover few pixels and hardly count in the loss. The pair file of P1 stores a map of where the disease was. It is NOT photo minus healthier version:
that difference is mostly v3's own small drift on vessels and rim (seen in the pictures on 2026-12-23). Both images of the map went through v3:
```
map = blur3x3( mean over channels | v3's edit to the own grade  -  v3's edit to the lower grade | ) / its mean        # made by make_pairs.py
w = 1 + lambda * clip( map - 1, 0, 8 );   w = w / mean(w)          # only for "add the disease" pairs
loss = mean( w * (v - u)^2 )
```
Use it when edited eyes gain too few small lesions. Stop when lesions look like salt and pepper. Values to try: 0.5, 1, 2.

## P5b - The true grade must win against its neighbour (`--adj_w 0.1`)

```
g'  = g + 1 or g - 1 (random, inside 0..4)
e   = mean (model(z_tau, g)  - u)^2 ;    e' = mean (model(z_tau, g') - u)^2          # same noise, same tau
loss = e + adj_w * max(0, e * (1 + 0.005) - e') / e
```
The limit (hinge) matters: without it the model learns to be bad at wrong grades instead of good at the right one. Costs twice the training time.
Watch the `[diag]` line: the neighbour gap must rise while the normal validation loss stays within 0.5 %.
Known work: MCLR (arXiv 2603.22364), Takezaki & Uchida (arXiv 2403.00452).

## P5c - Grader loss on the clean estimate (`--grader_w 0.05`, needs `latent_grader.pt` from P3)

```
z0_hat = z_tau - tau * v           for 0.1 < tau < 0.7
loss   = (v - u)^2 + grader_w * (1 - tau) * ordinal_cross_entropy( latent_grader(z0_hat, 0.05), g )
```
The strongest push and the easiest to fool: the model can learn patterns that only this grader likes. Allowed only together with
P1 (real targets hold it back), weight at most 0.1, and only if the RETFound probe confirms the gain. Last resort.

## P5d - Fix DR4 -> DR3 (share only 0.35)

Not a new model: DR4 eyes keep too much. Try CFG 2 for this one pair (CFG 2 / 3 / 4 gave 0.39 / 0.07 / -0.24 with the old decoder). If a per-pair
CFG is used, fix the table once on the tuning eyes and print it in the paper: CFG 2 for 4 -> 3, the default for all others.
