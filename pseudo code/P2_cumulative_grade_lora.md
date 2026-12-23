# P2 - Cumulative grade LoRA: change how the grade enters the network

**Idea.** Today the grade is one number that shifts every patch of the eye in the same way (DR2 is literally "half of DR4").
Give each grade step its own small set of weights inside every layer, and let grade g switch on steps 1..g:

```
y = W x + sum over k <= g of  B_k A_k x          x = features of one patch, A_k, B_k = small matrices (rank 8)
DR0 and the null label: no step on -> exactly v3
DR1: step 1      DR2: steps 1+2      DR3: steps 1+2+3      DR4: all four
```

Because the step acts on the patch feature x, it can do something at a vessel and nothing at the disc. DR3 = DR2 plus one more
step, so the order of the grades is built in. Grades stay whole numbers. This is the owner's preferred direction (change the grade conditioning).

Code: `GradeLoRA` and `DiTShift.add_grade_lora` in `tested_code/src/ori/models/dit_shift.py`; flags `--lora`, `--lora_gated`, `--freeze` in
`train_rf_shift.py`. Tested: equals v3 before training; DR0 and null stay equal to v3 after training; grade g uses steps 1..g only.

## Pseudocode

```
load v3; freeze all its weights
for every block, for layer in (attn.qkv, attn.proj, mlp.fc1, mlp.fc2):
    A = randn(4*r, d_in) / sqrt(d_in);  B = zeros(d_out, 4*r)         # r = 8: about 12.6 M new weights in total
forward(z_tau, tau, g, null):
    gate[k] = 1 if (g >= k and not null) else 0        k = 1..4         # one row per image
    in each wrapped layer:  h = A x;  h = h * repeat(gate, r);  y = W x + B h
train as v3: loss (v - u)^2, grade dropped 10 %, balanced sampler, 10,000 steps, batch 16, AdamW lr 2e-4 (new weights only), EMA 0.999
edit as usual: Heun inversion to 0.8 with the source grade, back with the target grade, CFG 3
```

## Runs (H200, about 1 h 25 min and 3 tokens each)

Do step 0 of `P1_reverse_pairs.md` (install, upload) first.

```
# the idea
KEEP=1 TUNE=1 ARM=lora EDITS="--mode edit --cfg 3" sbatch --time=01:40:00 hpc/shift_arm.sbatch --lora 8 --freeze 1 --vis 1
# the control: same size, same training, but the steps do not know the grade
TUNE=1 ARM=lora_ctrl EDITS="--mode edit --cfg 3" sbatch --time=01:40:00 hpc/shift_arm.sbatch --lora 8 --freeze 1 --vis 1 --lora_gated 0
```
Only if `lora` beats `lora_ctrl`: combine it with the pairs, `--pairs out/bench/pairs_v3_cfg4.pt --lora 8 --vis 1` (without `--freeze`).

## Checks

1. In the log, `[diag] ... neighbour grade is worse by a/b/c/d/e %` must be higher after training than before, above all for DR2 and DR3.
   This number says how much the network uses the grade. If it does not move, the conditioning was not the bottleneck: stop here.
2. Then the usual scoring: `shift_report.py lora lora_ctrl` and `shift_report.py lora v3`. Pass marks as in P1.

## Why it may fail (say this in the paper)

- The one-number grade may not be the bottleneck: in the paper by the authors of the base model, one-hot grades did worse than the single number.
- The null label is still the average of all grades, so CFG may still push DR2 the wrong way. If DR2 is good at CFG 1 and bad at CFG 3, that is the
  reason: use CFG 1.5-2, or add P3.

## If there is time: which layers matter

`add_grade_lora(rank, layers=("attn.qkv",))` against all four layers. Attention only = the grade changes where the network looks; MLP only = what it draws.

Closest published work: cumulative grade *vectors* added to the embedding (Kurt, Caglar, Temizel 2025, PMC12563237, ulcerative colitis). New here:
the steps are weights in every layer, act per patch, and are used to edit real eyes.
