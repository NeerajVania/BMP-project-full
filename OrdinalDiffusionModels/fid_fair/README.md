# Paper-style FID (fair comparison with arXiv 2602.24013)

The report's FID table scores 5 counterfactuals per cell against 350 real images,
so its numbers (100-155) cannot be compared with the paper's Table 1 (11-63). The
paper's protocol is:

* 10,000 images per DR grade, generated **from pure noise** (new random eyes)
* scored against **one shared pool** of 10,000 real images drawn at random from the
  full dataset
* Inception FID (the implementation isn't named; we use clean-fid, as in the report)

These scripts run that protocol on **both** models, so the numbers are like for like.

| Script | Runs in | Does |
|---|---|---|
| `make_real_pool.py` | this repo, login node | 10k real pool (paper's class mix) + real images per grade (floor) |
| `gen_ours.py` | this repo | v3 rectified flow, noise start, 50 Euler steps, CFG 4 |
| `gen_paper.py` | `~/upstream_ODM` | paper's `equistruct` weights, their released DDIM sampler |
| `score_fid.py` | this repo | FID of every set and grade vs the shared pool |

## Run order (on the cluster)

```bash
cd ~/BMP-project/OrdinalDiffusionModels
conda activate ~/envs/ori

# 1. login node, once
python fid_fair/make_real_pool.py              # -> out/fid_fair/real_pool, real_by_grade
python fid_fair/score_fid.py --prefetch        # Inception weights -> ~/.cache/cleanfid

# 2. generate (each is a 5-task array, one task per grade; resubmit to resume)
sbatch hpc/fid_gen_ours.sbatch 2000
sbatch hpc/fid_gen_paper.sbatch 2000           # their code exactly (guidance ramps 4 -> 0.5)
sbatch hpc/fid_gen_paper.sbatch 2000 --fixed_w # guidance fixed at 4, as the paper text says

# optional sanity check that gen_paper's DDIM copy equals their code (prints 0):
#   cd ~/upstream_ODM && python ~/BMP-project/OrdinalDiffusionModels/fid_fair/gen_paper.py --check

# 3. score whatever has finished (can be re-run any time)
sbatch hpc/fid_score.sbatch                    # table at the end of fidscore-<job>.out
```

Use 10000 instead of 2000 to match the paper's sample size exactly. FID shrinks as n
grows, so only compare rows generated with the same n. The paper model's DDIM uses
100 steps against our 50, so expect it to take about twice as long per grade.

## Reading the result

* `real`: real images of that grade vs the pool, i.e. what a perfect generator scores.
  DR3/DR4 are never 0: the pool is ~98% DR0-DR2, as in the paper.
* `ours_v3` vs `paper_equistruct_gw4.0*`: the two models under the same protocol.
* This measures **random generation**, not counterfactual editing. The paper's
  release has no editing code, so counterfactual quality stays measured by PSNR /
  structure / QWK.
* Known differences that remain: their model was trained on 127k images that may
  include the pool images (as ours does), and their VAE and preprocessing (centre
  crop) differ from ours (threshold crop).
