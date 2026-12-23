r"""Build the real-image sets for the paper-style FID (arXiv 2602.24013, Sec. 4.1).

The paper scores every grade against ONE shared pool of 10,000 real images
"randomly sampled ... from the full dataset". Their dataset is ~79% DR0, ours is
grade-balanced on purpose, so by default the pool is drawn with the PAPER'S class
mix (100,584 / 9,948 / 14,823 / 960 / 829 out of 127,144) instead of ours.

Also writes real_by_grade/<g>/: real images of each grade that are NOT in the pool
(capped at --n_per_grade). Scoring them against the pool gives the FID a perfect
generator would get under this protocol -- the floor to read the model rows against.

    python fid_fair/make_real_pool.py                       # pool 10k + up to 2000/grade
    python fid_fair/make_real_pool.py --pool_size 5000 --mix ours

Output (copies, 256x256 PNG):  out/fid_fair/real_pool/*.png
                               out/fid_fair/real_by_grade/{0..4}/*.png
                               out/fid_fair/real_sets.csv  (which image went where)
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd

PAPER_COUNTS = np.array([100584, 9948, 14823, 960, 829], dtype=float)

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="dataset/processed_images_metadata.csv")
ap.add_argument("--root", default="dataset/processed_images/")
ap.add_argument("--out", default="out/fid_fair")
ap.add_argument("--pool_size", type=int, default=10000)
ap.add_argument("--n_per_grade", type=int, default=2000,
                help="cap for the real_by_grade floor sets; use the same n as the generators")
ap.add_argument("--mix", choices=["paper", "ours"], default="paper",
                help="class mix of the pool: the paper's natural EyePACS mix, or our dataset's")
ap.add_argument("--exclude_patients", type=int, nargs="*", default=[39457, 13],
                help="held-out test patients, never used in either set")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

df = pd.read_csv(a.csv)
df = df[~df["patient_id"].isin(a.exclude_patients)].reset_index(drop=True)
grade = df["diagnosis_image_dr_level"].astype(int)
have = np.bincount(grade, minlength=5)
print("available per grade:", have.tolist())

if a.mix == "paper":
    want = np.floor(PAPER_COUNTS / PAPER_COUNTS.sum() * a.pool_size).astype(int)
    want[0] += a.pool_size - want.sum()                 # rounding remainder -> DR0
else:
    want = np.floor(have / have.sum() * a.pool_size).astype(int)
    want[0] += a.pool_size - want.sum()
if (want > have).any():
    raise SystemExit(f"pool needs {want.tolist()} per grade but only {have.tolist()} exist; "
                     f"lower --pool_size")
print("pool per grade:     ", want.tolist())

rng = np.random.default_rng(a.seed)
rows = []
for g in range(5):
    idx = rng.permutation(np.flatnonzero(grade.values == g))
    pool_idx, rest_idx = idx[:want[g]], idx[want[g]:]
    rows += [(i, "pool", g) for i in pool_idx]
    rows += [(i, f"grade{g}", g) for i in rest_idx[:a.n_per_grade]]
    if len(rest_idx) < a.n_per_grade:
        print(f"  note: grade {g} floor set has only {len(rest_idx)} images (< {a.n_per_grade})")

pool_dir = os.path.join(a.out, "real_pool")
for d in [pool_dir] + [os.path.join(a.out, "real_by_grade", str(g)) for g in range(5)]:
    if os.path.isdir(d) and os.listdir(d):
        raise SystemExit(f"{d} is not empty; delete out/fid_fair/real_* first to rebuild")
    os.makedirs(d, exist_ok=True)

log = []
for i, where, g in rows:
    name = df.at[i, "image_path"]
    src = a.root + name                                   # root_dir is concatenated, as in training
    dst_dir = pool_dir if where == "pool" else os.path.join(a.out, "real_by_grade", str(g))
    shutil.copyfile(src, os.path.join(dst_dir, os.path.basename(name)))
    log.append((df.at[i, "image_name"], g, where))

pd.DataFrame(log, columns=["image_name", "grade", "set"]).to_csv(
    os.path.join(a.out, "real_sets.csv"), index=False)
print(f"pool: {sum(1 for r in rows if r[1] == 'pool')} images -> {pool_dir}")
for g in range(5):
    print(f"real_by_grade/{g}: {sum(1 for r in rows if r[1] == f'grade{g}')} images")
