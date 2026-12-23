"""Extra FID views of the counterfactual run (same clean-fid features as score_fid.py).

1. do-nothing baseline: the 2000 unedited sources vs the pool
2. n-matched DR3/DR4: subsample every set to the real floor's n (780 / 624), 10 draws
3. 5x5 cells (source grade -> target grade), n=400 each, next to real n=400 of the target grade
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from cleanfid import fid
from cleanfid.inception_torchscript import InceptionV3W

P = sys.argv[1]                                   # OrdinalDiffusionModels root
os.chdir(P)
F = "out/fid_fair/feats"
dev = torch.device("cuda")
net = InceptionV3W(os.path.expanduser("~/.cache/cleanfid"), download=False, resize_inside=False).to(dev).eval()


def feats(key, files):
    p = f"{F}/{key}.npy"
    if os.path.exists(p):
        return np.load(p)
    f = fid.get_files_features(files, model=lambda x: net(x), batch_size=128, num_workers=0, device=dev,
                               mode="clean", description=f"{key} ")
    np.save(p, f)
    return f


def lst(d):
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(".png")]


def fd(a, b_stats):
    return float(fid.frechet_distance(np.mean(a, 0), np.cov(a, rowvar=False), *b_stats))


pool = np.load(f"{F}/real_pool.npy")
PS = (np.mean(pool, 0), np.cov(pool, rowvar=False))
src = pd.read_csv("out/fid_fair/cf_v3_heun0.8/sources.csv")
meta = pd.read_csv("dataset/processed_images_metadata.csv").set_index("image_name")
names = list(src.image_name)
f_src = feats("cf_sources", ["dataset/processed_images/" + meta.at[n, "image_path"] for n in names])
f_cf = {t: feats(f"cf_v3_heun0.8_{t}", [f"out/fid_fair/cf_v3_heun0.8/{t}/{n}.png" for n in names]) for t in range(5)}
f_real = {g: feats(f"real_by_grade_{g}", lst(f"out/fid_fair/real_by_grade/{g}")) for g in range(5)}
f_ours = {g: feats(f"ours_v3_{g}", lst(f"out/fid_fair/ours_v3/{g}")) for g in range(5)}
f_pap = {g: feats(f"paper_{g}", lst(f"out/fid_fair/paper_equistruct_gw4.0/{g}")) for g in range(5)}

print("\n## 1. do-nothing baseline (unedited sources, 400 per grade, n=2000) vs pool")
print(f"FID {fd(f_src, PS):.1f}   | edits to DR0..DR4: " + " / ".join(f"{fd(f_cf[t], PS):.1f}" for t in range(5)))

print("\n## 2. n-matched to the real floor (mean of 10 random subsets)")
rng = np.random.default_rng(0)
print("| set | " + " | ".join(f"DR{g} (n={len(f_real[g])})" for g in range(5)) + " |")
print("|---|" + "---|" * 5)
for name, fs in [("real", f_real), ("edits (ours, Heun 0.8)", f_cf), ("ours noise-start", f_ours), ("paper noise-start", f_pap)]:
    cells = []
    for g in range(5):
        n = len(f_real[g])
        if name == "real":
            cells.append(f"{fd(fs[g], PS):.1f}")
        else:
            v = [fd(fs[g][rng.choice(len(fs[g]), n, replace=False)], PS) for _ in range(10)]
            cells.append(f"{np.mean(v):.1f} ± {np.std(v):.1f}")
    print(f"| {name} | " + " | ".join(cells) + " |")

print("\n## 3. cells: FID of 400 edits (source grade -> target grade) vs pool; last row = 400 real eyes of that grade")
gi = {g: np.flatnonzero(src.grade.values == g) for g in range(5)}
print("| source \\ target | " + " | ".join(f"DR{t}" for t in range(5)) + " |")
print("|---|" + "---|" * 5)
for g in range(5):
    print(f"| DR{g} | " + " | ".join(f"{fd(f_cf[t][gi[g]], PS):.1f}" for t in range(5)) + " |")
print("| real (the 400 sources of that grade) | " + " | ".join(f"{fd(f_src[gi[t]], PS):.1f}" for t in range(5)) + " |")
