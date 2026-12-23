"""CFG 2 / 3 / 4 edits on the SAME 1000 eyes (200 per source grade): FID, grade calibration, PSNR.

Needs: score_cf.py already run on every folder (cf_scores.csv), real_pool features cached.
CFG 4 comes from the 2000-eye run, restricted to the 1000 eyes of cf_sources_v1.csv's subset.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from cleanfid import fid
from cleanfid.inception_torchscript import InceptionV3W

os.chdir(sys.argv[1])
F = "out/fid_fair/feats"
dev = torch.device("cuda")
net = InceptionV3W(os.path.expanduser("~/.cache/cleanfid"), download=False, resize_inside=False).to(dev).eval()
DIRS = {2: "out/fid_fair/cf_v3_heun0.8_cfg2", 3: "out/fid_fair/cf_v3_heun0.8_cfg3", 4: "out/fid_fair/cf_v3_heun0.8"}


def feats(key, files):
    p = f"{F}/{key}.npy"
    if os.path.exists(p):
        return np.load(p)
    f = fid.get_files_features(files, model=lambda x: net(x), batch_size=128, num_workers=0, device=dev,
                               mode="clean", description=f"{key} ")
    np.save(p, f)
    return f


def fd(a, st):
    return float(fid.frechet_distance(np.mean(a, 0), np.cov(a, rowvar=False), *st))


pool = np.load(f"{F}/real_pool.npy")
PS = (np.mean(pool, 0), np.cov(pool, rowvar=False))
all2000 = pd.read_csv("out/fid_fair/cf_v3_heun0.8/sources.csv")
sub = pd.read_csv(f"{DIRS[2]}/sources.csv")
assert sub.equals(pd.read_csv(f"{DIRS[3]}/sources.csv")), "CFG 2 and 3 used different eyes"
pos = {n: i for i, n in enumerate(all2000.image_name)}
idx = np.array([pos[n] for n in sub.image_name])                 # subset rows in the cached 2000
names = list(sub.image_name)

f = {4: {t: np.load(f"{F}/cf_v3_heun0.8_{t}.npy")[idx] for t in range(5)}}
for c in (2, 3):
    f[c] = {t: feats(f"cf_v3_heun0.8_cfg{c}_{t}", [f"{DIRS[c]}/{t}/{n}.png" for n in names]) for t in range(5)}
f_src = np.load(f"{F}/cf_sources.npy")[idx]
gi = {g: np.flatnonzero(sub.grade.values == g) for g in range(5)}

sc = {}
for c, d in DIRS.items():
    s = pd.read_csv(f"{d}/cf_scores.csv")
    sc[c] = s[s.image_name.isin(set(names))]
real = sc[4][sc[4].target == 0].groupby("source")["src_E"].mean()

print(f"\n1000 eyes ({sub.grade.value_counts().sort_index().tolist()} per source grade); "
      f"do-nothing baseline (unedited sources) FID {fd(f_src, PS):.1f}")
print("\n## FID vs the 10k pool (n=1000 per target, lower = more realistic)")
print("| CFG | DR0 | DR1 | DR2 | DR3 | DR4 | mean |")
print("|---|---|---|---|---|---|---|")
for c in (2, 3, 4):
    v = [fd(f[c][t], PS) for t in range(5)]
    print(f"| {c} | " + " | ".join(f"{x:.1f}" for x in v) + f" | {np.mean(v):.1f} |")

print("\n## Same-grade 'edits' (no change asked), n=200 each: FID vs pool")
print("| CFG | DR0 | DR1 | DR2 | DR3 | DR4 |")
print("|---|---|---|---|---|---|")
for c in (2, 3, 4):
    print(f"| {c} | " + " | ".join(f"{fd(f[c][t][gi[t]], PS):.1f}" for t in range(5)) + " |")
print("| real (those 200 eyes unedited) | " + " | ".join(f"{fd(f_src[gi[t]], PS):.1f}" for t in range(5)) + " |")

print("\n## Berens grader: mean expected grade per target (real eyes: "
      + " / ".join(f"{real[g]:.2f}" for g in range(5)) + ")")
print("| CFG | DR0 | DR1 | DR2 | DR3 | DR4 | calib. error | swing (real %+.2f) | bleed | same-grade DR0 / DR4 | PSNR |"
      % (real[4] - real[0]))
print("|---|---|---|---|---|---|---|---|---|---|---|")
for c in (2, 3, 4):
    d = sc[c]
    E = d.groupby("target")["E"].mean()
    bleed = np.mean([np.polyfit(d[d.target == t].source, d[d.target == t].E, 1)[0] for t in range(5)])
    same = d[d.source == d.target].groupby("target")["E"].mean()
    print(f"| {c} | " + " | ".join(f"{E[t]:.2f}" for t in range(5)) +
          f" | {np.mean([abs(E[t] - real[t]) for t in range(5)]):.2f} | {E[4] - E[0]:+.2f} | {bleed:+.2f} | "
          f"{same[0]:.2f} / {same[4]:.2f} | {d.psnr.mean():.1f} |")
