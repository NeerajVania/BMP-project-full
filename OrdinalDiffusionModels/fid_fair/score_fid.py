r"""Paper-style class-wise FID: every grade folder of every set vs ONE shared real pool.

    python fid_fair/score_fid.py --prefetch                     # LOGIN node, once: Inception weights
    python fid_fair/score_fid.py \
        --set real=out/fid_fair/real_by_grade \
        --set ours_v3=out/fid_fair/ours_v3 \
        --set paper_equistruct=$HOME/upstream_ODM/out/fid_fair/paper_equistruct_gw4.0

Each --set is NAME=DIR, where DIR holds subfolders 0..4 of PNGs. Pool features are
computed once and cached (out/fid_fair/feats/). Uses clean-fid's "clean" mode
(Inception-v3 pool3, 2048-d, PIL bicubic resize to 299), the same feature extractor
as our report's FID table.

FID depends on the sample size, so the table prints n for every cell: only compare
cells with the same n. The `real` row (real images of that grade vs the same pool) is
the score a perfect generator would get under this protocol.

Writes out/fid_fair/fid_results.csv and prints a Markdown table.
"""
import argparse
import os

import numpy as np
import torch

CACHE = os.path.expanduser("~/.cache/cleanfid")

ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="out/fid_fair/real_pool")
ap.add_argument("--set", action="append", default=[], metavar="NAME=DIR")
ap.add_argument("--out", default="out/fid_fair")
ap.add_argument("--max_n", type=int, default=None,
                help="use at most this many images per cell (first n by file name)")
ap.add_argument("--batch", type=int, default=128)
# clean-fid's resizer is a local closure, which Windows' spawn-based DataLoader workers
# can't pickle; single-process loading still does ~200 img/s on a laptop RTX 4070
ap.add_argument("--workers", type=int, default=0 if os.name == "nt" else 8)
ap.add_argument("--prefetch", action="store_true", help="only download the Inception weights")
a = ap.parse_args()

from cleanfid import fid                                  # noqa: E402
from cleanfid.inception_torchscript import InceptionV3W   # noqa: E402

# clean-fid hard-codes /tmp for its weights on Linux, which is node-local on the
# cluster and has no internet on compute nodes; keep them in ~/.cache instead.
os.makedirs(CACHE, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = InceptionV3W(CACHE, download=True, resize_inside=False).to(dev).eval()
print(f"Inception weights: {CACHE}/inception-2015-12-05.pt", flush=True)
if a.prefetch:
    raise SystemExit(0)


def feats(folder, name):
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    if a.max_n:
        files = files[:a.max_n]
    if len(files) < 2:
        return None
    # own file list: clean-fid's folder glob matches *.png and *.PNG, which double-counts
    # every file on case-insensitive filesystems
    return fid.get_files_features([os.path.join(folder, f) for f in files], model=lambda x: net(x),
                                  batch_size=a.batch, num_workers=a.workers, device=dev,
                                  mode="clean", description=f"{name} ")


def stats(f):
    return np.mean(f, axis=0), np.cov(f, rowvar=False)


feat_dir = os.path.join(a.out, "feats")
os.makedirs(feat_dir, exist_ok=True)
pool_npy = os.path.join(feat_dir, "real_pool.npy")
if os.path.exists(pool_npy):
    fp = np.load(pool_npy)
    print(f"pool features loaded from cache ({len(fp)} images)", flush=True)
else:
    fp = feats(a.pool, "pool")
    np.save(pool_npy, fp)
mu_p, sig_p = stats(fp)
print(f"pool: {len(fp)} images", flush=True)

rows = []
for spec in a.set:
    name, d = spec.split("=", 1)
    for g in range(5):
        sub = os.path.join(d, str(g))
        if not os.path.isdir(sub):
            print(f"  skip {name}/{g}: no folder {sub}")
            continue
        f = feats(sub, f"{name}/{g}")
        if f is None:
            print(f"  skip {name}/{g}: fewer than 2 images")
            continue
        score = float(fid.frechet_distance(*stats(f), mu_p, sig_p))
        rows.append((name, g, len(f), score))
        print(f"  {name:>22s}  DR{g}  n={len(f):5d}  FID {score:7.2f}", flush=True)

csv = os.path.join(a.out, "fid_results.csv")
with open(csv, "w") as fh:
    fh.write("set,grade,n,fid\n")
    for r in rows:
        fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.4f}\n")

names = list(dict.fromkeys(r[0] for r in rows))
print(f"\nClass-wise FID vs one shared pool of {len(fp)} real images (lower is better)\n")
print("| Set | " + " | ".join(f"DR{g}" for g in range(5)) + " |")
print("|---|" + "---|" * 5)
for nm in names:
    cell = {r[1]: f"{r[3]:.1f} (n={r[2]})" for r in rows if r[0] == nm}
    print(f"| {nm} | " + " | ".join(cell.get(g, "-") for g in range(5)) + " |")
print(f"\nsaved {csv}")
