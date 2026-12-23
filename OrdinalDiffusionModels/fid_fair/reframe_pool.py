r"""Re-frame our real FID sets to look like the paper's preprocessing, to measure how
much of the paper model's FID against OUR pool is just a framing/colour mismatch.

What the paper model's 10k generations show (measured, fid_fair 2026-12-10):
  * fundus touches the left/right edges in both datasets, centred -- same as ours
  * a share of their images have ~20 px black bands top and bottom (EyePACS camera
    circle cut flat, padded to square); the share depends on grade:
        DR0 57%  DR1 44%  DR2 22%  DR3 7%  DR4 2%      (ours: ~0%)
  * their training-data channel mean (hard-coded in their repo) is
        [0.3704, 0.2282, 0.1392]; ours is bluer/greyer

  --mode bands         black out 20 px top+bottom with the paper's per-grade probability
  --mode bands_colour  same, then one global per-channel gain so the pool's mean
                       matches their training mean (gain fitted on the pool, reused
                       for the per-grade floor sets)

    python fid_fair/reframe_pool.py --mode bands
    python fid_fair/reframe_pool.py --mode bands_colour

Reads  out/fid_fair/real_pool, real_by_grade/{g}, real_sets.csv
Writes out/fid_fair/reframe_<mode>/real_pool, real_by_grade/{g}
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image

BAND_P = [0.57, 0.44, 0.22, 0.07, 0.02]
BAND_PX = 20
PAPER_MEAN = np.array([0.3704248070716858, 0.2282254546880722, 0.13915641605854034])

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="out/fid_fair")
ap.add_argument("--mode", choices=["bands", "bands_colour"], required=True)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

dst = os.path.join(a.src, f"reframe_{a.mode}")
sets = pd.read_csv(os.path.join(a.src, "real_sets.csv"))
grade_of = dict(zip(sets["image_name"].astype(str).map(lambda s: os.path.splitext(s)[0]), sets["grade"]))
def jobs():
    pool = os.path.join(a.src, "real_pool")
    for f in sorted(os.listdir(pool)):
        yield os.path.join(pool, f), os.path.join(dst, "real_pool", f), grade_of[os.path.splitext(f)[0]]
    for g in range(5):
        d = os.path.join(a.src, "real_by_grade", str(g))
        for f in sorted(os.listdir(d)):
            yield os.path.join(d, f), os.path.join(dst, "real_by_grade", str(g), f), g


todo = list(jobs())
band = np.random.default_rng(a.seed).random(len(todo)) < np.array([BAND_P[g] for _, _, g in todo])


def banded(i):
    x = np.asarray(Image.open(todo[i][0]).convert("RGB"), dtype=np.float32) / 255
    if band[i]:
        x[:BAND_PX] = 0
        x[-BAND_PX:] = 0
    return x


if os.path.isdir(dst) and any(files for _, _, files in os.walk(dst)):
    raise SystemExit(f"{dst} already has files; delete it first to rebuild")
for d in {os.path.dirname(o) for _, o, _ in todo}:
    os.makedirs(d, exist_ok=True)

gain = np.ones(3, dtype=np.float32)
if a.mode == "bands_colour":
    n_pool = sum(1 for _, o, _ in todo if os.sep + "real_pool" + os.sep in o)
    mean = sum(banded(i).mean((0, 1)) for i in range(n_pool)) / n_pool
    gain = (PAPER_MEAN / mean).astype(np.float32)
    print(f"pool mean after bands {np.round(mean, 3)} -> gain {np.round(gain, 3)}")

for i, (_, out, _) in enumerate(todo):
    x = np.clip(banded(i) * gain, 0, 1)
    Image.fromarray((x * 255 + 0.5).astype(np.uint8)).save(out)

print(f"{len(todo)} images -> {dst}  (banded: {band.mean():.2f} overall, "
      f"pool {band[:10000].mean():.2f})")
