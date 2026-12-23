"""Sanity check for the benchmark: a deliberately confounded 'shortcut' edit set.

Takes an existing edit set (<src>/<target>/<image>.png) and blurs each target's edits by sigma_t px, inside the
field of view only (blur(img*m)/blur(m)), so the black border and the FOV rim stay as in a real out-of-focus
photo. A metric that rewards the dataset's grade-blur confound scores such a set as MORE realistic.

    python fid_fair/blur_shortcut.py --sig 0,0,0,0,0.5 --out out/bench/img_blur4_s0.5
    python fid_fair/score_bench.py --set blur4_s0.5=out/bench/img_blur4_s0.5
    python fid_fair/score_bench.py --compare blur4_s0.5 v3_cfg3_ftdec

sigma 0.5 px at DR4 adds about the real DR4 - DR0 sharpness gap (-0.7 SD of the patch score).
"""
import argparse, math, os
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="out/fid_fair/cf_v3_heun0.8_cfg3_vaeft")
ap.add_argument("--out", default="out/bench/img_blurcheat")
ap.add_argument("--k", type=float, default=0.25)
ap.add_argument("--sig", default=None, help="per-target sigmas, e.g. 0,0,0,0,0.5 (overrides --k)")
a = ap.parse_args()


def gauss(sig):
    r = max(1, math.ceil(3 * sig)); x = torch.arange(-r, r + 1, dtype=torch.float32)
    g = torch.exp(-x ** 2 / (2 * sig ** 2)); return g / g.sum(), r


for t in range(5):
    os.makedirs(f"{a.out}/{t}", exist_ok=True)
    fs = sorted(os.listdir(f"{a.src}/{t}")); sig = float(a.sig.split(",")[t]) if a.sig else a.k * t
    for f in fs:
        x = torch.from_numpy(np.asarray(Image.open(f"{a.src}/{t}/{f}").convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)
        if sig > 0:
            m = (x.max(0, keepdim=True).values > 10 / 255).float()
            g, r = gauss(sig)
            def blur(v):
                v = F.conv2d(F.pad(v[None], (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1).repeat(v.shape[0], 1, 1, 1), groups=v.shape[0])
                return F.conv2d(F.pad(v, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1).repeat(v.shape[1], 1, 1, 1), groups=v.shape[1])[0]
            y = blur(x * m) / blur(m).clamp_min(1e-3)
            x = torch.where(m > 0, y, x)
        Image.fromarray((x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(f"{a.out}/{t}/{f}")
    print(f"target {t}: sigma {sig:.2f} px, {len(fs)} images", flush=True)
