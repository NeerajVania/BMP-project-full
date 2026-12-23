r"""LOOK at the edits before believing a grader. Numbers can be fooled: an "improvement" of DR0->DR2 from 0.16 to 0.60 turned out to be mainly
dust specks and light reflexes that the edit had made stronger. This script draws one row per eye:

    source | set 1 | set 2 | ...   and the same again zoomed in where the LAST set has its strongest new spot.

    python fid_fair/look.py --target 2 --source 0 out/bench/v3_inversion/latents_cfg3.pt out/bench/pair/latents_cfg1.5.pt
    -> out/bench/look_0to2.png    (--n 6 eyes, --seed 1 for other eyes, --out <file.png>)

Questions to answer: Are there NEW small red dots, haemorrhages, yellow exudates, white cotton-wool spots, on places that were clean? Or are marks that
the photo already had only darker / brighter? Is it still the same eye (vessels, disc)? Does anything look like noise or a painted pattern?
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from encode_latents import CSV, DEV, IMG, load_vae, read      # noqa: E402
from ori.acq import MEAN, STD                                 # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("latents", nargs="+")
ap.add_argument("--source", type=int, default=0)
ap.add_argument("--target", type=int, default=2)
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--decoder", default="out/vae_dec_detail/vae_ft_ema.pt")
ap.add_argument("--out", default=None)
a = ap.parse_args()
sets = [torch.load(p, map_location="cpu", weights_only=False) for p in a.latents]
have = [{n: i for i, n in enumerate(d["names"]) if int(d["grades"][i]) == a.source and d["z"][a.target, i].abs().sum() > 0} for d in sets]
names = sorted(set.intersection(*(set(h) for h in have)))
names = [names[i] for i in np.random.default_rng(a.seed).permutation(len(names))[:a.n]]
assert names, "no eye of this source grade is in all sets"
meta, dec = pd.read_csv(CSV).set_index("image_name"), load_vae(a.decoder).decoder
M, S = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
with torch.no_grad():
    cols = [torch.stack([read(IMG + meta.image_path[n]) for n in names])]
    cols += [torch.cat([(dec(q.to(DEV).float()).cpu() * S + M).clamp(0, 1) for q in d["z"][a.target, [h[n] for n in names]].split(8)]) for d, h in zip(sets, have)]
spots = lambda x: F.avg_pool2d(x, 3, 1, 1) - F.avg_pool2d(x, 13, 1, 6)                     # detail at the size of a lesion
rows = []
for k in range(len(names)):
    v = [c[k] for c in cols]
    m = F.avg_pool2d((spots(v[-1][None]) - spots(v[0][None])).abs().mean(1, keepdim=True), 5, 1, 2)[0, 0]
    eye = F.avg_pool2d((v[0].mean(0, keepdim=True)[None] > .06).float(), 41, 1, 20)[0, 0] > .999                       # not on the rim
    y, x = (int(q) for q in np.unravel_index(int((m * eye).argmax()), m.shape))
    y, x = min(max(y, 36), 220), min(max(x, 36), 220)
    rows += v + [F.interpolate(q[None, :, y - 36:y + 36, x - 36:x + 36], 256, mode="bicubic").clamp(0, 1)[0] for q in v]
out = a.out or f"out/bench/look_{a.source}to{a.target}.png"
save_image(torch.stack(rows), out, nrow=2 * len(cols), padding=3)
print(f"[look] {out}: rows = eyes {names}; columns = source | " + " | ".join(a.latents) + " | then the same zoomed")
