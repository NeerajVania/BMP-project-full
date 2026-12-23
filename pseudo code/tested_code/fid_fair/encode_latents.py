r"""Encode the training photos once (original VAE encoder) so that later steps need no image loading.

    python fid_fair/encode_latents.py --out out/gradeshift/train_latents.pt                 # everything that may be trained on
    python fid_fair/encode_latents.py --out out/gradeshift/train_latents.pt --max_dr0 4000  # laptop: 13k photos, about 7 min

Left out: every eye of the patients of the 1000 benchmark eyes. v3's validation photos are kept but flagged (`val`).
File: {"names", "grades" (N,), "val" (N,) bool, "z" fp16 (F, N, 4, 64, 64)}, F = 1 or 2 (--flips 1 adds the mirrored photos).
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = os.path.abspath(os.environ.get("ODM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(ROOT)
sys.path[:0] = [os.path.join(ROOT, "src")]
from ori.acq import MEAN, STD                                 # noqa: E402
from ori.models.autoencoder import VAE                        # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CSV, IMG = "dataset/processed_images_metadata.csv", "dataset/processed_images/"


def benchmark(meta):
    """The 1000 benchmark eyes (first 200 per grade) and all their patients: never train on them in a new method."""
    a = pd.read_csv("out/fid_fair/cf_sources_v1.csv")
    names = list(a[a.groupby("grade").cumcount() < 200].image_name)
    return names, set(meta.loc[names].patient_id)


def read(path):
    im = Image.open(path).convert("RGB")
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255).permute(2, 0, 1)


def load_vae(path="model_weights/VAE/checkpoints/model.pt"):
    vae = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])
    vae.load_state_dict(torch.load(path, map_location="cpu"))
    return vae.to(DEV).eval().requires_grad_(False)


@torch.no_grad()
def encode(vae, files, flips=(0,), bs=16, workers=6):
    """list of image paths -> fp16 latents (len(flips), N, 4, 64, 64)"""
    m, s = torch.tensor(MEAN, device=DEV).view(1, 3, 1, 1), torch.tensor(STD, device=DEV).view(1, 3, 1, 1)
    out, batches = [[] for _ in flips], [files[i:i + bs] for i in range(0, len(files), bs)]
    get = lambda f: torch.stack([read(p) for p in f])
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(get, b) for b in batches[:workers]]
        nxt = len(jobs)
        while jobs:
            x = (jobs.pop(0).result().to(DEV) - m) / s
            if nxt < len(batches):
                jobs.append(pool.submit(get, batches[nxt]))
                nxt += 1
            with torch.autocast(DEV.type, dtype=torch.bfloat16):
                for q, f in enumerate(flips):
                    out[q].append(vae.encoder(x.flip(3) if f else x)[0].half().cpu())
    return torch.stack([torch.cat(o) for o in out])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_dr0", type=int, default=0, help="0 = all healthy photos")
    ap.add_argument("--flips", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="photos per grade, for a quick test")
    a = ap.parse_args()
    t0, meta = time.time(), pd.read_csv(CSV).set_index("image_name")
    _, patients = benchmark(meta)
    val = set(pd.read_csv("out/bench/v3_val_split.csv").image_name)
    ok = meta[~meta.patient_id.isin(patients)]
    keep = []
    for g in range(5):
        n = list(ok[ok.diagnosis_image_dr_level == g].index)
        cap = a.limit or (a.max_dr0 if g == 0 else 0)
        v = [x for x in n if x in val]
        t = [x for x in n if x not in val]
        keep += (v[:cap // 4] + [str(x) for x in np.random.default_rng(0).permutation(t)[:cap]]) if cap else n
    torch.backends.cudnn.benchmark = True
    z = encode(load_vae(), [IMG + meta.image_path[n] for n in keep], (0, 1) if a.flips else (0,))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    g = torch.tensor([int(meta.diagnosis_image_dr_level[n]) for n in keep])
    torch.save({"names": keep, "grades": g, "val": torch.tensor([n in val for n in keep]), "z": z}, a.out)
    print(f"[encode] {tuple(z.shape)} photos per grade {np.bincount(g).tolist()} -> {a.out} ({time.time() - t0:.0f} s)")
