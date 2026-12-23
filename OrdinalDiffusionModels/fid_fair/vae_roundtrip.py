"""VAE-only round trip on the 1000 CFG-sweep eyes: how much realism does the VAE alone cost?

real eye --VAE encode (mu) + decode--> recon            (no flow at all)
real eye --VAE + Heun inversion/regeneration, CFG 3, target = source grade--> same-grade edit

Compares real sources vs VAE recon vs CFG 3 (and 2, 4) same-grade edits on FID (vs the 10k pool,
and vs the sources themselves), PSNR to the source, and the Berens grader.
    python vae_roundtrip.py <OrdinalDiffusionModels root>
    python vae_roundtrip.py . --vae out/vae_decoder_ft/vae_ft_ema.pt --tag vaeft \
        --cf3 out/fid_fair/cf_v3_heun0.8_cfg3_vaeft          # another VAE (+ its CFG 3 edits)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.transforms import v2
from torchvision.utils import save_image

DEFAULT_VAE = "model_weights/VAE/checkpoints/model.pt"
ap = argparse.ArgumentParser()
ap.add_argument("root", help="OrdinalDiffusionModels root")
ap.add_argument("--vae", default=DEFAULT_VAE, help="full VAE state dict to test (relative to root)")
ap.add_argument("--tag", default="", help="suffix of the recon folder and feature cache; needed with another --vae")
ap.add_argument("--cf3", default="out/fid_fair/cf_v3_heun0.8_cfg3",
                help="CFG 3 edits to compare with (made with the same VAE, e.g. gen_cf_ours.py --vae)")
a = ap.parse_args()
if a.vae != DEFAULT_VAE and not a.tag:
    ap.error("--vae needs --tag, so the original VAE's cached recons are not reused")
ROOT = a.root
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from cleanfid import fid                                      # noqa: E402
from cleanfid.inception_torchscript import InceptionV3W       # noqa: E402
from ori.models.autoencoder import VAE                        # noqa: E402

MEAN = [0.3704248070716858, 0.2282254546880722, 0.13915641605854034]
STD = [0.23381589353084564, 0.1512117236852646, 0.09653093665838242]
FE = "out/fid_fair/feats"
SUF = f"_{a.tag}" if a.tag else ""
OUT = f"out/fid_fair/vae_recon{SUF}"
CF = {2: "out/fid_fair/cf_v3_heun0.8_cfg2", 3: a.cf3.rstrip("/"), 4: "out/fid_fair/cf_v3_heun0.8"}
dev = torch.device("cuda")

src = pd.read_csv(f"{CF[3]}/sources.csv")
meta = pd.read_csv("dataset/processed_images_metadata.csv").set_index("image_name")
names, grades = list(src.image_name), src.grade.values
paths = ["dataset/processed_images/" + meta.at[n, "image_path"] for n in names]
assert src.equals(pd.read_csv(f"{CF[2]}/sources.csv")), f"{CF[3]} used other eyes than the CFG 2 run"
os.makedirs(OUT, exist_ok=True)
print(f"VAE {a.vae} -> recons {OUT} | CFG 3 edits from {CF[3]}", flush=True)


def read01(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)


# ---- 1. VAE round trip (encode to mu, decode), saved as PNG exactly like the edits ----------
todo = [i for i, n in enumerate(names) if not os.path.exists(f"{OUT}/{n}.png")]
if todo:
    vae = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])
    vae.load_state_dict(torch.load(a.vae, map_location="cpu"))
    vae = vae.to(dev).eval()
    norm = v2.Normalize(mean=MEAN, std=STD)
    m = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    with torch.no_grad():
        for k in range(0, len(todo), 16):
            idx = todo[k:k + 16]
            x = torch.stack([norm(read01(paths[i])) for i in idx]).to(dev)
            mu, _ = vae.encoder(x)
            rec = (vae.decoder(mu) * s + m).clamp(0, 1)
            for i, im in zip(idx, rec):
                save_image(im, f"{OUT}/{names[i]}.png")
    del vae
    torch.cuda.empty_cache()
    print(f"saved {len(todo)} VAE reconstructions to {OUT}", flush=True)

# ---- 2. FID -------------------------------------------------------------------------------
net = InceptionV3W(os.path.expanduser("~/.cache/cleanfid"), download=False, resize_inside=False).to(dev).eval()


def feats(key, files):
    """Inception features, cached in out/fid_fair/feats/<key>.npy."""
    p = f"{FE}/{key}.npy"
    if os.path.exists(p):
        return np.load(p)
    f = fid.get_files_features(files, model=lambda x: net(x), batch_size=128, num_workers=0, device=dev,
                               mode="clean", description=f"{key} ")
    np.save(p, f)
    return f


f_rec = feats(f"vae_recon{SUF}", [f"{OUT}/{n}.png" for n in names])
all2000 = pd.read_csv(f"{CF[4]}/sources.csv")
pos = {n: i for i, n in enumerate(all2000.image_name)}
idx = np.array([pos[n] for n in names])
f_src = np.load(f"{FE}/cf_sources.npy")[idx]
f_cf = {2: {t: np.load(f"{FE}/cf_v3_heun0.8_cfg2_{t}.npy") for t in range(5)},
        3: {t: feats(f"{os.path.basename(CF[3])}_{t}", [f"{CF[3]}/{t}/{n}.png" for n in names]) for t in range(5)}}
f_cf[4] = {t: np.load(f"{FE}/cf_v3_heun0.8_{t}.npy")[idx] for t in range(5)}
gi = {g: np.flatnonzero(grades == g) for g in range(5)}
same = {}                                          # same-grade edits, in source order
for c in (2, 3, 4):
    same[c] = np.zeros_like(f_src)
    for g in range(5):
        same[c][gi[g]] = f_cf[c][g][gi[g]]

pool = np.load(f"{FE}/real_pool.npy")
st = lambda a: (np.mean(a, 0), np.cov(a, rowvar=False))
PS, SS = st(pool), st(f_src)
fd = lambda a, ref: float(fid.frechet_distance(*st(a), *ref))
sets = [("real eyes (unedited)", f_src), ("VAE only (encode + decode)", f_rec)] + \
       [(f"same-grade edit, CFG {c}", same[c]) for c in (3, 2, 4)]

print("\n## FID, all 1000 eyes (200 per grade)")
print("| set | vs 10k pool | vs the 1000 real eyes themselves |")
print("|---|---|---|")
for lab, f in sets:
    print(f"| {lab} | {fd(f, PS):.1f} | {'0 (same set)' if f is f_src else f'{fd(f, SS):.1f}'} |")

print("\n## FID vs pool per grade (n=200 each)")
print("| set | DR0 | DR1 | DR2 | DR3 | DR4 |")
print("|---|---|---|---|---|---|")
for lab, f in sets:
    print(f"| {lab} | " + " | ".join(f"{fd(f[gi[g]], PS):.1f}" for g in range(5)) + " |")

# ---- 3. PSNR + Berens grader --------------------------------------------------------------
cls = torchvision.models.resnet50(num_classes=5)
cls.load_state_dict(torch.load("model_weights/berens_eyepacs/extracted/EyePacsModels/rmtIN1000_ResNet50/"
                               "plain_24-01-2023_20_42_28/best.pth", map_location="cpu", weights_only=True))
cls = cls.to(dev).eval()
im_m = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
im_s = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
rows = []
with torch.no_grad():
    for k in range(0, len(names), 50):
        b = range(k, min(k + 50, len(names)))
        xs = torch.stack([read01(paths[i]) for i in b])
        xr = torch.stack([read01(f"{OUT}/{names[i]}.png") for i in b])
        x3 = torch.stack([read01(f"{CF[3]}/{grades[i]}/{names[i]}.png") for i in b])
        E = lambda x: (F.softmax(cls((x.to(dev) - im_m) / im_s) / 1.0827884674072266, 1)
                       @ torch.arange(5., device=dev)).cpu().numpy()
        ps = lambda x, y: (10 * torch.log10(1 / ((x - y) ** 2).flatten(1).mean(1).clamp_min(1e-10))).numpy()
        es, er, e3 = E(xs), E(xr), E(x3)
        p_rec, p_3, p_3rec = ps(xr, xs), ps(x3, xs), ps(x3, xr)
        for j, i in enumerate(b):
            rows.append(dict(image_name=names[i], grade=grades[i], E_real=es[j], E_vae=er[j], E_cfg3=e3[j],
                             psnr_vae=p_rec[j], psnr_cfg3=p_3[j], psnr_cfg3_vs_vae=p_3rec[j]))
d = pd.DataFrame(rows)
d.to_csv(f"{OUT}/vae_scores.csv", index=False)
sc = {c: pd.read_csv(f"{CF[c]}/cf_scores.csv") for c in (2, 4)}
for c in (2, 4):
    s_ = sc[c][sc[c].source == sc[c].target].set_index("image_name")
    d[f"psnr_cfg{c}"] = s_.loc[d.image_name, "psnr"].values
    d[f"E_cfg{c}"] = s_.loc[d.image_name, "E"].values
g = d.groupby("grade")

print("\n## PSNR to the real eye (dB, higher = closer)")
print("| set | DR0 | DR1 | DR2 | DR3 | DR4 | all |")
print("|---|---|---|---|---|---|---|")
for lab, col in [("VAE only", "psnr_vae"), ("same-grade edit, CFG 3", "psnr_cfg3"),
                 ("same-grade edit, CFG 2", "psnr_cfg2"), ("same-grade edit, CFG 4", "psnr_cfg4")]:
    print(f"| {lab} | " + " | ".join(f"{g[col].mean()[k]:.1f}" for k in range(5)) + f" | {d[col].mean():.1f} |")
print(f"| CFG 3 edit vs the VAE recon (flow-only change) | " +
      " | ".join(f"{g['psnr_cfg3_vs_vae'].mean()[k]:.1f}" for k in range(5)) + f" | {d.psnr_cfg3_vs_vae.mean():.1f} |")

print("\n## Berens grader, expected grade (same grade kept)")
print("| set | DR0 | DR1 | DR2 | DR3 | DR4 | mean abs. shift vs real eye |")
print("|---|---|---|---|---|---|---|")
for lab, col in [("real eyes", "E_real"), ("VAE only", "E_vae"), ("same-grade edit, CFG 3", "E_cfg3"),
                 ("same-grade edit, CFG 2", "E_cfg2"), ("same-grade edit, CFG 4", "E_cfg4")]:
    print(f"| {lab} | " + " | ".join(f"{g[col].mean()[k]:.2f}" for k in range(5)) +
          f" | {(d[col] - d.E_real).abs().mean():.2f} |")
print(f"\nwrote {OUT}/vae_scores.csv")
