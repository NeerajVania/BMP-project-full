r"""Counterfactual FID, step 3: did the edits reach the asked grade, and did they keep the eye?

FID itself comes from score_fid.py (--set cf_v3=out/fid_fair/cf_v3_heun0.8). This
script adds the two things FID cannot see, on the same images:

  grade   : an independent DR grader, the Berens lab's 5-class EyePACS ResNet-50
            (Zenodo 10256824, plain_24-01-2023_20_42_28, temperature-scaled). For
            every (source grade, target grade) cell: mean expected grade E[grade].
            The real sources give the level a real eye of each grade gets, so
            "calibration error" = |E[grade of edits to t] - E[grade of real eyes of t]|.
  keep    : PSNR (dB, whole 256x256 image, pixel range 0-1) of every edit vs its source.

    python fid_fair/score_cf.py                                   # default folder
    python fid_fair/score_cf.py --cf out/fid_fair/cf_v3_heun0.8

Writes <cf>/cf_scores.csv (one row per edit) and prints Markdown tables.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.metrics import cohen_kappa_score

GRADES = [0, 1, 2, 3, 4]
BERENS = ("model_weights/berens_eyepacs/extracted/EyePacsModels/"
          "rmtIN1000_ResNet50/plain_24-01-2023_20_42_28/best.pth")
BERENS_T = 1.0827884674072266          # its temperature.pickle (a single float)
IMNET_MEAN, IMNET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

ap = argparse.ArgumentParser()
ap.add_argument("--cf", default="out/fid_fair/cf_v3_heun0.8")
ap.add_argument("--csv", default="dataset/processed_images_metadata.csv")
ap.add_argument("--root", default="dataset/processed_images/")
ap.add_argument("--classifier", default=BERENS)
ap.add_argument("--batch", type=int, default=100)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
net = torchvision.models.resnet50(num_classes=5)
net.load_state_dict(torch.load(a.classifier, map_location="cpu", weights_only=True))
net = net.to(dev).eval()
mu = torch.tensor(IMNET_MEAN, device=dev).view(1, 3, 1, 1)
sd = torch.tensor(IMNET_STD, device=dev).view(1, 3, 1, 1)


def read(path):
    im = Image.open(path).convert("RGB")
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255).permute(2, 0, 1)


@torch.no_grad()
def grade(x):
    """(N,3,256,256) in 0-1 -> expected grade, argmax grade."""
    p = F.softmax(net((x.to(dev) - mu) / sd) / BERENS_T, 1)
    return (p @ torch.arange(5., device=dev)).cpu().numpy(), p.argmax(1).cpu().numpy()


src = pd.read_csv(os.path.join(a.cf, "sources.csv"))
meta = pd.read_csv(a.csv).set_index("image_name")
have = [n for n in src["image_name"]
        if all(os.path.exists(os.path.join(a.cf, str(t), f"{n}.png")) for t in GRADES)]
src = src[src["image_name"].isin(have)].reset_index(drop=True)
print(f"{len(src)} sources with all five edits "
      f"({src['grade'].value_counts().sort_index().tolist()} per source grade)", flush=True)

rows = []
for i in range(0, len(src), a.batch // 5 or 1):
    b = src.iloc[i:i + a.batch // 5 or 1]
    xs = torch.stack([read(a.root + meta.at[n, "image_path"]) for n in b["image_name"]])
    es, cs = grade(xs)
    for t in GRADES:
        xt = torch.stack([read(os.path.join(a.cf, str(t), f"{n}.png")) for n in b["image_name"]])
        et, ct = grade(xt)
        mse = ((xt - xs) ** 2).flatten(1).mean(1).clamp_min(1e-10)
        psnr = (10 * torch.log10(1 / mse)).numpy()
        for j, (n, g) in enumerate(zip(b["image_name"], b["grade"])):
            rows.append(dict(image_name=n, source=g, target=t, src_E=es[j], src_pred=cs[j],
                             E=et[j], pred=ct[j], psnr=psnr[j]))
d = pd.DataFrame(rows)
d.to_csv(os.path.join(a.cf, "cf_scores.csv"), index=False)

real = d[d.target == 0].groupby("source")["src_E"].mean()           # each source once
print("\n## Grader on the real sources (reference level per grade)")
s1 = d[d.target == 0]
print(f"real E[grade] DR0..DR4: {' / '.join(f'{real[g]:.2f}' for g in GRADES)} | "
      f"QWK {cohen_kappa_score(s1.source, s1.src_pred, weights='quadratic'):.3f}")

print("\n## E[grade] of the edits: rows = source grade, columns = target grade")
m = d.pivot_table(index="source", columns="target", values="E", aggfunc="mean")
print("| source \\ target | " + " | ".join(f"DR{t}" for t in GRADES) + " |")
print("|---|" + "---|" * 5)
for g in GRADES:
    print(f"| DR{g} (real {real[g]:.2f}) | " + " | ".join(f"{m.loc[g, t]:.2f}" for t in GRADES) + " |")

print("\n## Per target grade (all sources pooled)")
print("| target | n | E[grade] edits | E[grade] real | calib. error | acc (argmax=target) "
      "| PSNR all | PSNR target=source | PSNR target!=source |")
print("|---|---|---|---|---|---|---|---|---|")
for t in GRADES:
    x = d[d.target == t]
    same, diff = x[x.source == t], x[x.source != t]
    print(f"| DR{t} | {len(x)} | {x.E.mean():.2f} | {real[t]:.2f} | {abs(x.E.mean() - real[t]):.2f} | "
          f"{(x.pred == t).mean() * 100:.1f}% | {x.psnr.mean():.1f} | {same.psnr.mean():.1f} | {diff.psnr.mean():.1f} |")
E = d.groupby("target")["E"].mean()
print(f"\nswing (E DR4 edits - E DR0 edits) {E[4] - E[0]:+.2f} | real-image swing {real[4] - real[0]:+.2f} | "
      f"mean calibration error {np.mean([abs(E[t] - real[t]) for t in GRADES]):.2f} | "
      f"QWK(target, pred) {cohen_kappa_score(d.target, d.pred, weights='quadratic'):.3f}")
# bleed: how much the source grade still shows after editing (slope of E on source grade,
# within each target; 0 = the edit fully decides the grade)
slopes = [np.polyfit(d[d.target == t].source, d[d.target == t].E, 1)[0] for t in GRADES]
print(f"bleed (slope of E[grade] on source grade, per target DR0..DR4): "
      f"{' / '.join(f'{s:+.2f}' for s in slopes)} | mean {np.mean(slopes):+.2f}")
print(f"\nwrote {os.path.join(a.cf, 'cf_scores.csv')}")
