"""Berens 5-class grader on images generated FROM NOISE (no source eye): the paper's model and our v3.
Per target grade: mean expected grade E, argmax accuracy; overall QWK(target, pred), swing, calibration
error vs the real-eye E of the 1000 CFG-sweep sources.   python grade_noise_sets.py <OrdinalDiffusionModels root>
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.metrics import cohen_kappa_score

os.chdir(sys.argv[1])
dev = "cuda"
net = torchvision.models.resnet50(num_classes=5)
net.load_state_dict(torch.load("model_weights/berens_eyepacs/extracted/EyePacsModels/rmtIN1000_ResNet50/"
                               "plain_24-01-2023_20_42_28/best.pth", map_location="cpu", weights_only=True))
net = net.to(dev).eval()
mu = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
sd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def read(p):
    im = Image.open(p).convert("RGB")
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255).permute(2, 0, 1)


@torch.no_grad()
def grade(files):
    E, P = [], []
    for i in range(0, len(files), 100):
        x = torch.stack([read(f) for f in files[i:i + 100]]).to(dev)
        p = F.softmax(net((x - mu) / sd) / 1.0827884674072266, 1)
        E.append((p @ torch.arange(5., device=dev)).cpu().numpy()); P.append(p.argmax(1).cpu().numpy())
    return np.concatenate(E), np.concatenate(P)


s = pd.read_csv("out/fid_fair/cf_v3_heun0.8_cfg3/cf_scores.csv")
real = s[s.target == 0].groupby("source")["src_E"].mean()
sizes = {}
for name, root in [("paper", "out/fid_fair/paper_equistruct_gw4.0"), ("ours_noise", "out/fid_fair/ours_v3")]:
    rows = []
    for t in range(5):
        files = sorted(glob.glob(f"{root}/{t}/*.png"))
        sizes[(name, t)] = Image.open(files[0]).size
        e, p = grade(files)
        rows += [dict(target=t, E=a, pred=b) for a, b in zip(e, p)]
    d = pd.DataFrame(rows)
    d.to_csv(f"{root}/berens_grades.csv", index=False)
    E = d.groupby("target")["E"].mean()
    acc = d.assign(ok=d.pred == d.target).groupby("target")["ok"].mean() * 100
    print(f"\n{name} ({root}, n per target {d.target.value_counts().sort_index().tolist()}, "
          f"image size {sizes[(name, 0)]})")
    print("  E per target:   " + " / ".join(f"{E[t]:.2f}" for t in range(5)))
    print("  acc per target: " + " / ".join(f"{acc[t]:.1f}%" for t in range(5)))
    print(f"  QWK {cohen_kappa_score(d.target, d.pred, weights='quadratic'):.3f} | swing {E[4] - E[0]:+.2f} | "
          f"calib error {np.mean([abs(E[t] - real[t]) for t in range(5)]):.2f}")
print("\nreal (1000 sources) E: " + " / ".join(f"{real[g]:.2f}" for g in range(5)))
