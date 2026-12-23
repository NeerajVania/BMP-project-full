"""Shared metrics for the counterfactual benchmark (score_bench.py). Laptop paths; all weights offline.

realism : Inception FID (clean-fid, "clean" mode) and Frechet distance / KID in the penultimate features of
          the adversarially robust 5-class EyePACS ResNet-50 (Berens lab, TRADES_17-02) vs the 10k real pool
detail  : Laplacian variance and vessel contrast (black-top-hat, 11 px) of the green channel in the field of
          view, relative to the real source; acquisition sharpness (ori.acq, patch median) change in SD units
identity: PSNR and LPIPS-VGG vs the real source
grade   : expected grade E of the Berens EyePACS ResNet-50 (plain_24-01, the grader used so far), of the
          robust 5-class grader (TRADES_17-02), and P(referable DR) of the binary plain_17-01 grader
"""
import os
import pickle

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
B = "model_weights/berens_eyepacs/extracted/EyePacsModels/"
GRADERS = {
    "berens": (B + "rmtIN1000_ResNet50/plain_24-01-2023_20_42_28/best.pth", 1.0827884674072266),
    "robust": (B + "MadryRobust_l2/_temp_TRADES_17-02-2023_18_30_38/best.pth",
               B + "MadryRobust_l2_experimental_MadryRobust_l2_TRADES_17-02-2023_18_30_38/AdvACET_24-02-2020_14_41_39/temperature.pickle"),
    "referable": (B + "rmtIN1000_ResNet50/plain_17-01-2023_16_22_33/best.pth",
                  B + "Max_experimental_rmtIN1000_ResNet50_plain_17-01-2023_16_22_33/AdvACET_24-02-2020_14_41_39/temperature.pickle"),
}
IM_M = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
IM_S = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))


def read01(p):
    im = Image.open(p).convert("RGB")
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255).permute(2, 0, 1)


def detail(x):
    """x: (3,H,W) in 0-1 -> [Laplacian variance, vessel contrast] inside the field of view."""
    im = (x.permute(1, 2, 0).numpy() * 255).astype(np.float32)
    g = im[:, :, 1]
    fov = cv2.erode((im.max(2) > 20).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    bth = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, KER)
    return np.array([lap[fov].var(), bth[fov].mean()])


class Graders:
    def __init__(self):
        self.n = {}
        for k, (p, t) in GRADERS.items():
            sd = torch.load(p, map_location="cpu", weights_only=True)
            net = torchvision.models.resnet50(num_classes=sd["fc.weight"].shape[0])
            net.load_state_dict(sd)
            if isinstance(t, str):
                with open(t, "rb") as f:
                    t = float(pickle.load(f))
            self.n[k] = (net.to(DEV).eval(), t)

    @torch.no_grad()
    def __call__(self, x):
        """x: (N,3,256,256) 0-1 -> dict of numpy arrays: E for 5-class graders, P(referable) for binary."""
        z = (x.to(DEV) - IM_M.to(DEV)) / IM_S.to(DEV)
        out = {}
        for k, (net, t) in self.n.items():
            p = F.softmax(net(z) / t, 1)
            out[k] = (p @ torch.arange(float(p.shape[1]), device=DEV)).cpu().numpy()
            if p.shape[1] == 5:
                out[k + "_pred"] = p.argmax(1).cpu().numpy()
        return out


class FundusFeat:
    """2048-d penultimate features of the robust 5-class EyePACS ResNet-50 (TRADES_17-02): a fundus-specific,
    perceptually aligned feature space (robust models: Santurkar et al. 2019), used next to Inception FID."""

    def __init__(self):
        sd = torch.load(GRADERS["robust"][0], map_location="cpu", weights_only=True)
        net = torchvision.models.resnet50(num_classes=5)
        net.load_state_dict(sd)
        net.fc = torch.nn.Identity()
        self.m = net.to(DEV).eval()

    @torch.no_grad()
    def __call__(self, x):
        return self.m((x.to(DEV) - IM_M.to(DEV)) / IM_S.to(DEV)).float().cpu().numpy()


def fd(a, b):
    from scipy import linalg
    m1, m2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cs, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if np.iscomplexobj(cs):
        cs = cs.real
    return float(((m1 - m2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(cs))


def kid(a, b, n_sub=50, size=500, seed=0):
    """Unbiased polynomial-kernel MMD^2 (Binkowski et al. 2018), x1000."""
    rng = np.random.default_rng(seed)
    d = a.shape[1]
    vals = []
    for _ in range(n_sub):
        x = a[rng.choice(len(a), min(size, len(a)), replace=False)]
        y = b[rng.choice(len(b), min(size, len(b)), replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        m, n = len(x), len(y)
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
                    - 2 * kxy.mean())
    return 1000 * float(np.mean(vals))


def kid_full(x, y, wx=None, wy=None):
    """Unbiased MMD^2 with KID's cubic kernel (Binkowski et al. 2018) on the full sets, x1000. Optional importance
    weights (normalised here): the diagonal is dropped and each within-set term divided by 1 - sum(w^2), so with
    uniform weights this is the usual U-statistic."""
    d = x.shape[1]
    x, y = x.astype(np.float64), y.astype(np.float64)
    wx = np.full(len(x), 1 / len(x)) if wx is None else np.asarray(wx, np.float64) / np.sum(wx)
    wy = np.full(len(y), 1 / len(y)) if wy is None else np.asarray(wy, np.float64) / np.sum(wy)

    def within(z, w):
        k = (z @ z.T / d + 1) ** 3
        np.fill_diagonal(k, 0)
        return w @ k @ w / (1 - w @ w)

    return 1000 * float(within(x, wx) + within(y, wy) - 2 * wx @ ((x @ y.T / d + 1) ** 3) @ wy)


def acq_weights(s, target, bins=8, cap=10.0):
    """Importance weights giving sample s the distribution of `target` (ratio of histograms on target's octiles),
    capped at cap x the mean weight; normalised."""
    e = np.unique(np.quantile(target, np.linspace(0, 1, bins + 1)))
    e[0], e[-1] = -np.inf, np.inf
    pt = np.histogram(target, e)[0] / len(target)
    ps = np.histogram(s, e)[0] / len(s)
    i = np.clip(np.searchsorted(e, s, side="right") - 1, 0, len(pt) - 1)
    w = pt[i] / np.maximum(ps[i], 1e-12)
    w = np.minimum(w, cap * w.mean())
    return w / w.sum()


def ess(w):
    return float(1 / np.sum(np.asarray(w) ** 2))
