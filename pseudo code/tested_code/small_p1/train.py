r"""Plan P1, laptop version: train the small network on "v3 removed the disease -> put it back" pairs.

What was run on 2026-12-23 (RTX 4070 8 GB; the result is out/gradeshift/pair_s.pt):
    python small_p1/train.py --name pair   --minutes 20 --lesw 0 --sigmax 0.3 --visible 0                 # first recipe, 2528 steps, too weak
    python small_p1/train.py --name pair_s --minutes 10 --lesw 1 --sigmax 0.8 --visible 1 --init pair     # better recipe, 1923 steps
Next thing to try: longer (--name pair_l --init pair_s --minutes 60 --lesw 1 --sigmax 0.8 --visible 1).

Needs out/gradeshift/pairs.pt and pool.pt (both exist; prep.py shows how they were made).
Only 888 eyes have pairs here, of these 108 DR2, 137 DR3 and 113 DR4 with visible disease. fid_fair/make_pairs.py makes about 5,100 on the cluster.
"""
import argparse
import contextlib
import io
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.environ.get("ODM_ROOT", os.path.join(HERE, "..")))
sys.path[:0] = [HERE, "src", "fid_fair"]
from bench_metrics import read01              # noqa: E402
from ori.acq import MEAN, STD                 # noqa: E402
from ori.models.autoencoder import VAE        # noqa: E402
from pairnet import PairNet                   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--name", required=True, help="-> out/gradeshift/<name>.pt")
p.add_argument("--minutes", type=float, default=30)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--ch", type=int, default=96)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--up", type=float, default=.5, help="part of a batch: healthier version -> real photo")
p.add_argument("--iden", type=float, default=.3, help="part of a batch: same grade, 'keep what is there'; the rest is ordinary generation without a source")
p.add_argument("--visible", type=int, default=1, help="only pairs whose photo visibly shows its grade")
p.add_argument("--sigmax", type=float, default=.8, help="largest noise on the source input")
p.add_argument("--lesw", type=float, default=1.0, help="lesion weight in the loss")
p.add_argument("--init", default="", help="continue from out/gradeshift/<init>.pt")
a = p.parse_args()
print(vars(a), flush=True)
out = f"out/gradeshift/{a.name}.pt"
assert not os.path.exists(out), f"{out} exists, choose another --name"
torch.manual_seed(0)
np.random.seed(0)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.benchmark = True
dev = "cuda"

L = torch.load("out/gradeshift/pool.pt", weights_only=False)            # unpaired training photos
D = torch.load("out/gradeshift/pairs.pt", weights_only=False)           # paired ones
sd, mu = float(L["z"].float().std()), L["z"].float().mean((0, 2, 3)).view(1, 4, 1, 1).to(dev)
nz = lambda z: (z.to(dev, non_blocking=True).float() - mu) / sd
G, tg = L["grades"].numpy(), D["train_grades"].numpy()
pool = [np.flatnonzero(G == g) for g in range(5)]
ok = np.ones(len(tg), bool)
if a.visible:
    e = pd.read_csv("out/bench/grader_train.csv").set_index("image_name").loc[D["train_names"]].E_robust.values
    ok &= (tg == 0) | (e >= .7 * np.array([.28, .41, 1.13, 1.90, 2.24])[tg])
tr = [np.flatnonzero(ok & (tg == g)) for g in range(5)]
print("photos without a pair", [len(x) for x in pool], "| with a pair", [len(x) for x in tr], flush=True)
ED = D["edit"]                                                          # ED[h][mirrored, k] = v3's edit to the lower grade h
ROW = {h: {int(r): k for k, r in enumerate(D["edit_rows"][h])} for h in ED}
TZ, TR = D["train_z"], D["train_rt"]                                    # photo, and photo after one more trip through the VAE (like the edits)


def lesion_maps():
    """|v3's edit to the own grade - v3's edit to DR0|, blurred, 1 = average: where the disease was, without v3's own drift"""
    with contextlib.redirect_stdout(io.StringIO()):
        vae = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])
    vae.load_state_dict(torch.load("model_weights/VAE/checkpoints/model.pt", map_location="cpu"))
    enc = vae.encoder.to(dev).eval()
    M, S = torch.tensor(MEAN).view(1, 3, 1, 1).to(dev), torch.tensor(STD).view(1, 3, 1, 1).to(dev)
    maps = torch.ones(2, len(tg), 1, 64, 64)
    for i in range(0, len(tg), 16):
        j = list(range(i, min(i + 16, len(tg))))
        x = (torch.stack([read01(f"out/fid_fair/cf_v3_heun0.8/{tg[k]}/{D['train_names'][k]}.png") for k in j]).to(dev) - M) / S
        for f in (0, 1):
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
                z = enc(x.flip(3) if f else x)[0].float().cpu()
            m = F.avg_pool2d((z - ED[0][f, [ROW[0][k] for k in j]].float()).abs().mean(1, keepdim=True), 3, 1, 1)
            maps[f, j] = m / m.mean((2, 3), keepdim=True).clamp_min(1e-6)
    maps[:, tg == 0] = 1
    return maps


LM = lesion_maps() if a.lesw else torch.ones(2, len(tg), 1, 64, 64)
ONE = torch.ones(1, 64, 64)


def batch():
    rows = []
    for r, f in zip(np.random.rand(a.bs), np.random.randint(0, 2, a.bs)):
        if r < a.up:                                                    # healthier version in, real diseased photo out
            g = np.random.randint(1, 5)
            k = int(np.random.choice(tr[g]))
            h = 0 if np.random.rand() < .7 else np.random.randint(0, g)
            rows.append((TZ[f, k], ED[h][f, ROW[h][k]], 1., g, LM[f, k]))
        elif r < a.up + a.iden:                                         # same grade in and out
            g = np.random.randint(1, 5) if np.random.rand() < .4 else 0
            k = int(np.random.choice(tr[g]))
            c = ED[0][f, ROW[0][k]] if g == 0 and np.random.rand() < .5 else TR[f, k]
            rows.append((TZ[f, k], c, 1., g, ONE))
        else:                                                           # ordinary generation, no source
            g = np.random.randint(0, 5)
            z = L["z"][int(np.random.choice(pool[g]))]
            rows.append((z, z, 0., g, ONE))
    x, c, has, g, w = zip(*rows)
    return nz(torch.stack(x)), nz(torch.stack(c)), torch.tensor(has, device=dev), torch.tensor(g, device=dev), torch.stack(w).to(dev)


net, ema = PairNet(ch=a.ch).to(dev), PairNet(ch=a.ch).to(dev)
if a.init:
    net.load_state_dict(torch.load(f"out/gradeshift/{a.init}.pt", weights_only=False)["sd"])
ema.load_state_dict(net.state_dict())
ema.eval().requires_grad_(False)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=.01, fused=True)
pe, pn, t0, it, run, warm = list(ema.parameters()), list(net.parameters()), time.time(), 0, [], 2000 if a.init else 0
while time.time() - t0 < a.minutes * 60:
    x0, c, has, g, w = batch()
    B = len(x0)
    tau = torch.sigmoid(torch.randn(B, device=dev) + .2) if it % 2 else torch.rand(B, device=dev)
    sig, eps = torch.rand(B, device=dev) * a.sigmax, torch.randn_like(x0)
    s4, t4 = sig.view(-1, 1, 1, 1), tau.view(-1, 1, 1, 1)
    gd = torch.where(torch.rand(B, device=dev) < .15, torch.full_like(g, -1), g)                         # -1 = no grade
    with torch.autocast(dev, dtype=torch.bfloat16):
        v = net((1 - t4) * x0 + t4 * eps, tau, (1 - s4) * c + s4 * torch.randn_like(c), has, sig, gd)
    e2 = (v.float() - (eps - x0)) ** 2
    w = 1 + a.lesw * (w - 1).clamp(0, 8)
    loss = (e2 * (w / w.mean((2, 3), keepdim=True))).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(pn, 1.)
    for q in opt.param_groups:
        q["lr"] = a.lr * min(1, (it + 1) / 500) * max(.05, 1 - ((time.time() - t0) / (a.minutes * 60)) ** 2)
    opt.step()
    it += 1
    with torch.no_grad():
        torch._foreach_lerp_(pe, pn, 1 - min(.999, (1 + it + warm) / (10 + it + warm)))
    e = e2.detach().mean((1, 2, 3))
    run.append((e[has > 0].mean().item() if (has > 0).any() else np.nan, e[has == 0].mean().item() if (has == 0).any() else np.nan))
    if it % 250 == 0:
        r = np.nanmean(run[-250:], 0)
        print(f"it {it} {time.time() - t0:.0f}s loss with source {r[0]:.4f} | without {r[1]:.4f} | {it / (time.time() - t0):.2f} it/s", flush=True)
torch.save({"sd": ema.state_dict(), "mu": mu.cpu(), "std": sd, "ch": a.ch, "args": vars(a), "it": it}, out)
print(f"saved {out} after {it} steps", flush=True)
