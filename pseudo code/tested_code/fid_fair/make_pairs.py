r"""Plan P1, step 1: make a healthier version of every real diseased training eye with v3 (the direction that works).

    python fid_fair/make_pairs.py --exp model_weights/RF_v3 --out out/bench/pairs_v3_cfg4.pt                 # RTX, ~2 h 10 min
    python fid_fair/make_pairs.py --limit 4 --check 1 --out out/bench/pairs_test.pt                          # first: 2-minute test

One "job" = one photo in one orientation. It is inverted once (0 -> tau, own grade), then edited to
    its own grade      only to measure v3's drift (see "map")
    DR0                -> row 1
    a random grade between 1 and g-1 (for g >= 2)   -> row 2
DR3 and DR4 photos (few) are used in both orientations. DR0 photos give one DR0 -> DR0 row, so that "went through v3" does not mean
"was diseased". Forward rows (--n_fwd): a clean healthy photo is the INPUT, v3's detour edit (healthy -> DR4 -> DR2 or DR3, plan P6) the
TARGET; the other rows never show the model an eye without any former lesion. Left out: all patients of the benchmark eyes, v3's
validation photos.

map = where the disease was. |edit to own grade - edit to the lower grade|: both went through v3, so v3's own small changes (vessels, rim)
cancel. The plain difference photo - edit is mostly v3's drift, not lesions (looked at on 2026-12-23).

File (~0.55 GB): {"names", "grades" (N,) real grade, "low" (N,) grade of the edit, "flip" (N,) 1 = mirrored, "fwd" (N,) 1 = forward row,
"z_low" fp16 (N,4,64,64) = the edit, "map" uint8 (N,64,64) = 30 x strength relative to the image mean (30 = average), "args"}.
The photo's own latent is not stored; train_rf_shift.py encodes it again in a minute.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from encode_latents import CSV, DEV, IMG, benchmark, encode, load_vae   # noqa: E402  (also moves to the project root)
from ori.models.dit_acq import dit_acq_from_v3                          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="model_weights/RF_v3")
ap.add_argument("--out", required=True)
ap.add_argument("--cfg", type=float, default=4.0, help="4 removes disease most completely (share 0.94-1.01)")
ap.add_argument("--cfg_up", type=float, default=3.0, help="forward rows: CFG of the step up to DR4")
ap.add_argument("--tau", type=float, default=0.8)
ap.add_argument("--steps", type=int, default=15, help="Heun steps each way (the benchmark uses 25; 15 saves 40 %% of the time)")
ap.add_argument("--n_dr0", type=int, default=1500)
ap.add_argument("--max_dr1", type=int, default=800, help="DR1 is hardly visible at 256 px, so a few are enough")
ap.add_argument("--max_dr2", type=int, default=3500)
ap.add_argument("--n_fwd", type=int, default=1500, help="forward rows, from healthy eyes that are not used otherwise")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--bf16", type=int, default=1)
ap.add_argument("--limit", type=int, default=0, help="photos per grade, for a test")
ap.add_argument("--check", type=int, default=0, help="1: print the error of inverting and coming back with w = 1")
ap.add_argument("--tiny", type=int, default=0, help="random 2-block model, for a test without weights")
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = torch.backends.cudnn.benchmark = True

hp = OmegaConf.to_container(OmegaConf.load(f"{a.exp}/hparams.yaml").cfg.model)
if a.tiny:
    hp.update(hidden_size=192, depth=2, num_heads=3)
sd = None if a.tiny else torch.load(f"{a.exp}/checkpoints/model.pt", map_location="cpu")
model = dit_acq_from_v3(hp, sd, use_acq=False)
if a.tiny:                                                  # an untrained DiT returns zero, which would test nothing
    for p in model.parameters():
        p.data += 0.05 * torch.randn_like(p)
model = model.to(DEV).eval().requires_grad_(False)


@torch.no_grad()
def velocity(z, g, tau, w):
    B = len(z)
    k = 1 if w == 1 else 2
    mask = torch.cat([torch.zeros(B, device=DEV), torch.ones(B, device=DEV)])[:k * B]
    with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=bool(a.bf16)):
        v = model(z.repeat(k, 1, 1, 1), g.repeat(k), torch.full((k * B,), tau * 999.0, device=DEV), mask, None, None).float()
    return v if k == 1 else v[B:] + w * (v[:B] - v[B:])


def heun(z, t_from, t_to, g, w):
    ts = torch.linspace(t_from, t_to, a.steps + 1).tolist()
    for t0, t1 in zip(ts[:-1], ts[1:]):
        v0 = velocity(z, g, t0, w)
        z = z + (t1 - t0) * 0.5 * (v0 + velocity(z + (t1 - t0) * v0, g, t1, w))
    return z


up = lambda z, g: heun(z, 0.0, a.tau, g, 1.0)               # inversion
down = lambda z, g, w: heun(z, a.tau, 0.0, g, w)            # generation

meta = pd.read_csv(CSV).set_index("image_name")
_, patients = benchmark(meta)
val = set(pd.read_csv("out/bench/v3_val_split.csv").image_name)
ok = meta[~meta.patient_id.isin(patients) & ~meta.index.isin(val)]
rng, jobs = np.random.default_rng(0), []                    # job = (name, grade, flip, second target or -1, forward target or 0)
for g in range(5):
    names = [str(n) for n in rng.permutation(ok[ok.diagnosis_image_dr_level == g].index)]
    n = a.limit or {0: a.n_dr0, 1: a.max_dr1, 2: a.max_dr2}.get(g, len(names))
    if g == 0:
        jobs += [(q, 0, i % 2, -1, 2 + (i % 3 == 2)) for i, q in enumerate(names[n:n + (a.limit or a.n_fwd)])]     # two thirds DR2, one third DR3
    for i, q in enumerate(names[:n]):
        for f in ((0, 1) if g >= 3 else (int(rng.integers(0, 2)),)):
            jobs.append((q, g, f, int(rng.integers(1, g)) if g >= 2 else -1, 0))
jobs = [jobs[i] for i in rng.permutation(len(jobs))]
print(f"[pairs] {len(jobs)} photos to edit, {sum(1 + (j[3] > 0) for j in jobs)} rows, of these {sum(j[4] > 0 for j in jobs)} forward rows", flush=True)


def lesion_map(own, low):
    m = F.avg_pool2d((own - low).abs().mean(1, keepdim=True), 3, 1, 1)[:, 0]
    return (30 * m / m.mean((1, 2), keepdim=True).clamp_min(1e-6)).clamp(0, 255).byte().cpu()


vae, t0, rows, Zl, Mp = load_vae(), time.time(), [], [], []
for i in range(0, len(jobs), a.batch):
    b = jobs[i:i + a.batch]
    two = encode(vae, [IMG + meta.image_path[j[0]] for j in b], (0, 1), bs=8)
    z0 = torch.stack([two[j[2], k] for k, j in enumerate(b)]).to(DEV).float()
    g, second, fwd = (torch.tensor([j[k] for j in b], device=DEV) for k in (1, 3, 4))
    zt = up(z0, g.float())
    if a.check:
        print(f"[check] inversion and back: RMS error / latent std = {((down(zt, g.float(), 1.0) - z0).pow(2).mean().sqrt() / z0.std()).item():.4f} (want < 0.05)", flush=True)

    def add(sel, target, z, own=None):
        idx = torch.where(sel)[0].tolist()
        rows.extend((b[k][0], b[k][1], int(t), b[k][2], int(b[k][4] > 0)) for k, t in zip(idx, target.tolist()))
        Zl.append(z.half().cpu())
        Mp.append(torch.full((len(idx), 64, 64), 30, dtype=torch.uint8) if own is None else lesion_map(own, z))

    sick, s0 = g > 0, (g == 0) & (fwd == 0)
    if sick.any():
        own = down(zt[sick], g[sick].float(), a.cfg)
        zero = torch.zeros_like(g[sick])
        add(sick, zero, down(zt[sick], zero.float(), a.cfg), own)
        two_ = second[sick] > 0
        if two_.any():
            sel = sick & (second > 0)
            add(sel, second[sel], down(zt[sel], second[sel].float(), a.cfg), own[two_])
    if s0.any():
        add(s0, g[s0], down(zt[s0], g[s0].float(), a.cfg))
    if (fwd > 0).any():
        f = fwd > 0
        four = torch.full_like(g[f], 4).float()
        add(f, fwd[f], down(up(down(zt[f], four, a.cfg_up), four), fwd[f].float(), a.cfg_up))
    k = i + len(b)
    if (i // a.batch) % 20 == 0 or k == len(jobs):
        el = time.time() - t0
        print(f"  {k}/{len(jobs)} ({el / 60:.1f} min, ~{el / k * (len(jobs) - k) / 60:.0f} min left)", flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
Z = torch.cat(Zl)
assert torch.isfinite(Z).all() and len(Z) == len(rows)
torch.save({"names": [r[0] for r in rows], "grades": torch.tensor([r[1] for r in rows]), "low": torch.tensor([r[2] for r in rows]),
            "flip": torch.tensor([r[3] for r in rows]), "fwd": torch.tensor([r[4] for r in rows]), "z_low": Z, "map": torch.cat(Mp), "args": vars(a)}, a.out)
print(f"[pairs] saved {a.out}: {len(rows)} rows ({os.path.getsize(a.out) / 1e6:.0f} MB)")
