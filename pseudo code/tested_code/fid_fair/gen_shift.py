r"""Edit eyes with v3 or a model from train_rf_shift.py. Output has the same format as gen_cf_acq.py, so all scoring scripts work.

--mode edit   the usual edit (Heun inversion with the source grade, then the target grade with CFG): plans P2, P4, P5, and v3 itself.
              --clf <latent_grader.pt> --clf_scale S adds plan P3 (ordinal guidance) to the second half.
--mode add    plan P1: UPWARD edits only, with the source eye as extra input channels. All other targets are copied from --base
              (v3's own edits), because removing disease already works.
              --start noise   from pure noise (the source enters only through the extra channels)
              --start inv     from the inverted source at --tau (keeps the eye more closely)
--mode via    plan P6, the detour: eye -> DR4 -> target, for upward edits to a grade below DR4. v3 makes DR4 well and removes disease
              well, so both steps are ones it can do. The DR4 step and all other targets are taken from --base if it holds the eyes.

    python fid_fair/gen_shift.py --ckpt $W/pair/ema.pt --mode add --start inv --cfg 2 --out out/bench/pair --bf16 1
    python fid_fair/gen_shift.py --clf out/gradeshift/latent_grader.pt --clf_scale 2 --cfg 3 --out out/bench/v3_ord2 --bf16 1
    python fid_fair/gen_shift.py --mode via --cfg 3 --out out/bench/via4 --bf16 1
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from encode_latents import CSV, DEV, IMG, encode, load_vae, read         # noqa: E402  (moves to the project root)
from ori.acq import sharpness                                            # noqa: E402
from ori.models.dit_shift import dit_shift_from_v3, load_shift           # noqa: E402
from ori.visible import looks_like_label                                 # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="model_weights/RF_v3")
ap.add_argument("--ckpt", default=None, help="ema.pt from train_rf_shift.py; empty = v3 itself")
ap.add_argument("--out", required=True)
ap.add_argument("--mode", choices=["edit", "add", "via"], default="edit")
ap.add_argument("--start", choices=["noise", "inv"], default="inv")
ap.add_argument("--base", default="out/bench/v3_inversion/latents_cfg3.pt", help="--mode add / via: where the other targets come from")
ap.add_argument("--do", nargs="+", default=[f"{s}{t}" for t in range(5) for s in range(t)], help="--mode add / via: the upward edits that "
                "are made the new way, as source grade + target grade, e.g. 02 12 03 13; all others stay as in --base")
ap.add_argument("--via", type=int, default=4, help="--mode via: the grade the detour goes over")
ap.add_argument("--cfg2", type=float, default=None, help="--mode via: CFG of the way back down (default: --cfg)")
ap.add_argument("--tau2", type=float, default=None, help="--mode via: noise level of the way back down (default: --tau)")
ap.add_argument("--cfg", type=float, default=3.0)
ap.add_argument("--tau", type=float, default=0.8)
ap.add_argument("--steps", type=int, default=25)
ap.add_argument("--sig", type=float, default=0.1, help="--mode add: noise mixed into the source input (trained with 0-0.8)")
ap.add_argument("--cured", type=int, default=0, help="--mode add, trace test: the source is v3's DR0 edit (from --base) of a diseased "
                "eye instead of a photo; compare the reaction with truly healthy eyes in quick_shift.py --trace")
ap.add_argument("--visible", type=int, nargs="+", default=[2, 3], help="plan P7 (models trained with --vis_cond): target grades that "
                "are asked for with the flag 'looks like its label'; 9 = never (the built-in control)")
ap.add_argument("--clf", default=None)
ap.add_argument("--clf_scale", type=float, default=0.0)
ap.add_argument("--clf_cap", type=float, default=0.3, help="limit of the push, relative to the model's own velocity")
ap.add_argument("--clf_when", choices=["up", "all"], default="up", help="up = only when disease is added")
ap.add_argument("--sources", default="out/fid_fair/cf_sources_v1.csv", help="CSV with image_name, grade")
ap.add_argument("--per_grade", type=int, default=200)
ap.add_argument("--source_grades", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--targets", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="fewer targets for quick tests; the others stay zero")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--bf16", type=int, default=0)
ap.add_argument("--tiny", type=int, default=0, help="random 2-block model, for tests")
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

cfg = OmegaConf.load(f"{a.exp}/hparams.yaml").cfg
hp = OmegaConf.to_container(cfg.model)
if a.tiny:
    hp.update(hidden_size=192, depth=2, num_heads=3)
torch.manual_seed(0)
v3 = None
if not a.tiny and (a.ckpt is None or torch.load(a.ckpt, map_location="cpu", weights_only=False)["only_new"]):
    v3 = torch.load(f"{a.exp}/checkpoints/model.pt", map_location="cpu")
model = (load_shift(a.ckpt, hp, v3) if a.ckpt else dit_shift_from_v3(hp, v3)).to(DEV).eval().requires_grad_(False)
del v3
assert a.mode != "add" or model.src_cond, "--mode add needs a model trained with --pairs"
clf = None
if a.clf and a.clf_scale:
    from ori.models.latent_grader import LatentGrader, guidance_velocity
    ck = torch.load(a.clf, map_location="cpu")
    clf = LatentGrader(ck["ch"]).to(DEV).eval().requires_grad_(False)
    clf.load_state_dict(ck["sd"])


def velocity(z, g, tau, w, acq, src=None, sig=0.0, g_src=None, vis=None):
    """w = 1: the conditional velocity only. The source and the sharpness stay on in both guidance branches."""
    B = len(z)
    k = 1 if w == 1 else 2
    mask = torch.cat([torch.zeros(B, device=DEV), torch.ones(B, device=DEV)])[:k * B]
    kw = {}
    if model.use_acq:
        kw["acq"] = acq.repeat(k)
    if model.vis_cond and vis is not None:                         # the null half drops the flag by itself
        kw.update(vis=vis.repeat(k), vis_mask=(vis == 0).float().repeat(k))
    if src is not None:
        kw.update(src=src.repeat(k, 1, 1, 1), src_sig=torch.full((k * B,), sig, device=DEV))
    with torch.no_grad(), torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=bool(a.bf16)):
        v = model(z.repeat(k, 1, 1, 1), g.repeat(k), torch.full((k * B,), tau * 999.0, device=DEV), mask, None, None, **kw).float()
    out = v if k == 1 else v[B:] + w * (v[:B] - v[B:])
    if clf is not None and g_src is not None:                      # P3, only in the generation half
        push = guidance_velocity(clf, z, tau, g, a.clf_scale, v[-B:], a.clf_cap)
        out = out + (push if a.clf_when == "all" else push * (g > g_src).float().view(-1, 1, 1, 1))
    return out


def heun(z, t_from, t_to, g, w, acq, **kw):
    ts = torch.linspace(t_from, t_to, a.steps + 1).tolist()
    for t0, t1 in zip(ts[:-1], ts[1:]):
        v0 = velocity(z, g, t0, w, acq, **kw)
        z = z + (t1 - t0) * 0.5 * (v0 + velocity(z + (t1 - t0) * v0, g, t1, w, acq, **kw))
    return z


def noise(names, salt=""):
    """Reproducible noise per eye, independent of batch size and order."""
    seed = lambda n: int(hashlib.md5((salt + n).encode()).hexdigest()[:8], 16)
    return torch.stack([torch.randn(4, 64, 64, generator=torch.Generator().manual_seed(seed(n))) for n in names]).to(DEV)


cfg2, tau2, has_base = a.cfg if a.cfg2 is None else a.cfg2, a.tau2 or a.tau, False
ask = lambda q, t: torch.full_like(q, 1.0 if t in a.visible else 0.0)            # P7: +1 = "must look like the target", 0 = flag dropped
chosen = lambda gs, t: torch.tensor([f"{int(s)}{t}" in a.do for s in gs.tolist()], device=gs.device)      # per eye: is this edit made here?
src = pd.read_csv(a.sources)
src = src[(src.groupby("grade").cumcount() < a.per_grade) & src.grade.isin(a.source_grades)].reset_index(drop=True)
meta, vae = pd.read_csv(CSV).set_index("image_name"), load_vae()
names, G = list(src.image_name), torch.tensor(src.grade.values)
Z, S, Z_IN, t0 = torch.zeros(5, len(names), 4, 64, 64, dtype=torch.float16), torch.zeros(len(names)), [], time.time()
if a.mode != "edit":
    base = torch.load(a.base, map_location="cpu", weights_only=False)
    where = {n: i for i, n in enumerate(base["names"])}
    if a.cured:                                                    # keep the diseased eyes, take their cured version as the source
        names = [n for n, g in zip(names, G.tolist()) if g >= 2]
        G, S = torch.zeros(len(names), dtype=torch.long), torch.zeros(len(names))
        Z = torch.zeros(5, len(names), 4, 64, 64, dtype=torch.float16)
        CURED = base["z"][0, [where[n] for n in names]]
    elif all(n in where for n in names):
        Z[:], has_base = base["z"][:, [where[n] for n in names]], True
    else:
        print("[gen] --base does not hold these eyes: targets <= source grade stay zero, look only at upward edits", flush=True)
for i in range(0, len(names), a.batch):
    b, gs = names[i:i + a.batch], G[i:i + a.batch].float().to(DEV)
    files = [IMG + meta.image_path[n] for n in b]
    z0 = (CURED[i:i + len(b)] if a.cured else encode(vae, files, bs=8)[0]).to(DEV).float()
    Z_IN.append(z0.half().cpu())
    acq = sharpness(torch.stack([read(f) for f in files]), normalized=False).to(DEV)
    S[i:i + len(b)] = acq.cpu()
    own = torch.as_tensor(looks_like_label(b, gs.cpu().numpy()), device=DEV) if model.vis_cond and not a.cured else torch.zeros_like(gs)
    if a.mode == "edit":
        zt = heun(z0, 0.0, a.tau, gs, 1.0, acq, vis=own)
        for t in a.targets:
            Z[t, i:i + len(b)] = heun(zt, a.tau, 0.0, torch.full_like(gs, t), a.cfg, acq, g_src=gs, vis=ask(gs, t)).half().cpu()
    elif a.mode == "via":
        todo = [t for t in a.targets if t < a.via]                 # reached from above
        j = torch.stack([chosen(gs, t) for t in todo]).any(0)      # eyes with at least one such edit
        if j.any():
            c, over = j.cpu(), torch.full_like(gs[j], a.via)
            if has_base:
                top = Z[a.via, i:i + len(b)][c].to(DEV).float()
            else:                                                  # first step: the usual edit to DR4
                top = heun(heun(z0[j], 0.0, a.tau, gs[j], 1.0, acq[j], vis=own[j]), a.tau, 0.0, over, a.cfg, acq[j], vis=ask(over, a.via))
                Z[a.via, torch.arange(i, i + len(b))[c]] = top.half().cpu()
            zt = heun(top, 0.0, tau2, over, 1.0, acq[j])           # second step: from DR4 down to the target
            for t in todo:
                up = chosen(gs[j], t)
                if up.any():
                    out = heun(zt[up], tau2, 0.0, torch.full_like(gs[j][up], t), cfg2, acq[j][up], vis=ask(over[up], t))
                    Z[t, torch.arange(i, i + len(b))[c][up.cpu()]] = out.half().cpu()
    else:
        s_in = (1 - a.sig) * z0 + a.sig * noise(b, "src")
        kw = dict(src=s_in, sig=a.sig)
        start, zt = (1.0, noise(b)) if a.start == "noise" else (a.tau, heun(z0, 0.0, a.tau, gs, 1.0, acq, vis=own, **kw))
        for t in range(5):                                         # (0->0 and 1->1 are the own-grade control of plan P1)
            up = chosen(gs, t).cpu()
            if up.any() and t in a.targets:
                j = up.to(DEV)
                out = heun(zt[j], start, 0.0, torch.full_like(gs[j], t), a.cfg, acq[j], src=s_in[j], sig=a.sig, g_src=gs[j], vis=ask(gs[j], t))
                Z[t, torch.arange(i, i + len(b))[up]] = out.half().cpu()
    k, el = i + len(b), time.time() - t0
    print(f"  {k}/{len(names)} eyes ({el / 60:.1f} min, ~{el / k * (len(names) - k) / 60:.0f} min left)", flush=True)
os.makedirs(a.out, exist_ok=True)
assert torch.isfinite(Z).all(), "non-finite latents"
out = {"names": names, "grades": G, "z": Z, "acq": S, "args": vars(a)}
if a.mode == "add":
    out["z_in"] = torch.cat(Z_IN)                                  # what was edited, for the trace test
torch.save(out, f"{a.out}/latents_cfg{a.cfg:g}.pt")
json.dump(vars(a), open(f"{a.out}/gen_args.json", "w"), indent=1)
print(f"[gen] saved {a.out}/latents_cfg{a.cfg:g}.pt ({(time.time() - t0) / 60:.1f} min)")
