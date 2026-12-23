r"""Edit the 1000 test eyes to every DR grade with v3 or a fine-tuned DiTAcq (train_rf_acq.py), saving the
edited LATENTS (fp16) so any decoder can render them later, plus optional PNGs.

Sources: the first --per_grade eyes per grade of cf_sources_v1.csv (the same 1000 eyes as every earlier
test-set number). Each source is inverted ONCE and generated to all five targets.

--method
  inversion  (default) Heun (or --solver euler) inversion 0 -> tau with the source grade, w = 1, then
             generation tau -> 0 with the target grade and guidance. Same as gen_cf_ours.py.
  sdedit     z_tau = (1 - tau) z0 + tau * noise (Meng et al. 2022), then the same generation.
  rfinv      RF-Inversion (Rout et al., ICLR 2025): controlled forward ODE 0 -> 1 towards a fixed noise
             draw (gamma), then controlled reverse ODE 1 -> 0 pulled towards the source latent (eta) for
             the first --rf_stop fraction of the steps. Euler, --steps each way.
--guide (what classifier-free guidance pushes; only matters for models trained with sharpness)
  held   (ours) sharpness s of the source in BOTH branches: v(0,s) + w [v(g,s) - v(0,s)]
  none   sharpness dropped everywhere (plain CFG on the grade): v(0,0) + w [v(g,0) - v(0,0)]
  joint  "global" CFG, all conditions on vs all off: v(0,0) + w [v(g,s) - v(0,0)]
  fcfg   factored CFG (Xia et al. 2025): v(0,0) + w [v(g,0) - v(0,0)] + w_s [v(0,s) - v(0,0)]
  The inversion / no-guidance velocity uses (source grade, s) except for `none` (source grade only).
--acq_shift  add this many standard deviations to the held sharpness (controllability check).

    python fid_fair/gen_cf_acq.py --out out/bench/v3_inv_cfg3 --cfg 3 --verify --limit 4      # v3 check
    python fid_fair/gen_cf_acq.py --ckpt $W/acq/ema.pt --out out/bench/acq_held --cfg 3 --guide held

Output: <out>/latents_cfg<c>.pt  {"names", "grades", "z": fp16 (5, N, 4, 64, 64) target-major,
                                  "acq": source sharpness (N,), "args"}  (parts: _part<k>, see --merge)
        <out>/png_cfg<c>/<target>/<name>.png with --png 1 (decoded by --vae)
"""
import argparse
import hashlib
import json
import os
import sys
import time

import pandas as pd
import torch
from omegaconf import OmegaConf
from PIL import Image
from torchvision.transforms import v2
from torchvision.utils import save_image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from ori.acq import sharpness                                # noqa: E402
from ori.models.autoencoder import VAE                       # noqa: E402
from ori.models.dit_acq import dit_acq_from_v3               # noqa: E402
from ori.rf_sampler import RectifiedFlowSampler              # noqa: E402

MEAN = [0.3704248070716858, 0.2282254546880722, 0.13915641605854034]
STD = [0.23381589353084564, 0.1512117236852646, 0.09653093665838242]
GRADES = [0, 1, 2, 3, 4]

def v3_weights(exp):
    """checkpoints/model.pt, or the single .pt there (sample_rf.RFSampler takes the first .pt it finds)."""
    d = os.path.join(exp, "checkpoints")
    p = os.path.join(d, "model.pt")
    if not os.path.exists(p):
        pts = sorted(f for f in os.listdir(d) if f.endswith(".pt"))
        assert len(pts) == 1, f"expected model.pt or exactly one .pt in {d}, found {pts}"
        p = os.path.join(d, pts[0])
    return p


ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="model_weights/RF_v3", help="v3 folder (hparams.yaml, checkpoints/model.pt)")
ap.add_argument("--ckpt", default=None, help="fine-tuned DiTAcq state dict; its meta.json must sit next to it")
ap.add_argument("--out", required=True)
ap.add_argument("--method", choices=["inversion", "sdedit", "rfinv"], default="inversion")
ap.add_argument("--guide", choices=["held", "none", "joint", "fcfg"], default="held")
ap.add_argument("--w_s", type=float, default=1.0, help="sharpness weight for --guide fcfg")
ap.add_argument("--acq_shift", type=float, default=0.0)
ap.add_argument("--cfg", type=float, nargs="+", default=[3.0])
ap.add_argument("--tau", type=float, default=0.8)
ap.add_argument("--steps", type=int, default=25)
ap.add_argument("--solver", choices=["heun", "euler"], default="heun")
ap.add_argument("--rf_gamma", type=float, default=0.5)
ap.add_argument("--rf_eta", type=float, default=0.9)
ap.add_argument("--rf_stop", type=float, default=0.25)
ap.add_argument("--sources", default="out/fid_fair/cf_sources_v1.csv")
ap.add_argument("--per_grade", type=int, default=200)
ap.add_argument("--csv", default="dataset/processed_images_metadata.csv")
ap.add_argument("--root", default="dataset/processed_images/")
ap.add_argument("--vae", default="out/vae_decoder_ft/vae_ft_ema.pt", help="decoder for --png (full VAE state dict)")
ap.add_argument("--png", type=int, default=0)
ap.add_argument("--bf16", type=int, default=0, help="bf16 autocast (faster; default fp32/TF32 like gen_cf_ours)")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--nparts", type=int, default=1)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--verify", action="store_true", help="check the integrator against RectifiedFlowSampler first")
ap.add_argument("--merge", action="store_true", help="merge part files in --out and exit")
a = ap.parse_args()
os.chdir(ROOT)
os.makedirs(a.out, exist_ok=True)


def merge():
    for c in a.cfg:
        parts = sorted(f for f in os.listdir(a.out) if f.startswith(f"latents_cfg{c:g}_part"))
        ds = [torch.load(os.path.join(a.out, f)) for f in parts]
        m = {"names": sum((d["names"] for d in ds), []), "grades": torch.cat([d["grades"] for d in ds]),
             "z": torch.cat([d["z"] for d in ds], 1), "acq": torch.cat([d["acq"] for d in ds]), "args": ds[0]["args"]}
        torch.save(m, os.path.join(a.out, f"latents_cfg{c:g}.pt"))
        print(f"[merge] cfg {c:g}: {len(parts)} parts -> {len(m['names'])} eyes", flush=True)


if a.merge:
    merge()
    sys.exit(0)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cfg = OmegaConf.load(os.path.join(a.exp, "hparams.yaml")).cfg
TS = float(cfg.rectified_flow.timestep_scale) if "rectified_flow" in cfg else 999.0
use_acq = cum = False
if a.ckpt:
    margs = json.load(open(os.path.join(os.path.dirname(a.ckpt), "meta.json")))["args"]
    use_acq, cum = bool(margs["use_acq"]), bool(margs["cumulative"])
    sd = {k: v.float() for k, v in torch.load(a.ckpt, map_location="cpu").items()}
else:
    sd = torch.load(v3_weights(a.exp), map_location="cpu")
model = dit_acq_from_v3(OmegaConf.to_container(cfg.model), sd, use_acq=use_acq, cumulative_grade=cum,
                        input_size=cfg.data.image_resolution // 4).to(dev).eval()
del sd
vae = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])
vae.load_state_dict(torch.load(cfg.vae.checkpoint, map_location="cpu"))   # the encoder v3 was trained with
vae = vae.to(dev).eval()
dec = None
if a.png:
    dec = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])
    dec.load_state_dict(torch.load(a.vae, map_location="cpu"))
    dec = dec.to(dev).eval()
print(f"[gen_acq] model {a.ckpt or 'v3'} use_acq={use_acq} cumulative={cum} | method {a.method} guide {a.guide} "
      f"acq_shift {a.acq_shift:+g} | tau {a.tau} steps {a.steps} solver {a.solver} cfg {a.cfg}", flush=True)

# branches: (label on?, sharpness on?) and how they combine
BRANCHES = {"held": [(1, 1), (0, 1)], "none": [(1, 0), (0, 0)], "joint": [(1, 1), (0, 0)],
            "fcfg": [(1, 0), (0, 1), (0, 0)]}


@torch.no_grad()
def velocity(z, labels, tau, w, acq, inversion=False):
    """Guided velocity at scalar tau. acq: (B,) held sharpness or None. w = 1 -> conditional only."""
    B = z.shape[0]
    if w == 1.0 or inversion:
        br = [(1, 1 if a.guide != "none" else 0)]
    else:
        br = BRANCHES[a.guide]
    k = len(br)
    lab = labels.repeat(k)
    lmask = torch.cat([torch.full((B,), 1.0 - lo, device=dev) for lo, _ in br])
    t = torch.full((k * B,), float(tau) * TS, device=dev)
    if use_acq and acq is not None:
        acq_in = acq.repeat(k)
        amask = torch.cat([torch.full((B,), 1.0 - ao, device=dev) for _, ao in br])
    else:
        acq_in = amask = None
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(a.bf16) and dev.type == "cuda"):
        v = model(z.repeat(k, 1, 1, 1), lab, t, lmask, None, None, acq=acq_in, acq_mask=amask).float()
    vs = v.chunk(k)
    if k == 1:
        return vs[0]
    if a.guide == "fcfg":
        v_g0, v_0s, v_00 = vs
        return v_00 + w * (v_g0 - v_00) + a.w_s * (v_0s - v_00)
    v_c, v_u = vs
    return v_u + w * (v_c - v_u)


def integrate(z, tau_from, tau_to, labels, w, acq, solver, inversion=False):
    taus = torch.linspace(float(tau_from), float(tau_to), a.steps + 1).tolist()
    for i in range(a.steps):
        t0, t1 = taus[i], taus[i + 1]
        v0 = velocity(z, labels, t0, w, acq, inversion)
        if solver == "euler":
            z = z + (t1 - t0) * v0
        else:
            zp = z + (t1 - t0) * v0
            z = z + (t1 - t0) * 0.5 * (v0 + velocity(zp, labels, t1, w, acq, inversion))
    return z


def rf_inversion(z0, g_src, g_tgt, w, acq, y1):
    """RF-Inversion (Rout et al. 2025), Euler both ways; tau = 0 data, 1 noise (our convention)."""
    taus = torch.linspace(0.0, 1.0, a.steps + 1).tolist()
    z = z0
    for i in range(a.steps):                                     # controlled forward ODE -> noise
        t0, t1 = taus[i], taus[i + 1]
        v = velocity(z, g_src, t0, 1.0, acq, inversion=True)
        v = v + a.rf_gamma * ((y1 - z) / (1.0 - t0) - v)
        z = z + (t1 - t0) * v
    n_ctrl = int(round(a.rf_stop * a.steps))
    rtaus = taus[::-1]
    for i in range(a.steps):                                     # controlled reverse ODE -> data
        t0, t1 = rtaus[i], rtaus[i + 1]
        v = velocity(z, g_tgt, t0, w, acq)
        if i < n_ctrl:
            v = v + a.rf_eta * ((z - z0) / t0 - v)
        z = z + (t1 - t0) * v
    return z


def seeded_noise(names):
    return torch.stack([torch.randn(4, 64, 64, generator=torch.Generator().manual_seed(
        int(hashlib.md5(n.encode()).hexdigest()[:8], 16))) for n in names]).to(dev)


src = pd.read_csv(a.sources)
src = src[src.groupby("grade").cumcount() < a.per_grade].reset_index(drop=True)
mine = src.iloc[a.part::a.nparts].reset_index(drop=True)
if a.limit:
    mine = mine.iloc[:a.limit]
meta = pd.read_csv(a.csv).set_index("image_name")
tf = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=MEAN, std=STD)])


def load(names):
    return torch.stack([tf(Image.open(a.root + meta.at[n, "image_path"]).convert("RGB")) for n in names]).to(dev)


def edit(x, names, g_src_list):
    """(B,3,H,W) sources -> {cfg: (5, B, 4, 64, 64) latents}, plus the source sharpness."""
    B = x.shape[0]
    with torch.no_grad():
        z0, _ = vae.encoder(x)
        s_src = sharpness(x)
        held = s_src + a.acq_shift
        g_src = torch.tensor(g_src_list, dtype=torch.float32, device=dev)
        tgt = torch.tensor(GRADES, dtype=torch.float32, device=dev).repeat_interleave(B)
        rep = lambda t: t.repeat(len(GRADES), *([1] * (t.dim() - 1)))
        out = {}
        if a.method == "inversion":
            z_tau = integrate(z0, 0.0, a.tau, g_src, 1.0, held, a.solver, inversion=True)
        elif a.method == "sdedit":
            z_tau = (1 - a.tau) * z0 + a.tau * seeded_noise(names)
        for c in a.cfg:
            if a.method == "rfinv":
                y1 = seeded_noise(names)
                z = rf_inversion(rep(z0), rep(g_src), tgt, c, rep(held), rep(y1))
            else:
                z = integrate(rep(z_tau), a.tau, 0.0, tgt, c, rep(held), a.solver)
            out[c] = z.view(len(GRADES), B, 4, 64, 64)
    return out, s_src


if a.verify and not use_acq and a.method == "inversion":
    v = mine.iloc[:2]
    x = load(v["image_name"])
    mineo, _ = edit(x, list(v["image_name"]), v["grade"].tolist())
    rf = RectifiedFlowSampler(model=model, vae=vae, num_steps=a.steps, cfg_scale=a.cfg[0], timestep_scale=TS)
    with torch.no_grad():
        z0, _ = vae.encoder(x)
        for j, g in enumerate(v["grade"]):
            for c in a.cfg:
                rf.cfg_scale = c
                ref = rf.edit_inversion(z0[j:j + 1].repeat(5, 1, 1, 1), torch.tensor(GRADES, dtype=torch.float32, device=dev),
                                        tau_start=a.tau, source_labels=torch.full((5,), float(g), device=dev),
                                        w_invert=1.0, solver=a.solver)
                print(f"[verify] cfg {c:g} {v['image_name'].iloc[j]}: max |z - edit_inversion| = "
                      f"{(ref - mineo[c][:, j]).abs().max().item():.2e} (latent units)", flush=True)

suffix = "" if a.nparts == 1 else f"_part{a.part}"
res = {c: [] for c in a.cfg}
acqs, t0 = [], time.time()
for i in range(0, len(mine), a.batch):
    b = mine.iloc[i:i + a.batch]
    B = len(b)
    out, s_src = edit(load(b["image_name"]), list(b["image_name"]), b["grade"].tolist())
    acqs.append(s_src.cpu())
    for c in a.cfg:
        res[c].append(out[c].half().cpu())
        if a.png:
            with torch.no_grad():
                img = torch.cat([dec.decoder(ch) for ch in out[c].reshape(-1, 4, 64, 64).split(4 * B)])
                img = (img * torch.tensor(STD, device=dev).view(1, 3, 1, 1)
                       + torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)).clamp(0, 1).view(len(GRADES), B, 3, 256, 256)
            for t in GRADES:
                d = os.path.join(a.out, f"png_cfg{c:g}", str(t))
                os.makedirs(d, exist_ok=True)
                for n, im in zip(b["image_name"], img[t]):
                    save_image(im, os.path.join(d, f"{n}.png"))
    k = i + B
    el = time.time() - t0
    print(f"  {k}/{len(mine)} sources ({el / 60:.1f} min, ~{el / k * (len(mine) - k) / 60:.0f} min left)", flush=True)

for c in a.cfg:
    torch.save({"names": list(mine["image_name"]), "grades": torch.tensor(mine["grade"].values),
                "z": torch.cat(res[c], 1), "acq": torch.cat(acqs), "args": vars(a)},
               os.path.join(a.out, f"latents_cfg{c:g}{suffix}.pt"))
print(f"[gen_acq] done -> {a.out} ({(time.time() - t0) / 60:.1f} min)", flush=True)
