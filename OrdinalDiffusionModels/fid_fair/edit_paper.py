r"""The PAPER'S released model (Schmidt et al., berenslab/OrdinalDiffusionModels, equistruct) as an
EDITOR of our 1000 test eyes, so its counterfactuals are scored exactly like ours.

Run it from the upstream checkout (~/upstream_ODM), like gen_paper.py: both packages are called
`ori`, and their Sampler loads its VAE relative to that checkout.

    cd ~/upstream_ODM
    P=~/BMP-project/OrdinalDiffusionModels
    python $P/fid_fair/edit_paper.py --selftest                                   # checks only
    python $P/fid_fair/edit_paper.py --protocol inversion --limit 4               # 4 eyes, quick look
    python $P/fid_fair/edit_paper.py --protocol inversion --part 0 --nparts 2     # one half

Three protocols, all with the paper's published guidance (Sec. 3) and structure from the source
image through THEIR encoder, exactly as their training step computes it:
    eps = e(z,t) + w_c * (e(z,t,c) - e(z,t)) + w_s * (e(z,t,s) - e(z,t)),   (w_c, w_s) = (7.0, 1.5)
  noise     : start from pure noise (the paper's "structure-preserving synthesis"); the same noise for
              all five targets of a source, so only the label differs between them.
  sdedit    : noise the source latent to the DDPM step with the same signal-to-noise ratio as
              rectified-flow tau (0.8 -> t ~524), then the same guided DDIM down to 0.
  inversion : deterministic DDIM inversion of the source latent (source grade + structure, no guidance,
              e(z,t,c_src,s)) up to that step, then the guided DDIM down with the target grade. This is
              the same editing algorithm as ours (Heun inversion at tau 0.8), on their backbone, so it
              isolates the model from the editing method.
DDIM grid: their 100 timesteps (0..999). At tau 0.8 inversion + generation use ~52 + 52 steps
(our Heun 0.8 uses 25 + 25 steps x 2 model calls: similar compute).

Output: <out>/<target grade>/<source image_name>.png + sources.csv (same layout as gen_cf_ours.py)
Default --out: ~/BMP-project/OrdinalDiffusionModels/out/bench/paper_<protocol>[_tau<t>]_wc<wc>_ws<ws>
Caveat: the paper's model was trained on ~127k EyePACS images, which very probably include these eyes.
"""
import argparse
import hashlib
import math
import os
import sys
import time

UP = os.getcwd()
sys.path[:0] = [UP, os.path.join(UP, "src")]
import ori  # noqa: E402

if not os.path.abspath(ori.__file__).startswith(os.path.join(UP, "src")):
    raise SystemExit(f"imported the wrong `ori` ({ori.__file__}); run this from ~/upstream_ODM")
import pandas as pd                                    # noqa: E402
import torch                                           # noqa: E402
from PIL import Image                                  # noqa: E402
from torchvision.transforms import v2                  # noqa: E402
from torchvision.utils import save_image               # noqa: E402

from ori.models.encoder import encoder                 # noqa: E402  THEIR structure encoder
from ori.training import NoiseScheduler                # noqa: E402  THEIR noise schedule
from sample import Sampler, denormalize                # noqa: E402  THEIR sampler

MEAN = [0.3704248070716858, 0.2282254546880722, 0.13915641605854034]
STD = [0.23381589353084564, 0.1512117236852646, 0.09653093665838242]
GRADES = [0, 1, 2, 3, 4]
BMP = os.path.expanduser("~/BMP-project/OrdinalDiffusionModels")

ap = argparse.ArgumentParser()
ap.add_argument("--protocol", choices=["noise", "sdedit", "inversion"], default="inversion")
ap.add_argument("--tau", type=float, default=0.8, help="RF-scale noise level for sdedit / inversion")
ap.add_argument("--w_c", type=float, default=7.0, help="label guidance (paper: 7.0)")
ap.add_argument("--w_s", type=float, default=1.5, help="structure guidance (paper: 1.5)")
ap.add_argument("--model", default="equistruct")
ap.add_argument("--sources", default=f"{BMP}/out/fid_fair/cf_sources_v1.csv")
ap.add_argument("--per_grade", type=int, default=200)
ap.add_argument("--csv", default=f"{BMP}/dataset/processed_images_metadata.csv")
ap.add_argument("--root", default=f"{BMP}/dataset/processed_images/")
ap.add_argument("--batch", type=int, default=8, help="sources per batch (x5 targets x3 branches)")
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--nparts", type=int, default=1)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--selftest", action="store_true", help="run the checks and exit")
ap.add_argument("--skip_selftest", action="store_true")
a = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

exp = os.path.join("model_weights", "diffusion", a.model)
S = Sampler(exp, guide_w=4.0)
dev = S.device
ck = [f for f in os.listdir(os.path.join(exp, "checkpoints")) if f.endswith(".pt")][0]
S.model.load_state_dict(torch.load(os.path.join(exp, "checkpoints", ck), map_location=dev), strict=True)
S.model.eval()
NS = NoiseScheduler(S.cfg).to(dev)
T = NS.timesteps - 1
ts = torch.linspace(0, T, 100, device=dev).long()          # their ddim_timesteps
enc = encoder(pretrained=False)
enc.load_state_dict(torch.load("model_weights/ENC/checkpoints/model.pt", map_location="cpu"), strict=True)
enc.to(dev).eval()
print(f"[paper-edit] {a.model}: strict load OK | ordinal_input={S.cfg.model.ordinal_input} "
      f"use_structure={S.cfg.model.use_structure} | protocol {a.protocol} tau {a.tau} "
      f"w_c {a.w_c} w_s {a.w_s}", flush=True)


def start_index(tau):
    """Noisiest DDIM grid index whose alpha_hat is not noisier than RF tau (same signal/noise)."""
    r = (1 - tau) / tau
    target = r * r / (1 + r * r)
    return int((NS.alpha_hats[ts] >= target).nonzero().max())


@torch.no_grad()
def eps(x, lab, t, lmask, s, smask):
    return S.model(x, lab, t, lmask, s, smask)[:, :4]          # learn_sigma: first 4 channels


@torch.no_grad()
def guided_eps(x, labels, t, s):
    """Paper Sec. 3: e00 + w_c (e_c0 - e00) + w_s (e_0s - e00); branches [label only | structure only | none]."""
    B = len(labels)
    lab = labels.repeat(3)
    tt = torch.full((3 * B,), int(t), device=dev)
    lm = torch.cat([torch.zeros(B), torch.ones(B), torch.ones(B)]).to(dev)
    sm = torch.cat([torch.ones(B), torch.zeros(B), torch.ones(B)]).to(dev)
    e = eps(x.repeat(3, 1, 1, 1), lab, tt, lm, s.repeat(3, 1), sm)
    e_c0, e_0s, e_00 = e.chunk(3)
    return e_00 + a.w_c * (e_c0 - e_00) + a.w_s * (e_0s - e_00)


@torch.no_grad()
def cond_eps(x, labels, t, s):
    """No guidance: label and structure both on (used for the inversion)."""
    B = len(labels)
    return eps(x, labels, torch.full((B,), int(t), device=dev), torch.zeros(B, device=dev), s,
               torch.zeros(B, device=dev))


def ddim_move(x, e, ah_t, ah_n):
    """Deterministic DDIM update between noise levels alpha_hat = ah_t -> ah_n (either direction)."""
    x0 = (x - (1 - ah_t).sqrt() * e) / ah_t.sqrt()
    return ah_n.sqrt() * x0 + (1 - ah_n).sqrt() * e


@torch.no_grad()
def generate(x, labels, s, start_i, guided=True):
    """Their DDIM loop from grid index start_i down to 0, step for step (incl. its last step at t = 0:
    alpha_hat[t] for the current step always, alpha_hat = 1 once t_prev reaches 0); fixed weights."""
    one = torch.tensor(1.0, device=dev)
    for i in reversed(range(start_i + 1)):
        t = ts[i]
        t_prev = ts[i - 1] if i > 0 else 0
        e = guided_eps(x, labels, t, s) if guided else cond_eps(x, labels, t, s)
        x = ddim_move(x, e, NS.alpha_hats[t], NS.alpha_hats[t_prev] if t_prev > 0 else one)
    return x


@torch.no_grad()
def invert(z0, labels, s, start_i):
    """DDIM inversion of a clean latent (alpha_hat = 1) up the same grid to ts[start_i]: the reverse of
    generate's steps i = start_i .. 1 (conditional eps, no guidance)."""
    x = z0
    ah_cur = torch.tensor(1.0, device=dev)
    t_cur = 0
    for i in range(1, start_i + 1):
        t_next = ts[i]
        x = ddim_move(x, cond_eps(x, labels, t_cur, s), ah_cur, NS.alpha_hats[t_next])
        ah_cur, t_cur = NS.alpha_hats[t_next], t_next
    return x


tf = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=MEAN, std=STD)])
meta = pd.read_csv(a.csv).set_index("image_name")


def load(names):
    ims = []
    for n in names:
        im = Image.open(a.root + meta.at[n, "image_path"]).convert("RGB")
        assert im.size == (256, 256), f"{n}: {im.size}"
        ims.append(tf(im))
    return torch.stack(ims).to(dev)


@torch.no_grad()
def structure(x):
    return enc.embedding(enc.base_model(x).flatten(1))            # == their training step


def psnr(a_, b_):
    return 10 * math.log10(1.0 / ((a_ - b_) ** 2).mean().item())


src = pd.read_csv(a.sources)
src = src[src.groupby("grade").cumcount() < a.per_grade].reset_index(drop=True)

# ---- checks ------------------------------------------------------------------------------------
if not a.skip_selftest or a.selftest:
    # 1. our DDIM step reproduces their released sampler (ramped guidance, structure masked)
    lab = torch.tensor([0., 4.], device=dev)
    torch.manual_seed(7)
    ref = S._sample_batch(lab.cpu(), torch.full((2,), 0.8), 4.0, "ddim")
    torch.manual_seed(7)
    x = torch.randn((2, 4, 64, 64), device=dev)
    for i in reversed(range(len(ts))):
        t = ts[i]
        t_prev = ts[i - 1] if i > 0 else 0
        w_t = 0.5 + (t / T) * (4.0 - 0.5)
        e = eps(x.repeat(2, 1, 1, 1), lab.repeat(2), torch.full((4,), int(t), device=dev),
                torch.tensor([0., 0., 1., 1.], device=dev), torch.zeros(4, 1024, device=dev),
                torch.ones(4, device=dev))
        e_c, e_u = e.chunk(2)
        x = ddim_move(x, e_u + w_t * (e_c - e_u), NS.alpha_hats[t],
                      NS.alpha_hats[t_prev] if t_prev > 0 else torch.tensor(1.0, device=dev))
    mine = denormalize(S.vae.decoder(x))
    d = (ref - mine).abs().max().item()
    print(f"[selftest] DDIM step vs their Sampler._sample_batch: max|diff| = {d:.3g}", flush=True)
    assert d < 1e-4, "DDIM step does not reproduce the released sampler"
    # 2. inversion round trip without guidance should return close to the VAE reconstruction
    v = src.iloc[:2]
    xs = load(v["image_name"])
    z0, _ = S.vae.encoder(xs)
    s = structure(xs)
    labs = torch.tensor(v["grade"].values, dtype=torch.float32, device=dev)
    k = start_index(a.tau)
    zT = invert(z0, labs, s, k)
    zr = generate(zT, labs, s, k, guided=False)
    rec = denormalize(S.vae.decoder(z0)).clamp(0, 1)
    out = denormalize(S.vae.decoder(zr)).clamp(0, 1)
    print(f"[selftest] tau {a.tau} -> DDPM t {int(ts[k])} (grid index {k}); inversion round trip vs VAE "
          f"reconstruction: PSNR {psnr(out, rec):.2f} dB (2 eyes)", flush=True)
    if a.selftest:
        sys.exit(0)

# ---- edit ----------------------------------------------------------------------------------------
tag = f"paper_{a.protocol}" + ("" if a.protocol == "noise" else f"_tau{a.tau:g}") + f"_wc{a.w_c:g}_ws{a.w_s:g}"
out_root = a.out or os.path.join(BMP, "out", "bench", tag)
for g in GRADES:
    os.makedirs(os.path.join(out_root, str(g)), exist_ok=True)
if a.part == 0:
    src.to_csv(os.path.join(out_root, "sources.csv"), index=False)
mine_df = src.iloc[a.part::a.nparts].reset_index(drop=True)
if a.limit:
    mine_df = mine_df.iloc[:a.limit]
done = lambda n: all(os.path.exists(os.path.join(out_root, str(t), f"{n}.png")) for t in GRADES)
todo = mine_df[[not done(n) for n in mine_df["image_name"]]].reset_index(drop=True)
k = len(ts) - 1 if a.protocol == "noise" else start_index(a.tau)
print(f"[paper-edit] part {a.part}/{a.nparts}: {len(mine_df)} sources, {len(todo)} to do, start t = "
      f"{int(ts[k])} -> {out_root}", flush=True)


def seed_of(name):
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16)


t0 = time.time()
for i in range(0, len(todo), a.batch):
    b = todo.iloc[i:i + a.batch]
    B = len(b)
    with torch.no_grad():
        x = load(b["image_name"])
        z0, _ = S.vae.encoder(x)
        s = structure(x)
        if a.protocol == "inversion":
            start = invert(z0, torch.tensor(b["grade"].values, dtype=torch.float32, device=dev), s, k)
        else:
            noise = torch.stack([torch.randn(4, 64, 64, generator=torch.Generator().manual_seed(seed_of(n)))
                                 for n in b["image_name"]]).to(dev)
            if a.protocol == "noise":
                start = noise
            else:
                ah = NS.alpha_hats[ts[k]]
                start = ah.sqrt() * z0 + (1 - ah).sqrt() * noise
        tgt = torch.tensor(GRADES, dtype=torch.float32, device=dev).repeat_interleave(B)
        z = generate(start.repeat(len(GRADES), 1, 1, 1), tgt, s.repeat(len(GRADES), 1), k)
        img = denormalize(S.vae.decoder(z)).clamp(0, 1).view(len(GRADES), B, 3, 256, 256)
    for t in GRADES:
        for n, im in zip(b["image_name"], img[t]):
            save_image(im, os.path.join(out_root, str(t), f"{n}.png"))
    el = time.time() - t0
    kk = i + B
    print(f"  {kk}/{len(todo)} sources ({el / 60:.1f} min, ~{el / kk * (len(todo) - kk) / 60:.0f} min left)",
          flush=True)
print(f"[paper-edit] part {a.part} done -> {out_root}", flush=True)
