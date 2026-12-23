r"""Generate images of ONE grade from the PAPER'S released model (berenslab, Zenodo 18781460).

Run it from the upstream checkout (~/upstream_ODM), NOT from this repo: both
packages are called `ori`, and their `sample.Sampler` loads its VAE from a path
relative to that checkout. The script puts the upstream `src/` first on sys.path and
stops if Python still picks up our `ori`.

    cd ~/upstream_ODM
    python ~/BMP-project/OrdinalDiffusionModels/fid_fair/gen_paper.py --grade 3 --n 2000
    python .../gen_paper.py --grade 3 --n 2000 --fixed_w        # constant guidance, see below
    python .../gen_paper.py --check                              # copy == their code? then exit

Default = their released code path, unchanged: `Sampler._sample_batch(..., "ddim")`,
100 DDIM steps, pure noise, structure zeroed and masked (the release never feeds a
structure embedding at sampling time). That release ramps the guidance weight
linearly from w at t=T down to 0.5 at t=0.

--fixed_w uses a copy of their DDIM loop with ONE change: the guidance weight stays
at w for every step, as the paper text describes ("(w_c, w_s) = (4.0, 0.0) for
unconditional structural generation"). `--check` runs the copy in ramp mode next to
their function on the same seed and prints the max difference (should be 0).

Output: out/fid_fair/paper_<model>_gw<w>[_fixed]/<grade>/<index>.png (resumable).
"""
import argparse
import os
import sys
import time

UP = os.getcwd()
sys.path[:0] = [UP, os.path.join(UP, "src")]

import torch                                   # noqa: E402
from torchvision.utils import save_image       # noqa: E402

import ori                                     # noqa: E402
if not os.path.abspath(ori.__file__).startswith(os.path.join(UP, "src")):
    raise SystemExit(f"imported the wrong `ori` ({ori.__file__}); run this from ~/upstream_ODM")
from ori.training import NoiseScheduler        # noqa: E402
from sample import Sampler, denormalize        # noqa: E402  (their sample.py)

ap = argparse.ArgumentParser()
ap.add_argument("--grade", type=int, choices=range(5))
ap.add_argument("--n", type=int, default=2000, help="images for this grade (paper: 10,000)")
ap.add_argument("--model", default="equistruct", help="folder under model_weights/diffusion/")
ap.add_argument("--guide_w", type=float, default=4.0)
ap.add_argument("--fixed_w", action="store_true", help="constant guidance instead of the 0.5 ramp")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--out", default=None)
ap.add_argument("--check", action="store_true", help="verify the DDIM copy against theirs, then exit")
a = ap.parse_args()
if a.grade is None and not a.check:
    ap.error("--grade is required unless --check")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

exp = f"model_weights/diffusion/{a.model}"
S = Sampler(exp, guide_w=a.guide_w)
dev = S.device

# Their Sampler loads with strict=False and says nothing; show what did not match.
ck_dir = os.path.join(exp, "checkpoints")
ck = torch.load(os.path.join(ck_dir, [f for f in os.listdir(ck_dir) if f.endswith(".pt")][0]),
                map_location="cpu")
mk = set(S.model.state_dict())
print(f"[gen_paper] {a.model}: missing keys {sorted(mk - set(ck)) or 'none'} | "
      f"unexpected keys {sorted(set(ck) - mk) or 'none'}", flush=True)
print(f"[gen_paper] cfg.model: {dict(S.cfg.model)}", flush=True)
del ck


def ddim_copy(labels, guide_w, ramp=True):
    """Their DDIM branch of Sampler._sample_batch, line for line; ramp=False keeps w fixed."""
    x_i = torch.randn((len(labels), 4, S.cfg.data.image_resolution // 4,
                       S.cfg.data.image_resolution // 4), device=dev)
    labels = labels.to(dev)
    labels_in = labels.repeat(2)
    context_mask = torch.zeros_like(labels, dtype=torch.float).to(dev).repeat(2)
    context_mask[labels.size(0):] = 1
    structure = torch.zeros((len(labels_in), 1024), device=dev)
    structure_mask = torch.ones_like(context_mask, dtype=torch.float).to(dev)
    NS = NoiseScheduler(S.cfg)
    NS.to(dev)
    T = NS.timesteps - 1
    start_w = 0.5
    with torch.no_grad():
        ddim_timesteps = torch.linspace(0, T, 100, device=dev).long()
        for i in reversed(range(len(ddim_timesteps))):
            t = ddim_timesteps[i]
            t_prev = ddim_timesteps[i - 1] if i > 0 else 0
            t_in = torch.full((len(labels),), t, device=dev).repeat(2)
            x_in = x_i.repeat(2, 1, 1, 1)
            eps = S.model(x_in, labels_in, t_in, context_mask, structure, structure_mask)
            if S.cfg.model.name == "DiT":
                eps = eps[:, :4, :, :]
            eps_cond, eps_uncond = eps.chunk(2, dim=0)
            w_t = start_w + (t / T) * (guide_w - start_w) if ramp else guide_w
            eps_g = eps_uncond + w_t * (eps_cond - eps_uncond)
            ah_t = NS.alpha_hats[t]
            ah_prev = NS.alpha_hats[t_prev] if t_prev > 0 else torch.tensor(1.0).to(dev)
            x0 = (x_i - (1 - ah_t).sqrt() * eps_g) / ah_t.sqrt()
            x_i = ah_prev.sqrt() * x0 + (1 - ah_prev).sqrt() * eps_g
        x_i = S.vae.decoder(x_i)
    return denormalize(x_i)


if a.check:
    lab = torch.tensor([0.0, 4.0])
    torch.manual_seed(7)
    theirs = S._sample_batch(lab, lab, a.guide_w, "ddim")
    torch.manual_seed(7)
    mine = ddim_copy(lab, a.guide_w, ramp=True)
    print(f"[check] max |their DDIM - copy| = {(theirs - mine).abs().max().item():.3e}", flush=True)
    sys.exit(0)

tag = f"paper_{a.model}_gw{a.guide_w}" + ("_fixed" if a.fixed_w else "")
out_dir = os.path.join(a.out or os.path.join("out", "fid_fair", tag), str(a.grade))
os.makedirs(out_dir, exist_ok=True)
done = {int(f[:-4]) for f in os.listdir(out_dir) if f.endswith(".png")}
print(f"[gen_paper] grade {a.grade}: {len(done)}/{a.n} already done | {tag}", flush=True)

t0 = time.time()
for start in range(0, a.n, a.batch):
    idx = list(range(start, min(start + a.batch, a.n)))
    if all(i in done for i in idx):
        continue
    torch.manual_seed(a.seed * 1_000_003 + a.grade * 100_003 + start)
    labels = torch.full((len(idx),), float(a.grade))
    if a.fixed_w:
        img = ddim_copy(labels, a.guide_w, ramp=False)
    else:
        img = S._sample_batch(labels, labels, a.guide_w, "ddim")   # their code, unchanged
    for i, im in zip(idx, img.clamp(0, 1)):
        save_image(im, os.path.join(out_dir, f"{i:05d}.png"))
    print(f"  {idx[-1] + 1}/{a.n}  ({(time.time() - t0) / 60:.1f} min)", flush=True)

print(f"[gen_paper] grade {a.grade} done -> {os.path.abspath(out_dir)}", flush=True)
