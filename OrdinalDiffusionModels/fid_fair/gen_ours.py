r"""Generate images of ONE grade from OUR v3 rectified-flow model, from pure noise.

This is the paper's FID setting: new random eyes per grade, no source image, so the
counterfactual samplers (Heun inversion etc.) are NOT used here. 50 Euler steps,
CFG 4, exactly what `RectifiedFlowSampler.sample` does with tau_start = 1.

    python fid_fair/gen_ours.py --grade 3 --n 2000
    python fid_fair/gen_ours.py --grade 3 --n 2000            # re-run = resume

Output: out/fid_fair/ours_v3/<grade>/<index>.png. Already-written indices are
skipped, so a job that hits its time limit can simply be submitted again. Each
batch has its own seed (seed, grade, first index), so a resumed run gives the same
images as an uninterrupted one.
"""
import argparse
import os
import sys
import time

import torch
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ori.rf_sampler import RectifiedFlowSampler  # noqa: E402
from sample_rf import RFSampler, denormalize     # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--grade", type=int, required=True, choices=range(5))
ap.add_argument("--n", type=int, default=2000, help="images for this grade (paper: 10,000)")
ap.add_argument("--exp", default="model_weights/RF_v3")
ap.add_argument("--out", default="out/fid_fair/ours_v3")
ap.add_argument("--cfg", type=float, default=4.0)
ap.add_argument("--steps", type=int, default=50)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--seed", type=int, default=1234)
a = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

S = RFSampler(exp_path=a.exp, cfg_scale=a.cfg, num_steps=a.steps)
assert S.retfound_encoder is None, "expected the v3 model (no structure encoder)"
rf = RectifiedFlowSampler(model=S.model, vae=S.vae, num_steps=a.steps, cfg_scale=a.cfg,
                          timestep_scale=S.timestep_scale)
dev = S.device

out_dir = os.path.join(a.out, str(a.grade))
os.makedirs(out_dir, exist_ok=True)
done = {int(f[:-4]) for f in os.listdir(out_dir) if f.endswith(".png")}
print(f"[gen_ours] grade {a.grade}: {len(done)}/{a.n} already done | cfg {a.cfg} steps {a.steps}",
      flush=True)

t0 = time.time()
for start in range(0, a.n, a.batch):
    idx = list(range(start, min(start + a.batch, a.n)))
    if all(i in done for i in idx):
        continue
    torch.manual_seed(a.seed * 1_000_003 + a.grade * 100_003 + start)
    labels = torch.full((len(idx),), float(a.grade), device=dev)
    with torch.no_grad():
        z = rf.sample(labels, None, dev)                  # pure noise, tau 1 -> 0
        img = denormalize(S.vae.decoder(z)).clamp(0, 1)
    for i, im in zip(idx, img):
        save_image(im, os.path.join(out_dir, f"{i:05d}.png"))
    el = time.time() - t0
    print(f"  {idx[-1] + 1}/{a.n}  ({el / 60:.1f} min)", flush=True)

print(f"[gen_ours] grade {a.grade} done -> {out_dir}", flush=True)
