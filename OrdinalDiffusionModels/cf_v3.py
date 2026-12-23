r"""Counterfactuals from the v3 rectified-flow model for ONE fundus image.

    python cf_v3.py --image myinput/39457_left.png --source_grade 2
    python cf_v3.py --image myinput/raw_photo.jpg  --source_grade 0 --method inv_heun --tau 1.0

Default method = Heun inversion at tau 0.8, the best setting in eval job 692 and the
DeepDRiD test (job 694). Raw camera photos are cropped to the fundus and resized
exactly like the training data (prep_source.py), so any .jpg/.png can be passed.

Methods (all CFG 4, no structure encoder -- v3 has none):
  inv_heun     Heun inversion with the source grade, then Heun generation (recommended)
  flowedit_hi  FlowEdit, source CFG 4 -> target CFG 10
  sdedit       random noise to tau, then Euler generation (baseline)

Writes <out_dir>/<name>_source.png and <name>_to_DR{g}.png for each target grade.
"""
import argparse
import os

import torch
from PIL import Image
from torchvision.transforms import v2
from torchvision.utils import save_image

from ori.rf_sampler import RectifiedFlowSampler
from prep_source import preprocess
from sample_rf import RFSampler, denormalize

MEAN = [0.3704248070716858, 0.2282254546880722, 0.13915641605854034]
STD = [0.23381589353084564, 0.1512117236852646, 0.09653093665838242]

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True, help="fundus photo (.png/.jpg), raw or already 256x256")
ap.add_argument("--source_grade", type=int, required=True, choices=range(5),
                help="the image's own DR grade (0-4); inversion and FlowEdit need it")
ap.add_argument("--method", choices=["inv_heun", "flowedit_hi", "sdedit"], default="inv_heun")
ap.add_argument("--tau", type=float, default=0.8,
                help="edit strength: 0.6 = subtle, 0.8 = default, 1.0 = strongest (may blur DR4)")
ap.add_argument("--grades", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--exp", default="model_weights/RF_v3")
ap.add_argument("--out_dir", default=None, help="default: out/cf_v3_<method>_tau<tau>")
ap.add_argument("--seed", type=int, default=1000)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
S = RFSampler(exp_path=a.exp, cfg_scale=4.0, num_steps=50)
assert S.retfound_encoder is None, "this script is for v3 (no structure encoder)"
steps = 25 if a.method == "inv_heun" else 50            # Heun: 2 model calls per step
rf = RectifiedFlowSampler(model=S.model, vae=S.vae, num_steps=steps, cfg_scale=4.0,
                          timestep_scale=S.timestep_scale)

img = Image.open(a.image).convert("RGB")
if img.size == (256, 256):                              # already preprocessed (e.g. dataset/processed_images)
    print(f"[cf_v3] {a.image}: already 256x256, used as is | method {a.method} tau {a.tau}", flush=True)
else:                                                   # raw photo: crop to fundus + resize, as in training
    img, raw_size, box = preprocess(a.image)
    print(f"[cf_v3] {a.image}: raw {raw_size} -> crop {box} -> 256x256 | method {a.method} tau {a.tau}", flush=True)
tf = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=MEAN, std=STD)])
x = tf(img).unsqueeze(0).to(dev)

with torch.no_grad():
    mu, _ = S.vae.encoder(x)
    z = mu.repeat(len(a.grades), 1, 1, 1)
    tgt = torch.tensor(a.grades, dtype=torch.float32, device=dev)
    src = torch.full((len(a.grades),), float(a.source_grade), device=dev)
    torch.manual_seed(a.seed)
    if a.method == "inv_heun":
        out = rf.edit_inversion(z, tgt, tau_start=a.tau, source_labels=src, w_invert=1.0, solver="heun")
    elif a.method == "flowedit_hi":
        out = rf.edit_flowedit(z, src, tgt, tau_start=a.tau, cfg_src=4.0, cfg_tar=10.0)
    else:
        out = rf.sample(tgt, None, dev, z_init=z, tau_start=a.tau)
    out = denormalize(S.vae.decoder(out)).clamp(0, 1)

name = os.path.splitext(os.path.basename(a.image))[0]
d = a.out_dir or os.path.join("out", f"cf_v3_{a.method}_tau{a.tau}")
os.makedirs(d, exist_ok=True)
save_image(denormalize(x).clamp(0, 1), os.path.join(d, f"{name}_source.png"))
for g, o in zip(a.grades, out):
    save_image(o, os.path.join(d, f"{name}_to_DR{g}.png"))
save_image(torch.cat([denormalize(x).clamp(0, 1), out]), os.path.join(d, f"{name}_strip.png"), nrow=len(a.grades) + 1)
print(f"[cf_v3] wrote {len(a.grades)} images + {name}_strip.png -> {d}", flush=True)
