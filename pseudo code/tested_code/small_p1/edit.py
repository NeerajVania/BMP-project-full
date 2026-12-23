r"""Plan P1, laptop version: edit eyes with the small network. The result has the project's usual format, so all scoring scripts work.

    python small_p1/edit.py --eyes tune  --do 00 02 12 --w 6 --sig 0.1 --out out/gradeshift/small_a.pt     # choose --w and --sig here, then:
    python fid_fair/quick_shift.py out/gradeshift/small_a.pt out/gradeshift/small_b.pt
    python small_p1/edit.py --eyes bench --do 02 12 --w 6 --sig 0.1 --out out/bench/NAME/latents_cfg3.pt     # once; then score_bench.py, shift_report.py, spots.py

bench: the 1000 benchmark eyes; pairs in --do come from the small network, all other edits are v3's.
tune:  v3's validation photos without benchmark patients AND without patients that the small network was trained on; other targets stay zero.
--w guidance (more = stronger grade AND less of the network's own noise, tried up to 6), --sig noise on the source input (0.1 is best so far; 0 costs likeness).
--do 00 11 is the own-grade control: a healthy eye asked for DR0 must stay healthy.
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

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.environ.get("ODM_ROOT", os.path.join(HERE, "..")))
sys.path[:0] = [HERE, "src", "fid_fair"]
from bench_metrics import read01                # noqa: E402
from ori.acq import MEAN, STD                   # noqa: E402
from ori.models.autoencoder import VAE          # noqa: E402
from pairnet import PairNet, add_disease        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--net", default="out/gradeshift/pair_s.pt")
ap.add_argument("--eyes", choices=["bench", "tune"], required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--do", nargs="+", default=["02", "12", "03", "13", "23"], help="source and target grade")
ap.add_argument("--w", type=float, default=6.0)
ap.add_argument("--sig", type=float, default=0.1)
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--per_grade", type=int, default=0, help="only so many eyes per source grade, for a test")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists"
do, dev = [(int(q[0]), int(q[1])) for q in a.do], "cuda"
meta = pd.read_csv("dataset/processed_images_metadata.csv").set_index("image_name")
trained = set(meta.patient_id[torch.load("out/gradeshift/pairs.pt", weights_only=False)["train_names"]])
if a.eyes == "bench":
    base = torch.load("out/bench/v3_inversion/latents_cfg3.pt", weights_only=False)
    names, g, Z = base["names"], base["grades"].numpy(), base["z"].clone()
    assert not trained & set(meta.patient_id[names])
else:
    t = pd.read_csv("out/gradeshift/tune_sources.csv")
    t = t[~t.image_name.map(meta.patient_id).isin(trained)]
    names, g, base = list(t.image_name), t.grade.values, {}
    Z = torch.zeros(5, len(g), 4, 64, 64, dtype=torch.float16)
    print("tuning eyes per grade", np.bincount(g))
with contextlib.redirect_stdout(io.StringIO()):
    vae = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])
vae.load_state_dict(torch.load("model_weights/VAE/checkpoints/model.pt", map_location="cpu"))
vae = vae.to(dev).eval()
M, S = torch.tensor(MEAN).view(1, 3, 1, 1).to(dev), torch.tensor(STD).view(1, 3, 1, 1).to(dev)
K = torch.load(a.net, weights_only=False)
net = PairNet(ch=K["ch"]).to(dev).eval()
net.load_state_dict(K["sd"])
mu, sd = K["mu"].to(dev), K["std"]


def source(k):
    """photo -> latent, with one more trip through the VAE: the sources in training were v3's edits, which had made that trip"""
    x = torch.stack([read01("dataset/processed_images/" + meta.image_path[names[q]]) for q in k]).to(dev)
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
        y = (vae.decoder(vae.encoder((x - M) / S)[0].float()) * S + M).clamp(0, 1)
        return vae.encoder((y - M) / S)[0].float()


t0, n = time.time(), 0
for s in sorted({s for s, _ in do}):
    i = np.flatnonzero(g == s)[:a.per_grade or None]
    for j in range(0, len(i), 8):
        k = i[j:j + 8]
        z0 = (source(k) - mu) / sd
        for t in [t for q, t in do if q == s]:
            Z[t, k] = (add_disease(net, z0, torch.full((len(k),), t, device=dev), w=a.w, seed=1000 * t + j, steps=a.steps, sig=a.sig) * sd + mu).half().cpu()
            n += len(k)
    print(f"source DR{s} done, {n} edits, {time.time() - t0:.0f}s", flush=True)
assert torch.isfinite(Z).all()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
torch.save({**base, "names": names, "grades": torch.tensor(np.array(g)), "z": Z, "args": vars(a)}, a.out)
print("saved", a.out)
