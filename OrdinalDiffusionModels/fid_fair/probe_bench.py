r"""Independent grade referee for the benchmark (runs on the cluster, where the RETFound weights are).

RETFound-DINOv2 features (model RETFound_dinov2_meh) + StandardScaler + class-balanced logistic regression,
fitted on dataset/processed_images_metadata_3505.csv exactly as eval_v3.py did. Why a second referee:
  - the Berens graders used by score_bench.py come from the lab that co-authored the paper we compare with,
    and DVCE (Ilanchezian et al.) is guided by those very classifiers;
  - this probe is blur-insensitive (blur / grey veil / DR4 colour move it by <= 0.11 grade, 2026-12-10).
Nothing we compare was trained or guided with it.

    cd ~/BMP-project/OrdinalDiffusionModels
    python fid_fair/probe_bench.py --set acq=out/bench/acq/latents_cfg3.pt \
        --set paper_inv=out/bench/paper_inversion_tau0.8_wc7_ws1.5 --decoder out/vae_decoder_ft/vae_ft_ema.pt
Latents are decoded in memory (8-bit rounded, like a PNG). --decoder may be a full VAE state dict or only the
decoder.* keys; default: the VAE in v3's config. Writes out/bench/probe/<name>.csv (one row per edit) and
out/bench/probe/real.csv (out-of-sample real eyes: the calibration target). score_bench.py --table shows them.
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms import v2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
from ori.models.autoencoder import VAE                        # noqa: E402
from ori.models.retfound_encoder import RETFoundDINOv2Encoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--set", action="append", default=[], help="name=PNG folder (<t>/<image>.png) or latents .pt")
ap.add_argument("--decoder", default=None)
ap.add_argument("--exp", default="model_weights/RF_v3", help="for the default VAE path")
ap.add_argument("--sources", default="out/fid_fair/cf_sources_v1.csv")
ap.add_argument("--per_grade", type=int, default=200)
ap.add_argument("--csv", default="dataset/processed_images_metadata.csv")
ap.add_argument("--probe_csv", default="dataset/processed_images_metadata_3505.csv")
ap.add_argument("--root", default="dataset/processed_images/")
ap.add_argument("--real_per_grade", type=int, default=300)
a = ap.parse_args()
dev = "cuda"
OUT = "out/bench/probe"
os.makedirs(OUT, exist_ok=True)
MEAN = torch.tensor([0.3704248070716858, 0.2282254546880722, 0.13915641605854034], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.23381589353084564, 0.1512117236852646, 0.09653093665838242], device=dev).view(1, 3, 1, 1)
to01 = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Resize((256, 256), antialias=True)])
rf = RETFoundDINOv2Encoder(model_name="RETFound_dinov2_meh").to(dev).eval()


def load01(paths):
    return torch.stack([to01(Image.open(p).convert("RGB")) for p in paths]).to(dev)


@torch.no_grad()
def feats01(x01, bs=64):
    return torch.cat([rf((x01[i:i + bs] - MEAN) / STD).float().cpu() for i in range(0, len(x01), bs)]).numpy()


def feats_paths(paths, bs=64):
    return np.concatenate([feats01(load01(paths[i:i + bs])) for i in range(0, len(paths), bs)])


meta = pd.read_csv(a.csv)
path_of = dict(zip(meta.image_name, a.root + meta.image_path))
pk = f"{OUT}/probe.pkl"
if os.path.exists(pk):
    sc, probe = pickle.load(open(pk, "rb"))
else:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    d35 = pd.read_csv(a.probe_csv)
    Xr = feats_paths([a.root + n + ".png" for n in d35.image_name])     # as eval_v3.py
    sc = StandardScaler().fit(Xr)
    probe = LogisticRegression(max_iter=3000, class_weight="balanced").fit(
        sc.transform(Xr), d35.diagnosis_image_dr_level.to_numpy())
    pickle.dump((sc, probe), open(pk, "wb"))
    print(f"[probe] fitted on {len(d35)} images -> {pk}", flush=True)


def grade(f):
    p = probe.predict_proba(sc.transform(f))
    return p @ np.arange(5), p.argmax(1)


src = pd.read_csv(a.sources)
src = src[src.groupby("grade").cumcount() < a.per_grade].reset_index(drop=True)
names, sg = list(src.image_name), src.grade.values
d35_names = set(pd.read_csv(a.probe_csv).image_name)

# calibration target: real eyes outside the probe's training set and outside every test / tuning set
rp = f"{OUT}/real.csv"
if not os.path.exists(rp):
    excl = d35_names | set(pd.read_csv(a.sources).image_name) | set(pd.read_csv("out/fid_fair/cf_sources_dev.csv").image_name)
    pool = meta[~meta.image_name.isin(excl) & ~meta.patient_id.isin([39457, 13])]
    rows = []
    for g in range(5):
        pg = pool[pool.diagnosis_image_dr_level == g]
        pick = pg.sample(n=min(a.real_per_grade, len(pg)), random_state=0)
        e, c = grade(feats_paths([path_of[n] for n in pick.image_name]))
        rows += [dict(image_name=n, grade=g, E=x, pred=y) for n, x, y in zip(pick.image_name, e, c)]
    pd.DataFrame(rows).to_csv(rp, index=False)
real = pd.read_csv(rp)
realE = real.groupby("grade").E.mean()
print("[probe] out-of-sample real eyes: E " + "/".join(f"{realE[g]:.2f}" for g in range(5))
      + f" | swing {realE[4] - realE[0]:+.2f} | {sum(n in d35_names for n in names)} of the {len(names)} test "
      "eyes were in the probe's training set (their source E is in-sample)", flush=True)


def decoder():
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(os.path.join(a.exp, "hparams.yaml")).cfg
    vae = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])
    vae.load_state_dict(torch.load(cfg.vae.checkpoint, map_location="cpu"))
    if a.decoder:
        sd = torch.load(a.decoder, map_location="cpu")
        sd = {k: v for k, v in sd.items() if k.startswith("decoder.")}
        missing, unexpected = vae.load_state_dict(sd, strict=False)
        assert not unexpected and not [k for k in missing if k.startswith("decoder.")], "decoder keys do not match"
    return vae.to(dev).eval()


VAE_ = None
from sklearn.metrics import cohen_kappa_score   # noqa: E402
for spec in a.set:
    nm, path = spec.split("=", 1)
    rows = []
    if path.endswith(".pt"):
        if VAE_ is None:
            VAE_ = decoder()
        d = torch.load(path, map_location="cpu")
        pos = {n: i for i, n in enumerate(d["names"])}
        idx = [pos[n] for n in names]
    for t in range(5):
        if path.endswith(".pt"):
            fs = []
            with torch.no_grad():
                z = d["z"][t][idx].float()
                for i in range(0, len(z), 32):
                    x = (VAE_.decoder(z[i:i + 32].to(dev)) * STD + MEAN).clamp(0, 1)
                    fs.append(feats01((x * 255).round() / 255))
            f = np.concatenate(fs)
        else:
            f = feats_paths([f"{path}/{t}/{n}.png" for n in names])
        e, c = grade(f)
        rows += [dict(image_name=n, source=s, target=t, E=x, pred=y) for n, s, x, y in zip(names, sg, e, c)]
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/{nm}.csv", index=False)
    E = df.groupby("target").E.mean()
    print(f"[probe] {nm}: E " + "/".join(f"{E[t]:.2f}" for t in range(5)) + f" | swing {E[4] - E[0]:+.2f} | QWK "
          f"{cohen_kappa_score(df.target, df.pred, weights='quadratic'):.3f} | calibration error vs real "
          f"{np.mean([abs(E[t] - realE[t]) for t in range(5)]):.3f}", flush=True)
