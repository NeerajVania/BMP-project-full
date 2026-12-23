r"""VAE round trip of the 1000 test eyes with different decoders: realism, faithfulness, detail, grade.

    python fid_fair/decoder_bench.py --dec orig=model_weights/VAE/checkpoints/model.pt \
        --dec ft=out/vae_decoder_ft/vae_ft_ema.pt --dec detail=out/vae_dec_detail/vae_ft_ema.pt
    python fid_fair/decoder_bench.py --img ft_unsharp0.3=out/bench/img_ft_unsharp0.3     # an existing folder
Encoder = the original one (v3 was trained on its mean latents; out/bench/test1000_mu.pt, cached). Decoded images
go to out/bench/img_dec_<name>/<image>.png (8-bit, reused if present). One row per decoder plus the real eyes:
  FID           Inception FD vs the 10k pool (continuity; the pool is mostly DR0)
  KID_same      Inception KID x1000 of each grade's 200 reconstructions vs real eyes of that grade outside every
                test/tuning set (as score_bench.py), mean over grades; real row = the floor
  KIDf_same     the same in robust fundus-grader features
  PSNR, LPIPS   vs the source
  lap, vessel   detail ratio reconstruction / source (arithmetic mean, as decoder_sweep; 1 = same detail)
  dS            sharpness change (ori.acq, SD units), mean over eyes; 0 = keeps the photo's sharpness
  E0..E4        Berens expected grade per source grade; |dE| = mean per-eye |E(recon) - E(source)|
Writes out/bench/decoder_bench.csv (appends / replaces rows by name).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "fid_fair")]
from bench_metrics import DEV, FundusFeat, Graders, detail, kid_full, read01   # noqa: E402
from cleanfid import fid as cfid                                               # noqa: E402
from cleanfid.inception_torchscript import InceptionV3W                         # noqa: E402
import lpips                                                                    # noqa: E402
from torchvision.utils import save_image                                        # noqa: E402
from ori.acq import sharpness                                                   # noqa: E402
from ori.models.autoencoder import VAE                                          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dec", action="append", default=[], help="name=VAE state dict (decoder.* keys are used)")
ap.add_argument("--img", action="append", default=[], help="name=folder of <image>.png reconstructions")
a = ap.parse_args()
MEAN = torch.tensor([0.3704248070716858, 0.2282254546880722, 0.13915641605854034]).view(1, 3, 1, 1)
STD = torch.tensor([0.23381589353084564, 0.1512117236852646, 0.09653093665838242]).view(1, 3, 1, 1)
FE, OUTCSV = "out/bench/feats", "out/bench/decoder_bench.csv"
GR = range(5)

src = pd.read_csv("out/fid_fair/cf_v3_heun0.8_cfg3_vaeft/sources.csv")      # order of test1000_mu.pt
names, grades = list(src.image_name), src.grade.values
meta = pd.read_csv("dataset/processed_images_metadata.csv").set_index("image_name")
X = torch.stack([read01("dataset/processed_images/" + meta.at[n, "image_path"]) for n in names])
inc = InceptionV3W(os.path.expanduser("~/.cache/cleanfid"), download=False, resize_inside=False).to(DEV).eval()
ff, G, L = FundusFeat(), Graders(), lpips.LPIPS(net="vgg", verbose=False).to(DEV).eval()


def inc_feats(files, key):
    p = f"{FE}/{key}_inc.npy"
    if os.path.exists(p):
        return np.load(p)
    f = cfid.get_files_features(files, model=lambda x: inc(x), batch_size=100, num_workers=0, device=DEV,
                                mode="clean", description=key + " ")
    np.save(p, f)
    return f


def batched(fn, x, bs=50):
    with torch.no_grad():
        return np.concatenate([np.asarray(fn(x[i:i + bs])) for i in range(0, len(x), bs)])


def sharp(x):
    return batched(lambda z: sharpness(z, normalized=False).numpy(), x, 100)


# per-grade real reference (same files and cache keys as score_bench.py)
excl = set(pd.read_csv("out/fid_fair/cf_sources_v1.csv").image_name) | set(pd.read_csv("out/fid_fair/cf_sources_dev.csv").image_name)
REF_I, REF_F = {}, {}
for g in GR:
    fs = sorted(f"out/fid_fair/real_by_grade/{g}/{f}" for f in os.listdir(f"out/fid_fair/real_by_grade/{g}")
                if f.endswith(".png") and f[:-4] not in excl)
    REF_I[g] = inc_feats(fs, f"ref_grade{g}")
    pf, ps = f"{FE}/ref_grade{g}_rfund.npy", f"{FE}/ref_grade{g}_acq.npy"
    if not (os.path.exists(pf) and os.path.exists(ps)):
        fu, sh = [], []
        for i in range(0, len(fs), 200):
            x = torch.stack([read01(f) for f in fs[i:i + 200]])
            fu.append(batched(ff, x))
            sh.append(sharp(x))
        np.save(pf, np.concatenate(fu))
        np.save(ps, np.concatenate(sh))
    REF_F[g] = np.load(pf)
P_i = np.load("out/fid_fair/feats/real_pool.npy")
S_src = sharp(X)
E_src = batched(lambda z: G(z)["berens"], X)


def evaluate(name, files):
    imgs = torch.stack([read01(f) for f in files])
    fi, fu = inc_feats(files, name), batched(ff, imgs)
    det = np.array([detail(p) / detail(q) for p, q in zip(imgs, X)])
    psnr = (10 * torch.log10(1 / ((imgs - X) ** 2).flatten(1).mean(1).clamp_min(1e-10))).numpy()
    with torch.no_grad():
        lp = np.concatenate([L(imgs[i:i + 25].to(DEV) * 2 - 1, X[i:i + 25].to(DEV) * 2 - 1).flatten().cpu().numpy()
                             for i in range(0, len(X), 25)])
    gr = {}
    with torch.no_grad():
        for i in range(0, len(X), 50):
            for k, v in G(imgs[i:i + 50]).items():
                gr.setdefault(k, []).append(v)
    gr = {k: np.concatenate(v) for k, v in gr.items()}
    ks = [kid_full(fi[grades == g], REF_I[g]) for g in GR]
    kf = [kid_full(fu[grades == g], REF_F[g]) for g in GR]
    fid = cfid.frechet_distance(fi.mean(0), np.cov(fi, rowvar=False), P_i.mean(0), np.cov(P_i, rowvar=False))
    r = dict(name=name, FID=fid, KID_same=np.mean(ks), KIDf_same=np.mean(kf), PSNR=np.mean(psnr[np.isfinite(psnr)]) if np.isfinite(psnr).any() else np.inf,
             LPIPS=lp.mean(), lap=det[:, 0].mean(), vessel=det[:, 1].mean(), dS=(sharp(imgs) - S_src).mean(),
             **{f"E{g}": gr["berens"][grades == g].mean() for g in GR}, dE=np.abs(gr["berens"] - E_src).mean(),
             robust=gr["robust"].mean(), referable=gr["referable"].mean(),
             **{f"KID_same{g}": k for g, k in enumerate(ks)})
    print({k: (round(float(v), 4) if not isinstance(v, str) else v) for k, v in r.items()}, flush=True)
    return r


rows = []
if not os.path.exists(OUTCSV) or "real" not in set(pd.read_csv(OUTCSV).name):
    rows.append(evaluate("real", ["dataset/processed_images/" + meta.at[n, "image_path"] for n in names]))
MU = torch.load("out/bench/test1000_mu.pt")
for spec in a.dec:
    nm, p = spec.split("=", 1)
    d = f"out/bench/img_dec_{nm}"
    files = [f"{d}/{n}.png" for n in names]
    if not all(os.path.exists(f) for f in files):
        vae = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])
        vae.load_state_dict(torch.load("model_weights/VAE/checkpoints/model.pt", map_location="cpu"))
        sd = {k: v for k, v in torch.load(p, map_location="cpu").items() if k.startswith("decoder.")}
        missing, unexpected = vae.load_state_dict(sd, strict=False)
        assert not unexpected and not [k for k in missing if k.startswith("decoder.")]
        vae = vae.to(DEV).eval()
        os.makedirs(d, exist_ok=True)
        with torch.no_grad():
            for i in range(0, len(MU), 16):
                y = (vae.decoder(MU[i:i + 16].to(DEV)).cpu() * STD + MEAN).clamp(0, 1)
                for im, f in zip(y, files[i:i + 16]):
                    save_image(im, f)
        del vae
        torch.cuda.empty_cache()
    rows.append(evaluate(nm, files))
for spec in a.img:
    nm, d = spec.split("=", 1)
    rows.append(evaluate(nm, [f"{d}/{n}.png" for n in names]))
df = pd.DataFrame(rows)
if os.path.exists(OUTCSV):
    old = pd.read_csv(OUTCSV)
    df = pd.concat([old[~old.name.isin(df.name)], df], ignore_index=True)
df.to_csv(OUTCSV, index=False)
pd.set_option("display.width", 250)
cols = ["name", "FID", "KID_same", "KIDf_same", "PSNR", "LPIPS", "lap", "vessel", "dS", "E0", "E1", "E2", "E3", "E4", "dE"]
print(df[cols].round(3).to_string(index=False))
