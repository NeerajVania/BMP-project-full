r"""How much blur does the flow write into DR4 edits, once the decoder's own bias is removed?

The blur gradient of a set (sharpness change at target DR4 minus target DR0, score_bench.py) depends on the decoder:
the same v3 edits read -0.062 (original), -0.136 (phase 2) and -0.005 SD (detail). Two decoder properties matter:

  keep   share of a known blur that survives encode + decode (--known_blur: Gaussian, sigma in px, on real photos).
         41 / 55 / 49 %: similar, so no decoder hides blur specially.
  bias   on real eyes of EQUAL sharpness, how much sharper the round trip draws a DR4 eye than a DR0 eye
         (regression of the round trip's sharpness change on the photo's sharpness + grade).
         -0.003 / -0.062 / +0.056 SD: phase 2 draws DR4 eyes too soft, the detail decoder too crisp.

  corrected gradient  = raw gradient - bias                (assumes the bias on real DR4 eyes also holds for DR4 edits)
  implied photo blur  = corrected / keep, as a share of the real DR4 - DR0 gap on these eyes (-0.87 SD)

Comparisons between two sets decoded by the same decoder need no correction: the bias cancels.
Run from OrdinalDiffusionModels/, after score_bench.py and decoder_bench.py:
  python fid_fair/decoder_blur.py --known_blur                                    # GPU, ~1 min; once per decoder
  python fid_fair/decoder_blur.py v3_cfg3:original v3_p2dec:phase2 v3:detail      # CPU, ~30 s; <scored set>:<decoder>
Intervals: 95 %, 1000 bootstrap samples of the eyes, stratified by grade. Rows go to out/bench/decoder_blur.csv.
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, "src")
from ori.acq import MEAN, STD, sharpness                 # noqa: E402

SOURCES = "out/fid_fair/cf_v3_heun0.8_cfg3_vaeft/sources.csv"
DECODERS = {"original": ("out/bench/img_dec_a0.00", "model_weights/VAE/checkpoints/model.pt"),
            "phase2": ("out/bench/img_dec_a1.00", "out/vae_decoder_ft/vae_ft_ema.pt"),
            "detail": ("out/bench/img_dec_detail", "out/vae_dec_detail/vae_ft_ema.pt")}
KNOWN, OUT = "out/bench/decoder_known_blur.csv", "out/bench/decoder_blur.csv"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("sets", nargs="*", help="<name in out/bench/scores>:<decoder>, e.g. v3:detail")
ap.add_argument("--known_blur", action="store_true")
ap.add_argument("--sigma", type=float, nargs="+", default=[0.5])
ap.add_argument("--per_grade", type=int, default=32, help="eyes per grade for --known_blur")
a = ap.parse_args()

src = pd.read_csv(SOURCES)
names, grade = list(src.image_name), src.grade.values
meta = pd.read_csv("dataset/processed_images_metadata.csv").set_index("image_name")


def read(files):
    one = lambda p: torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)
    with ThreadPoolExecutor(8) as pool:
        return torch.stack(list(pool.map(one, files)))


def score(x):
    return np.concatenate([sharpness(x[i:i + 100], normalized=False).numpy() for i in range(0, len(x), 100)])


def photos(ns):
    return read(["dataset/processed_images/" + meta.at[n, "image_path"] for n in ns])


def blur(x, sigma):
    """Gaussian blur inside the field of view only (as blur_shortcut.py)."""
    k = torch.exp(-torch.arange(-4, 5).float() ** 2 / (2 * sigma ** 2))
    k = k / k.sum()

    def g(y):
        c = y.shape[1]
        y = F.conv2d(F.pad(y, (4, 4, 0, 0), mode="replicate"), k.view(1, 1, 1, 9).repeat(c, 1, 1, 1), groups=c)
        return F.conv2d(F.pad(y, (0, 0, 4, 4), mode="replicate"), k.view(1, 1, 9, 1).repeat(c, 1, 1, 1), groups=c)
    m = (x.amax(1, keepdim=True) > 10 / 255).float()
    return torch.where(m > 0, g(x * m) / g(m).clamp_min(1e-3), x)


def known_blur():
    from ori.models.autoencoder import VAE
    M, S = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
    q8 = lambda x: (x.clamp(0, 1) * 255).round() / 255                        # photos and edits are 8-bit PNGs
    x0 = photos([names[i] for i in src[src.groupby("grade").cumcount() < a.per_grade].index])
    vae = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])
    vae.load_state_dict(torch.load(DECODERS["original"][1], map_location="cpu"))
    vae = vae.to("cuda").eval()
    rows = []
    with torch.no_grad():
        x = {s: (q8(blur(x0, s)) if s else x0) for s in [0.0] + a.sigma}
        z = {s: torch.cat([vae.encoder(((v[i:i + 8] - M) / S).cuda())[0] for i in range(0, len(v), 8)]) for s, v in x.items()}
        for lab, (_, path) in DECODERS.items():
            sd = {k: v for k, v in torch.load(path, map_location="cpu").items() if k.startswith("decoder.")}
            assert sd and not vae.load_state_dict(sd, strict=False).unexpected_keys
            y = {s: score(torch.cat([q8(vae.decoder(v[i:i + 8]).cpu() * S + M) for i in range(0, len(v), 8)])) for s, v in z.items()}
            for s in a.sigma:
                d_in, d_out = score(x[s]) - score(x[0.0]), y[s] - y[0.0]
                rows.append(dict(decoder=lab, sigma=s, n=len(d_in), photo_change=d_in.mean(), decoded_change=d_out.mean(),
                                 keep=d_out.mean() / d_in.mean()))
                print(f"{lab:9s} sigma {s}: photo {d_in.mean():+.3f} SD -> decoded {d_out.mean():+.3f}, keeps "
                      f"{100 * rows[-1]['keep']:.0f}%", flush=True)
    pd.DataFrame(rows).to_csv(KNOWN, index=False)


def corrected():
    known = pd.read_csv(KNOWN)
    s0 = score(photos(names))
    gap = s0[grade == 4].mean() - s0[grade == 0].mean()
    onehot = np.stack([(grade == k).astype(float) for k in range(5)], 1)
    rng = np.random.default_rng(0)
    boot = [np.concatenate([rng.choice(ix, len(ix)) for ix in [np.flatnonzero(grade == k) for k in range(5)]]) for _ in range(1000)]
    print(f"real DR4 - DR0 gap on these {len(names)} eyes: {gap:+.3f} SD")
    rows, trip = [], {}
    for spec in a.sets:
        tag, lab = spec.rsplit(":", 1)
        if lab not in trip:
            trip[lab] = score(read([f"{DECODERS[lab][0]}/{n}.png" for n in names])) - s0
        k = known[known.decoder == lab]
        keep = float(k.iloc[(k.sigma - 0.5).abs().argmin()].keep)
        e = pd.read_csv(f"out/bench/scores/{tag}_edits.csv").pivot(index="image_name", columns="target", values="dS").reindex(names)
        grad = (e[4] - e[0]).values                                          # NaN for eyes a --per_grade set leaves out

        def both(ix):
            A = np.concatenate([s0[ix, None], onehot[ix]], 1)
            b = np.linalg.lstsq(A, trip[lab][ix], rcond=None)[0]
            return np.nanmean(grad[ix]), b[5] - b[1]
        raw, bias = both(np.arange(len(names)))
        B = np.array([both(ix) for ix in boot])
        r = dict(set=tag, decoder=lab, n=int(np.isfinite(grad).sum()), raw=raw, bias=bias, corrected=raw - bias, keep=keep,
                 share_of_real_gap=(raw - bias) / keep / gap)
        for key, v in (("raw", B[:, 0]), ("bias", B[:, 1]), ("corrected", B[:, 0] - B[:, 1]),
                       ("share_of_real_gap", (B[:, 0] - B[:, 1]) / keep / gap)):
            r[key + "_lo"], r[key + "_hi"] = np.percentile(v, [2.5, 97.5])
        rows.append(r)
        print(f"{tag:14s} {lab:8s} raw {raw:+.3f} [{r['raw_lo']:+.3f}, {r['raw_hi']:+.3f}] | bias {bias:+.3f} | corrected "
              f"{r['corrected']:+.3f} [{r['corrected_lo']:+.3f}, {r['corrected_hi']:+.3f}] | implied photo blur "
              f"{100 * r['share_of_real_gap']:.0f}% [{100 * r['share_of_real_gap_lo']:.0f}, {100 * r['share_of_real_gap_hi']:.0f}] of the gap")
    df = pd.DataFrame(rows)
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        df = pd.concat([old[~(old.set + ":" + old.decoder).isin(df.set + ":" + df.decoder)], df], ignore_index=True)
    df.to_csv(OUT, index=False)


if a.known_blur:
    known_blur()
if a.sets:
    corrected()
