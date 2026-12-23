r"""Decoder-free blur check: does the flow itself write the grade-blur shortcut into the edit latents?

The pixel sharpness score (src/ori/acq.py) depends on the decoder: on the same v3 edits the DR4 - DR0 blur gradient
reads -0.136 SD with the phase-2 decoder and -0.005 with the detail-calibrated one, because each decoder draws DR4 eyes
a little too soft or too crisp (decoder_blur.py measures and removes that bias). This script measures the same quantity
on the latents, before any decoder:

  s_lat(z) = median over 4 x 4 latent patches (16 x 16 px) fully inside the eroded field of view of
             log mean_c (Laplacian z_c)^2

in SD units of s_lat over the 1000 real test latents (out/bench/test1000_mu.pt, encoder means, the order of
out/fid_fair/cf_v3_heun0.8_cfg3_vaeft/sources.csv).
  real gap      = mean s_lat of DR4 sources - DR0 sources: -0.71 SD (SE 0.11); the photos of the same eyes give
                  -0.84 (SE 0.09) in their own SD units, and the two scores correlate at 0.82 over the 1000 eyes
  edit gradient = mean over sources of s_lat(target 4) - s_lat(target 0), the same sources, so the source's own
                  acquisition cancels; reported with its SE and as a share of the real gap
s_lat is a proxy: a pure Gaussian blur moves it only 0.33 SD per SD of photo sharpness, so real DR4 photos differ by
more than fine blur, and lesions can move it too. Compare arms with it; do not read it as pixels.
Run from OrdinalDiffusionModels/ (CPU is fine, ~1 min per 1000-eye set):
  python fid_fair/latent_blur.py out/bench/v3_inversion/latents_cfg3.pt out/bench/acq/latents_cfg3.pt ...
Rows are appended to out/bench/latent_blur.csv.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

MU = "out/bench/test1000_mu.pt"
MU_ORDER = "out/fid_fair/cf_v3_heun0.8_cfg3_vaeft/sources.csv"
OUT = "out/bench/latent_blur.csv"
LAP = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3).repeat(4, 1, 1, 1)


def fov(m):
    """(N,4,64,64) source latents -> (N,1,64,64) field-of-view mask, eroded by 3 latent pixels.
    Outside the fundus the image is black, which the encoder maps to one fixed latent (read at the corner)."""
    corner = m[:, :, :3, :3].mean(dim=(2, 3), keepdim=True)
    d = (m - corner).pow(2).sum(1, keepdim=True).sqrt()
    inside = (d > 0.25 * d.amax(dim=(2, 3), keepdim=True)).float()
    return 1.0 - F.max_pool2d(1.0 - inside, 7, stride=1, padding=3)


def s_lat(z, mask, p=4):
    """(N,4,64,64) -> (N,) patch-median log Laplacian energy; NaN if no patch is fully inside the mask."""
    e = F.conv2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), LAP, groups=4).pow(2).mean(1, keepdim=True)
    pe, pm = F.avg_pool2d(e, p), F.avg_pool2d(mask, p) > 0.999
    out = np.full(z.shape[0], np.nan)
    for i in range(z.shape[0]):
        v = torch.log(pe[i][pm[i]] + 1e-8)
        if v.numel():
            out[i] = v.median().item()
    return out


def main(paths):
    mu = torch.load(MU, map_location="cpu").float()
    order = pd.read_csv(MU_ORDER)
    idx = {n: i for i, n in enumerate(order.image_name)}
    s_all = s_lat(mu, fov(mu))
    mean, sd = np.nanmean(s_all), np.nanstd(s_all)
    by = [np.nanmean((s_all[order.grade.values == k] - mean) / sd) for k in range(5)]
    real_gap = by[4] - by[0]
    print(f"real latents by grade (SD units) " + "/".join(f"{v:+.2f}" for v in by) + f" | DR4 - DR0 {real_gap:+.3f}"
          f" | {np.isnan(s_all).sum()} of {len(s_all)} without a full patch")
    rows = []
    for path in paths:
        d = torch.load(path, map_location="cpu", weights_only=False)
        names, g, z = list(d["names"]), d["grades"].numpy(), d["z"].float()
        m = mu[[idx[n] for n in names]]
        mask = fov(m)
        s0 = s_lat(m, mask)
        ds = np.stack([(s_lat(z[t], mask) - s0) / sd for t in range(z.shape[0])])     # (targets, sources)
        grad = ds[-1] - ds[0]
        ok = np.isfinite(grad)
        se = grad[ok].std(ddof=1) / np.sqrt(ok.sum())
        name = os.path.relpath(path).replace("\\", "/")
        print(f"{name}: dS_lat by target " + "/".join(f"{v:+.3f}" for v in np.nanmean(ds, 1))
              + f" | gradient {grad[ok].mean():+.3f} (SE {se:.3f}) = {100 * grad[ok].mean() / real_gap:.0f}% of the"
              f" real gap | n {ok.sum()} | by source grade "
              + "/".join(f"{grad[(g == k) & ok].mean():+.3f}" for k in range(5)))
        rows.append({"set": name, "n": int(ok.sum()), "gradient": grad[ok].mean(), "se": se,
                     "share_of_real_gap": grad[ok].mean() / real_gap, "real_gap": real_gap,
                     **{f"dS_lat_{t}": v for t, v in enumerate(np.nanmean(ds, 1))}})
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        print(f"appended {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
