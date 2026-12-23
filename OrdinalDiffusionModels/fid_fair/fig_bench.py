r"""Figures for the benchmark: side-by-side edits with a zoomed crop, so detail and blur are visible.

  # counterfactual sets (folders <t>/<name>.png): one block per eye, a row per set, columns source + DR0..DR4
  python fid_fair/fig_bench.py --set v3=out/fid_fair/cf_v3_heun0.8_cfg3_vaeft --set acq=out/bench/img_acq \
      --eyes 22365_left 17940_right --out out/bench/fig_edits.png
  # reconstructions (flat folders <name>.png): one row per eye, columns source + each set, with zoom
  python fid_fair/fig_bench.py --recon orig=out/bench/img_dec_a0.00 --recon detail=out/bench/img_dec_detail \
      --eyes 22365_left --out out/bench/fig_decoders.png
--eyes defaults to 1 random test eye per source grade (seed 0). The zoom is a 64 px crop (x4) at --crop x,y,
or at the most detailed 64 px window of the source (highest Laplacian variance inside the field of view).
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
ap = argparse.ArgumentParser()
ap.add_argument("--set", action="append", default=[], help="name=folder with <target>/<image>.png")
ap.add_argument("--recon", action="append", default=[], help="name=folder with <image>.png")
ap.add_argument("--eyes", nargs="*", default=None)
ap.add_argument("--crop", default=None, help="x,y of the 64 px zoom window (default: most detailed window)")
ap.add_argument("--sources", default="out/fid_fair/cf_sources_v1.csv")
ap.add_argument("--csv", default="dataset/processed_images_metadata.csv")
ap.add_argument("--root", default="dataset/processed_images/")
ap.add_argument("--out", required=True)
a = ap.parse_args()

src = pd.read_csv(a.sources)
src = src[src.groupby("grade").cumcount() < 200]
grade = dict(zip(src.image_name, src.grade))
meta = pd.read_csv(a.csv).set_index("image_name")
eyes = a.eyes or [src[src.grade == g].sample(1, random_state=0).image_name.iloc[0] for g in range(5)]
S, Z, PAD = 256, 64, 4


def load(p):
    im = Image.open(p).convert("RGB")
    return im if im.size == (S, S) else im.resize((S, S), Image.BICUBIC)


def window(im):
    if a.crop:
        return tuple(int(v) for v in a.crop.split(","))
    g = np.asarray(im, dtype=np.float32)[:, :, 1]
    fov = cv2.erode((np.asarray(im).max(2) > 20).astype(np.uint8), np.ones((Z, Z), np.uint8))
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3) ** 2
    m = cv2.boxFilter(lap, -1, (Z, Z))
    m[fov == 0] = -1
    y, x = np.unravel_index(np.argmax(m), m.shape)
    return int(np.clip(x - Z // 2, 0, S - Z)), int(np.clip(y - Z // 2, 0, S - Z))


def tile(im, xy, label):
    """image with the zoom window marked, and the x4 zoom underneath"""
    t = Image.new("RGB", (S, 2 * S + 14), "white")
    t.paste(im, (0, 14))
    d = ImageDraw.Draw(t)
    d.rectangle([xy[0], 14 + xy[1], xy[0] + Z, 14 + xy[1] + Z], outline=(255, 255, 0))
    t.paste(im.crop((xy[0], xy[1], xy[0] + Z, xy[1] + Z)).resize((S, S), Image.NEAREST), (0, S + 14))
    d.text((3, 1), label, fill=(0, 0, 0))
    return t


def grid(rows):
    w = max(len(r) for r in rows) * (S + PAD)
    h = len(rows) * (2 * S + 14 + PAD)
    g = Image.new("RGB", (w, h), "white")
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            g.paste(t, (j * (S + PAD), i * (2 * S + 14 + PAD)))
    return g


rows = []
for e in eyes:
    s_im = load(a.root + meta.at[e, "image_path"])
    xy = window(s_im)
    if a.set:
        for k, spec in enumerate(a.set):
            nm, f = spec.split("=", 1)
            row = [tile(s_im, xy, f"{e} DR{grade.get(e, '?')} source")] if k == 0 else \
                [Image.new("RGB", (S, 2 * S + 14), "white")]
            row += [tile(load(f"{f}/{t}/{e}.png"), xy, f"{nm}: DR{t}") for t in range(5)]
            rows.append(row)
    if a.recon:
        row = [tile(s_im, xy, f"{e} DR{grade.get(e, '?')} source")]
        for spec in a.recon:
            nm, f = spec.split("=", 1)
            row.append(tile(load(f"{f}/{e}.png"), xy, nm))
        rows.append(row)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
grid(rows).save(a.out)
print(f"[fig] {len(eyes)} eyes -> {a.out}")
