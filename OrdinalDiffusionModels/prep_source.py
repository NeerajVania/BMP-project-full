r"""Preprocess a raw fundus photo into the form the model was trained on.

    python prep_source.py "C:\Users\WIN\Documents\sample\sample\13_right.jpeg"

The images in dataset/processed_images/ are 256x256, but the raw captures they
came from are 4288x2848, 3888x2592, 2592x1944 ... i.e. wide frames with black
bars where the circular fundus does not reach the sensor edge.

sample_rf.py's load_source_image only does Resize((256, 256)) -- no crop. Feed
it a raw frame and the retina gets squashed horizontally and sits inside black
bars, which is NOT what the VAE or RETFound ever saw during training.

Reverse-engineered the dataset's own preprocessing by searching for the
transform that reproduces dataset/processed_images/10015_right.png from
dataset/DR0/10015_right.jpeg:

    naive resize, no crop     mean abs diff  37.3 / 255
    crop to content, thr=12                  30.4
    crop to content, thr=30                   2.4   <-- match

So: crop to the bounding box of pixels brighter than 30 (grayscale), then
resize to 256x256. The 2.4 residual is resampling/JPEG noise. Thresholds below
30 leak faint sensor artifacts outside the fundus circle and widen the box.

Run with --selftest to re-verify that against the known pair.
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image

THRESHOLD = 30
SIZE = 256


def preprocess(path, threshold=THRESHOLD, size=SIZE):
    img = Image.open(path).convert("RGB")
    gray = np.asarray(img.convert("L"), dtype=np.float32)

    mask = gray > threshold
    if not mask.any():
        raise ValueError(f"{path}: entirely below threshold {threshold}; is it black?")

    cols = np.where(mask.any(axis=0))[0]
    rows = np.where(mask.any(axis=1))[0]
    box = (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)

    cropped = img.crop(box)
    return cropped.resize((size, size), Image.BICUBIC), img.size, box


def selftest():
    raw = "dataset/DR0/10015_right.jpeg"
    ref = "dataset/processed_images/10015_right.png"
    if not (os.path.isfile(raw) and os.path.isfile(ref)):
        sys.exit("selftest needs the dataset present")
    out, _, _ = preprocess(raw)
    d = np.abs(
        np.asarray(Image.open(ref).convert("RGB"), np.float32)
        - np.asarray(out, np.float32)
    ).mean()
    print(f"selftest: mean abs diff vs dataset's own processed copy = {d:.1f} / 255")
    print("PASS" if d < 5 else "FAIL -- preprocessing no longer matches the dataset")
    return 0 if d < 5 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", help="Raw fundus photo (jpg/jpeg/png).")
    ap.add_argument("-o", "--out", default=None,
                    help="Output PNG (default: <name>_prepped.png beside this script).")
    ap.add_argument("--threshold", type=int, default=THRESHOLD)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())
    if not args.image:
        ap.error("give an image, or --selftest")

    out, orig, box = preprocess(args.image, args.threshold)
    dest = args.out or os.path.splitext(os.path.basename(args.image))[0] + "_prepped.png"
    out.save(dest)
    w, h = box[2] - box[0], box[3] - box[1]
    print(f"{orig[0]}x{orig[1]} -> crop {w}x{h} at ({box[0]},{box[1]}) -> {SIZE}x{SIZE}")
    print(f"wrote {os.path.abspath(dest)}")


if __name__ == "__main__":
    main()
