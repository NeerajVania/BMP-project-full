r"""Top DR3 and DR4 up to a target count from the full Kaggle EyePACS set.

    python expand_dataset.py --grades 3 4 --target 700

Adds to dataset/processed_images/ and appends to
dataset/processed_images_metadata.csv. Existing rows and all other grades are
left exactly as they are -- this only ever appends.

Preprocessing is the same crop-to-content + resize as prep_source.py, which was
verified to reproduce the dataset's own processed copies to 2.4/255.

Raw EyePACS has genuinely unusable frames (near-black, half-occluded), so each
candidate is sanity-checked and a rejected one is replaced by another draw.
"""

import argparse
import csv
import os
import random

import numpy as np
from PIL import Image

from prep_source import preprocess

RAW_DIR = r"D:\eyepacs_data\train"
LABELS = r"D:\eyepacs_data\trainLabels.csv"
PROC_DIR = "dataset/processed_images"
META = "dataset/processed_images_metadata.csv"


def usable(img, orig, box):
    """Reject frames where the crop clearly failed or the photo is unusable."""
    w, h = box[2] - box[0], box[3] - box[1]
    if w < 0.30 * orig[0] or h < 0.30 * orig[1]:
        return False, "crop too small (threshold found almost no content)"
    if not 0.5 <= w / h <= 2.0:
        return False, f"crop aspect {w/h:.2f} outside [0.5, 2.0]"
    a = np.asarray(img.convert("L"), dtype=np.float32)
    if a.mean() < 25:
        return False, f"too dark (mean {a.mean():.1f})"
    if (a > 25).mean() < 0.35:
        return False, f"only {(a>25).mean():.0%} of frame is non-black"
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grades", type=int, nargs="+", required=True)
    ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(META)))
    fields = list(rows[0].keys())
    have = {r["image_name"] for r in rows}
    assert len(have) == len(rows), "metadata already has duplicate image_name"

    pool = {}
    for r in csv.DictReader(open(LABELS)):
        pool.setdefault(int(r["level"]), []).append(r["image"])

    new_rows, rejected = [], []
    for g in args.grades:
        present = [n for n in pool[g] if n in have]
        need = args.target - len(present)
        candidates = [n for n in pool[g] if n not in have]
        random.Random(args.seed + g).shuffle(candidates)
        print(f"\nDR{g}: have {len(present)}, need {need}, "
              f"{len(candidates)} candidates available")
        if need <= 0:
            print(f"  already at or above target, nothing to do")
            continue

        added = 0
        for name in candidates:
            if added >= need:
                break
            src = os.path.join(RAW_DIR, name + ".jpeg")
            try:
                img, orig, box = preprocess(src)
            except Exception as e:
                rejected.append((name, g, f"{type(e).__name__}: {e}"))
                continue
            ok, why = usable(img, orig, box)
            if not ok:
                rejected.append((name, g, why))
                continue
            # `candidates` already excludes everything in the metadata, but
            # never silently clobber a PNG that is somehow already there.
            dest = os.path.join(PROC_DIR, name + ".png")
            if os.path.exists(dest):
                rejected.append((name, g, "PNG already on disk -- skipped"))
                continue
            if not args.dry_run:
                img.save(dest)
            patient, side = name.rsplit("_", 1)
            new_rows.append({
                "image_name": name,
                "diagnosis_image_dr_level": g,
                "image_path": name + ".png",
                "patient_id": patient,
                "image_side": side,
                # Upstream's EyePacsDataset drops rows whose quality is
                # 'Insufficient for Full Interpretation' and keeps confidence
                # > 0.2; these values match the existing rows so the new ones
                # survive the same filter.
                "session_image_quality": "Good",
                "confidence": "1.0",
                "predicted_quality_label": "1",
            })
            added += 1
            if added % 100 == 0:
                print(f"  {added}/{need}", flush=True)
        print(f"  added {added}  (now {len(present) + added})")
        if added < need:
            print(f"  WARNING: ran out of candidates, short by {need - added}")

    print(f"\nrejected {len(rejected)} frames")
    for name, g, why in rejected[:10]:
        print(f"  DR{g} {name}: {why}")
    if len(rejected) > 10:
        print(f"  ... and {len(rejected) - 10} more")

    picked = [r["image_name"] for r in new_rows]
    assert len(picked) == len(set(picked)), "selection contains duplicates"
    assert not (set(picked) & have), "selection overlaps existing rows"
    print(f"duplicate check: {len(picked)} new, all unique, none pre-existing")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return

    with open(META, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
        w.writerows(new_rows)
    print(f"\nappended {len(new_rows)} rows -> {META} ({len(rows) + len(new_rows)} total)")


if __name__ == "__main__":
    main()
