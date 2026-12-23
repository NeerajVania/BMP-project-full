r"""Fast look at the grade shift of a latents file (laptop, about 20 edits per second). For choosing settings on TUNING eyes;
the final numbers come from score_bench.py + shift_report.py on the benchmark.

    python fid_fair/quick_shift.py out/bench/pair_tune/latents_cfg2.pt
    python fid_fair/quick_shift.py --make_tune 1                       # writes out/gradeshift/tune_sources.csv
    python fid_fair/quick_shift.py --trace out/bench/pair/latents_cfg2.pt out/bench/pair_cured/latents_cfg2.pt    # trace test

Tuning eyes = v3's validation photos without the patients of the benchmark: no method of ours ever trains on them.
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from encode_latents import CSV, DEV, IMG, benchmark, load_vae, read      # noqa: E402
from ori.acq import MEAN, STD, sharpness                                 # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("latents", nargs="*")
ap.add_argument("--decoder", default="out/vae_dec_detail/vae_ft_ema.pt")
ap.add_argument("--make_tune", type=int, default=0)
ap.add_argument("--trace", nargs=2, metavar=("HEALTHY", "CURED"), help="does the model react to healthy eyes as much as to cured ones?")
a = ap.parse_args()
meta = pd.read_csv(CSV).set_index("image_name")
if a.make_tune:
    _, patients = benchmark(meta)
    v = pd.read_csv("out/bench/v3_val_split.csv")[["image_name", "grade"]]
    v = v[~v.image_name.map(meta.patient_id).isin(patients)].sample(frac=1, random_state=0)
    v = v[v.groupby("grade").cumcount() < 80].sort_values("grade")
    os.makedirs("out/gradeshift", exist_ok=True)
    v.to_csv("out/gradeshift/tune_sources.csv", index=False)
    print("tuning eyes per grade", v.grade.value_counts().sort_index().to_dict())
    sys.exit(0)
from bench_metrics import Graders                                        # noqa: E402
from spots import compare, spot_map                                      # noqa: E402

real = np.array(json.load(open("out/bench/scores/v3.json"))["real_E"])
G, vae = Graders(), load_vae(a.decoder)
dec = vae.decoder
M, S = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
np.set_printoptions(precision=2, suppress=True, linewidth=140)
warnings.filterwarnings("ignore", message="Mean of empty slice")


def grade(z):
    """latents -> (plain E, robust E)"""
    out = []
    for q in z.float().split(8):
        with torch.no_grad():
            r = G((dec(q.to(DEV)).cpu() * S + M).clamp(0, 1))
        out.append(np.stack([r["berens"], r["robust"]]))
    return np.concatenate(out, 1)


if a.trace:
    rise = []
    for path in a.trace:
        d = torch.load(path, map_location="cpu", weights_only=False)
        i = torch.where(d["grades"] == 0)[0][:200]
        e0 = grade(d["z_in"][i])
        rise.append(np.stack([(grade(d["z"][t, i]) - e0) for t in (2, 3)]).mean(2))      # targets DR2, DR3 x (plain, robust)
        print(f"{path}: {len(i)} eyes, E of the input {e0.mean(1)}, rise for DR2 {rise[-1][0]}, for DR3 {rise[-1][1]} (plain, robust)")
    q = rise[0] / rise[1]
    print("healthy / cured reaction: DR2", q[0], "DR3", q[1], "-> trace test", "PASS" if np.nanmean(q) >= 0.7 else "FAIL", "(mean must be >= 0.70)")
    sys.exit(0)
for path in a.latents:
    d = torch.load(path, map_location="cpu", weights_only=False)
    g = d["grades"].numpy()
    X = torch.stack([read(IMG + meta.image_path[n]) for n in d["names"]])
    with torch.no_grad():                                                # the photos through the VAE: the "before" picture for the spots
        B0 = torch.cat([spot_map((dec(vae.encoder((q - M).to(DEV) / S.to(DEV))[0]).cpu() * S + M).clamp(0, 1)) for q in X.split(8)])
    s0, E, R, P, Q, new, old = sharpness(X, normalized=False).numpy(), *(np.full((5, len(g)), np.nan) for _ in range(6))
    for t in range(5):
        for i in range(0, len(g), 8):
            z = d["z"][t, i:i + 8].float()
            if z.abs().sum() == 0:
                continue
            with torch.no_grad():
                x = (dec(z.to(DEV)).cpu() * S + M).clamp(0, 1)
            r, j = G(x), slice(i, i + len(z))
            E[t, j], R[t, j] = r["berens"], r["robust"]
            P[t, j] = 10 * np.log10(1 / ((x - X[j]) ** 2).flatten(1).mean(1).numpy())
            Q[t, j] = sharpness(x, normalized=False).numpy() - s0[j]
            new[t, j], old[t, j], _ = compare(B0[j], spot_map(x))
            for A in (E, R, P, Q, new, old):                         # latents that were not made (all zero) do not count
                A[t, j] = np.where(z.flatten(1).abs().sum(1).numpy() > 0, A[t, j], np.nan)
    print(f"\n{path}")
    for name, A in (("mean E, plain grader", E), ("mean E, robust grader", R), ("PSNR to the source", P), ("sharpness change (SD)", Q),
                    ("new spots per eye, see spots.py", new), ("old spots made stronger, per eye", old)):
        print(name + " (rows = source grade, columns = target)\n", np.stack([np.nanmean(A[:, g == s], 1) for s in np.unique(g)]))
    share = np.array([[(np.nanmean(E[t, g == s]) - real[s]) / (real[t] - real[s]) if s != t else np.nan for t in range(5)] for s in np.unique(g)])
    print("share of the real gap covered\n", share)
    fail = [share[list(np.unique(g)).index(s), t] for s, t in ((0, 2), (1, 2), (0, 3), (1, 3), (2, 3)) if s in g]
    print(f"mean share of the failing pairs in this file: {np.nanmean(fail):.2f} | highest upward share {np.nanmax([share[i, t] for i, s in enumerate(np.unique(g)) for t in range(s + 1, 5)]):.2f}")
