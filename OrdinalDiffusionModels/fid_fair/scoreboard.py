r"""Like-for-like scoreboard: real eyes, VAE only, our edits, the paper's model. Same 1000-image FID for every row.

  python fid_fair/scoreboard.py            # the known sets, about 1 min; writes out/bench/scoreboard.csv
  python fid_fair/scoreboard.py acq ctrl   # plus sets that score_bench.py has already scored

FID: 1000 images (200 per target grade; mean and SD of 10 random draws) against the 10k real pool. Do NOT mix it with
the FID of score_bench.py, which uses all 5000 edits and is therefore lower. Needs only cached Inception features.
QWK, accuracy and swing (mean predicted grade at DR4 minus DR0) come from the plain Berens EyePACS classifier.
Rows "from noise" are new eyes, not edits of a real eye, so their FID is not a fair contest with the edit rows.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench_metrics import Graders, read01   # noqa: E402

G = range(5)
old = lambda n: np.load(f"out/fid_fair/feats/{n}.npy").astype(np.float64)
new = lambda n: np.load(f"out/bench/feats/{n}_inc.npy").astype(np.float64)
P = old("real_pool")
MP, SP = P.mean(0), np.cov(P, rowvar=False)


def fid(x):
    """clean-fid's formula; the trace of the matrix root comes from an n x n eigenproblem (0.2 s instead of 20 s)."""
    m = x.mean(0)
    a = (x - m) / np.sqrt(len(x) - 1)
    root = np.sqrt(np.clip(np.linalg.eigvalsh(a @ SP @ a.T), 0, None)).sum()
    return float(((m - MP) ** 2).sum() + (a * a).sum() + np.trace(SP) - 2 * root)


def draws(load, name, reps=10):
    f, rng = [load(f"{name}_{t}") for t in G], np.random.default_rng(0)
    v = [fid(np.concatenate([x[rng.choice(len(x), 200, replace=False)] for x in f])) for _ in range(reps)]
    return np.mean(v), np.std(v)


rows = []


def add(name, f, sd, qwk, acc, swing):
    rows.append({"set": name, "FID": round(f, 1), "FID_sd": round(sd, 1), "QWK": round(qwk, 3), "acc": round(float(acc), 3), "swing": round(float(swing), 2)})
    print(rows[-1], flush=True)


# photos: the 1000 test eyes themselves, and after a plain encode + decode
src = pd.read_csv("out/fid_fair/cf_sources_v1.csv")
src = src[src.groupby("grade").cumcount() < 200]                 # the same 1000 test eyes as score_bench.py
meta = pd.read_csv("dataset/processed_images_metadata.csv").set_index("image_name")
names, y, net, pool = list(src.image_name), src.grade.values, Graders(), ThreadPoolExecutor(8)
for label, feats, path in (("real eyes", new("real"), lambda n: "dataset/processed_images/" + meta.at[n, "image_path"]),
                           ("VAE only, phase-2 decoder", old("vae_recon_vaeft"), lambda n: f"out/bench/img_dec_a1.00/{n}.png"),
                           ("VAE only, detail decoder", new("detail"), lambda n: f"out/bench/img_dec_detail/{n}.png")):
    r = [net(torch.stack(list(pool.map(read01, map(path, names[i:i + 50]))))) for i in range(0, len(names), 50)]
    e, c = (np.concatenate([x[k] for x in r]) for k in ("berens", "berens_pred"))
    add(label, fid(feats), 0, cohen_kappa_score(y, c, weights="quadratic"), (c == y).mean(), e[y == 4].mean() - e[y == 0].mean())

# edits of the same 1000 eyes to all five grades
for n in ["v3_p2dec", "v3"] + sys.argv[1:]:
    s = json.load(open(f"out/bench/scores/{n}.json"))
    add("edits: " + n, *draws(new, n), s["QWK"], s["acc"], s["swing"])

# new eyes from noise; their grade scores were computed on 2026-12-16 (2000 images per grade)
add("from noise: paper's model", *draws(old, "paper"), 0.779, 0.472, 3.38)
add("from noise: our v3, CFG 4", *draws(old, "ours_v3"), 0.641, 0.391, 2.99)
pd.DataFrame(rows).to_csv("out/bench/scoreboard.csv", index=False)
print("\n" + pd.DataFrame(rows).to_string(index=False))
