r"""How out/gradeshift/pairs.pt and pool.pt were made on 2026-12-23 (they exist; run this only if they are lost, about 8 minutes).

    python small_p1/prep.py

pairs.pt: eyes of out/fid_fair/cf_sources_v1.csv that are not in the benchmark (and share no patient with it), with v3's edits to every lower grade
(PNG set out/fid_fair/cf_v3_heun0.8, CFG 4). pool.pt: up to 600 other training photos per grade, for ordinary generation.
"""
import sys, os, contextlib, io, time, numpy as np, pandas as pd, torch
os.chdir(os.environ.get("ODM_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
assert not os.path.exists("out/gradeshift/pairs.pt"), "pairs.pt exists already"
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = ["src", "fid_fair"]
from bench_metrics import read01
from ori.models.autoencoder import VAE
from ori.acq import MEAN, STD
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
with contextlib.redirect_stdout(io.StringIO()): vae = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])
vae.load_state_dict(torch.load("model_weights/VAE/checkpoints/model.pt", map_location="cpu")); vae = vae.cuda().eval()
M, S = torch.tensor(MEAN).view(1, 3, 1, 1).cuda(), torch.tensor(STD).view(1, 3, 1, 1).cuda(); pool = ThreadPoolExecutor(6); t0 = time.time(); per = int(sys.argv[1]) if len(sys.argv) > 1 else 600
load = lambda f: torch.stack([read01(p) for p in f])
def enc(files, flips=(0,)):
    out = [[] for _ in flips]; B = 16; js = [files[i:i + B] for i in range(0, len(files), B)]; fut = [pool.submit(load, j) for j in js[:6]]; k = 6
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        while fut:
            x = (fut.pop(0).result().cuda() - M) / S
            if k < len(js): fut.append(pool.submit(load, js[k])); k += 1
            for q, f in enumerate(flips): out[q].append(vae.encoder(x.flip(3) if f else x)[0].half().cpu())
    return torch.stack([torch.cat(o) for o in out])
def rt(z):
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(z), 8): x = (vae.decoder(z[i:i + 8].cuda().float()) * S + M).clamp(0, 1); out.append(vae.encoder((x - M) / S)[0].half().cpu())
    return torch.cat(out)
meta = pd.read_csv("dataset/processed_images_metadata.csv").set_index("image_name"); P = lambda n: "dataset/processed_images/" + meta.image_path[n]
a = pd.read_csv("out/fid_fair/cf_sources_v1.csv"); a["bench"] = a.groupby("grade").cumcount() < 200; bench = set(a[a.bench].image_name); bp = set(meta.loc[list(bench)].patient_id); val = set(pd.read_csv("out/bench/v3_val_split.csv").image_name)
tr = a[~a.bench & ~a.image_name.map(lambda n: meta.patient_id[n] in bp)].reset_index(drop=True); D = {"train_names": list(tr.image_name), "train_grades": torch.tensor(tr.grade.values)}; print("paired eyes per grade", np.bincount(tr.grade), flush=True)
D["edit"] = {}                                                                    # edit[h] = v3's edit to a LOWER grade h (CFG 4) of the eyes with grade > h (h = 0 also for DR0 eyes): (2 flips, n, 4, 64, 64)
D["edit_rows"] = {}
for h in range(4):
    rows = np.flatnonzero((tr.grade.values > h) | (h == 0)); D["edit_rows"][h] = torch.tensor(rows); D["edit"][h] = enc([f"out/fid_fair/cf_v3_heun0.8/{h}/{tr.image_name[i]}.png" for i in rows], (0, 1)); print("edit to", h, len(rows), f"{time.time() - t0:.0f}s", flush=True)
D["train_z"] = enc([P(n) for n in tr.image_name], (0, 1)); D["train_rt"] = torch.stack([rt(D["train_z"][0]), rt(D["train_z"][1])]); print("train round trips", f"{time.time() - t0:.0f}s", flush=True)
be = a[a.bench & (a.groupby("grade").cumcount() < 100)].reset_index(drop=True); D["test_names"], D["test_grades"] = list(be.image_name), torch.tensor(be.grade.values); D["test_v3edit0"] = enc([f"out/fid_fair/cf_v3_heun0.8/0/{n}.png" for n in be.image_name])[0]
D["test_z"] = enc([P(n) for n in be.image_name])[0]; D["test_rt"] = rt(D["test_z"]); torch.save(D, "out/gradeshift/pairs.pt"); print("saved pairs", f"{time.time() - t0:.0f}s", flush=True)
g = meta.diagnosis_image_dr_level; ok = [n for n in meta.index if n not in val and meta.patient_id[n] not in bp]; rng = np.random.default_rng(0); pick = []
for q in range(5): c = [n for n in ok if g[n] == q]; pick += list(rng.choice(c, min(per, len(c)), replace=False))
torch.save({"names": pick, "grades": torch.tensor([int(g[n]) for n in pick]), "z": enc([P(n) for n in pick])[0]}, "out/gradeshift/pool.pt"); print("saved pool", len(pick), f"{time.time() - t0:.0f}s", flush=True)
