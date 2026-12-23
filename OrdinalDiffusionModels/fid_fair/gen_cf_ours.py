r"""Counterfactual FID, step 1: edit real eyes to every DR grade with OUR v3 model.

The paper-style FID (gen_ours.py) scores images made from pure noise. Our tool edits
a real photo instead, so this script scores what the tool actually outputs:

  sources : --per_grade real eyes of each grade, drawn from the real_by_grade sets of
            make_real_pool.py, so none of them is in the 10k real FID pool
            (or, with --sources, the first --per_grade of each grade in an earlier
            run's sources.csv, so a new setting is scored on the same eyes)
  edit    : cf_v3.py's default method, Heun inversion at tau 0.8. Each source is
            inverted ONCE (source grade, w = 1, tau 0 -> tau_start) and that latent is
            then generated to all five targets (tau_start -> 0) at every --cfg value.
            This is exactly RectifiedFlowSampler.edit_inversion; the shared
            inversion is just computed once instead of five (x n_cfg) times. No noise
            is drawn, so the output is deterministic.
  output  : one folder per TARGET grade, each mixing all five source grades
            (400 + 400 + 400 + 400 + 400 = 2000 by default)

    python fid_fair/gen_cf_ours.py --verify --limit 4          # quick check, 4 sources
    python fid_fair/gen_cf_ours.py                              # all 2000 sources, CFG 4
    python fid_fair/gen_cf_ours.py --part 2 --nparts 5          # one slice (Slurm array)
    python fid_fair/gen_cf_ours.py --sources out/fid_fair/cf_sources_v1.csv \
        --per_grade 200 --cfg 2 3                               # same eyes, other guidance
    python fid_fair/gen_cf_ours.py --sources out/fid_fair/cf_sources_v1.csv --per_grade 200 \
        --cfg 3 --vae out/vae_decoder_ft/vae_ft_ema.pt \
        --out out/fid_fair/cf_v3_heun0.8_cfg3_vaeft            # same eyes, fine-tuned decoder

Output: out/fid_fair/cf_v3_heun0.8/<target grade>/<source image_name>.png   (CFG 4)
        out/fid_fair/cf_v3_heun0.8_cfg<c>/...                                (other CFG)
        <each folder>/sources.csv  (image_name, source grade)
Resumable: a source whose outputs all exist (every target, every CFG) is skipped.

Note: v3 was trained on every image of the dataset except patients 39457 and 13, so
the sources are training images (as is the paper's real FID pool). The edited
outputs themselves are new images; the model may just know the source anatomy well.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms import v2
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ori.rf_sampler import RectifiedFlowSampler  # noqa: E402
from sample_rf import RFSampler, denormalize     # noqa: E402

# training normalisation, as in cf_v3.py / sample_rf.denormalize
MEAN = [0.3704248070716858, 0.2282254546880722, 0.13915641605854034]
STD = [0.23381589353084564, 0.1512117236852646, 0.09653093665838242]
GRADES = [0, 1, 2, 3, 4]

ap = argparse.ArgumentParser()
ap.add_argument("--per_grade", type=int, default=400, help="sources per source grade")
ap.add_argument("--real_sets", default="out/fid_fair/real_sets.csv",
                help="written by make_real_pool.py; sources come from its gradeN sets")
ap.add_argument("--sources", default=None,
                help="reuse an earlier run's sources.csv: its first --per_grade eyes of each grade")
ap.add_argument("--csv", default="dataset/processed_images_metadata.csv")
ap.add_argument("--root", default="dataset/processed_images/")
ap.add_argument("--exp", default="model_weights/RF_v3")
ap.add_argument("--vae", default=None,
                help="full VAE state dict to use instead of the one in --exp's config (e.g. the "
                     "fine-tuned decoder out/vae_decoder_ft/vae_ft_ema.pt); needs --out")
ap.add_argument("--out", default=None,
                help="output folder (one CFG) or prefix (several: <out>_cfg<c>); "
                     "default out/fid_fair/cf_v3_heun<tau>[_cfg<c> unless c = 4]")
ap.add_argument("--tau", type=float, default=0.8)
ap.add_argument("--cfg", type=float, nargs="+", default=[4.0], help="one or more guidance scales")
ap.add_argument("--gi", type=float, nargs=2, default=None, metavar=("TAU_LO", "TAU_HI"),
                help="guidance interval: CFG only for TAU_LO <= tau <= TAU_HI of the generation, "
                     "plain conditional elsewhere (default: CFG at every step); needs --out")
ap.add_argument("--steps", type=int, default=25, help="Heun steps (2 model calls each)")
ap.add_argument("--batch", type=int, default=16, help="sources per batch (x5 targets x2 CFG)")
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--nparts", type=int, default=1)
ap.add_argument("--limit", type=int, default=None, help="only the first N sources of this part")
ap.add_argument("--verify", action="store_true",
                help="check the shared inversion against edit_inversion on 2 sources first")
ap.add_argument("--seed", type=int, default=0, help="which sources are drawn")
a = ap.parse_args()
if (a.vae or a.gi) and not a.out:
    # the default folders hold full-guidance edits decoded by the original VAE; resuming into them would mix settings
    ap.error("--vae and --gi need --out (a folder of their own)")
if a.gi and not 0.0 <= a.gi[0] < a.gi[1]:
    ap.error(f"--gi needs 0 <= TAU_LO < TAU_HI, got {a.gi}")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def out_root(c):
    if a.out:
        return a.out if len(a.cfg) == 1 else f"{a.out}_cfg{c:g}"
    return f"out/fid_fair/cf_v3_heun{a.tau}" + ("" if c == 4 else f"_cfg{c:g}")


# ---- sources: same draw on every part and every rerun --------------------------------
sets = pd.read_csv(a.real_sets)
if a.sources:
    prev = pd.read_csv(a.sources)
    src = prev[prev.groupby("grade").cumcount() < a.per_grade].reset_index(drop=True)
    short = src["grade"].value_counts().reindex(GRADES, fill_value=0)
    if (short < a.per_grade).any():
        raise SystemExit(f"{a.sources} has only {short.tolist()} sources per grade (< {a.per_grade})")
else:
    rng = np.random.default_rng(a.seed)
    rows = []
    for g in GRADES:
        names = sorted(sets.loc[sets["set"] == f"grade{g}", "image_name"])
        if len(names) < a.per_grade:
            raise SystemExit(f"grade {g}: only {len(names)} held-out images (< {a.per_grade})")
        rows += [(n, g) for n in rng.choice(names, a.per_grade, replace=False)]
    order = np.random.default_rng(a.seed + 1).permutation(len(rows))   # mix grades across parts
    src = pd.DataFrame([rows[i] for i in order], columns=["image_name", "grade"])
pool = set(sets.loc[sets["set"] == "pool", "image_name"])
assert not pool & set(src["image_name"]), "a source is in the FID pool"
for c in a.cfg:
    os.makedirs(out_root(c), exist_ok=True)
    for g in GRADES:
        os.makedirs(os.path.join(out_root(c), str(g)), exist_ok=True)
    if a.part == 0:
        src.to_csv(os.path.join(out_root(c), "sources.csv"), index=False)
meta = pd.read_csv(a.csv).set_index("image_name")
mine = src.iloc[a.part::a.nparts].reset_index(drop=True)
if a.limit:
    mine = mine.iloc[:a.limit]
done = lambda n: all(os.path.exists(os.path.join(out_root(c), str(t), f"{n}.png"))
                     for c in a.cfg for t in GRADES)
todo = mine[[not done(n) for n in mine["image_name"]]].reset_index(drop=True)
print(f"[gen_cf] part {a.part}/{a.nparts}: {len(mine)} sources "
      f"({mine['grade'].value_counts().sort_index().tolist()} per grade), {len(todo)} to do | "
      f"tau {a.tau} cfg {a.cfg} heun steps {a.steps} -> {[out_root(c) for c in a.cfg]}", flush=True)

# ---- model ---------------------------------------------------------------------------
S = RFSampler(exp_path=a.exp, cfg_scale=a.cfg[0], num_steps=a.steps)
assert S.retfound_encoder is None, "expected the v3 model (no structure encoder)"
if a.vae:
    S.vae.load_state_dict(torch.load(a.vae, map_location=S.device))
    print(f"[gen_cf] VAE weights from {a.vae}", flush=True)
rf = RectifiedFlowSampler(model=S.model, vae=S.vae, num_steps=a.steps, cfg_scale=a.cfg[0],
                          timestep_scale=S.timestep_scale,
                          guidance_interval=tuple(a.gi) if a.gi else None)
if a.gi:
    print(f"[gen_cf] guidance interval: CFG only for {a.gi[0]} <= tau <= {a.gi[1]}", flush=True)
dev = S.device
tf = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean=MEAN, std=STD)])


def load(names):
    ims = []
    for n in names:
        im = Image.open(a.root + meta.at[n, "image_path"]).convert("RGB")
        assert im.size == (256, 256), f"{n}: {im.size}, expected the preprocessed 256x256"
        ims.append(tf(im))
    return torch.stack(ims).to(dev)


@torch.no_grad()
def edit_all(x, src_grades):
    """(B,3,H,W) sources -> {cfg: (5,B,3,H,W) edits, target-major}."""
    B = x.shape[0]
    z0, _ = S.vae.encoder(x)
    s = torch.tensor(src_grades, dtype=torch.float32, device=dev)
    z_tau = rf._integrate(z0, 0.0, a.tau, s, 1.0, "heun")                  # shared inversion
    tgt = torch.tensor(GRADES, dtype=torch.float32, device=dev).repeat_interleave(B)
    res = {}
    for c in a.cfg:
        z = rf._integrate(z_tau.repeat(len(GRADES), 1, 1, 1), a.tau, 0.0, tgt, c, "heun")
        img = torch.cat([denormalize(S.vae.decoder(ch)).clamp(0, 1) for ch in z.split(4 * B)])
        res[c] = img.view(len(GRADES), B, *img.shape[1:])
    return res


if a.verify and len(mine):
    v = mine.iloc[:2]
    x = load(v["image_name"])
    shared = edit_all(x, v["grade"].tolist())
    with torch.no_grad():
        z0, _ = S.vae.encoder(x)
        for c in a.cfg:
            rf.cfg_scale = c
            for j, g in enumerate(v["grade"]):
                ref = rf.edit_inversion(z0[j:j + 1].repeat(5, 1, 1, 1),
                                        torch.tensor(GRADES, dtype=torch.float32, device=dev),
                                        tau_start=a.tau, source_labels=torch.full((5,), float(g), device=dev),
                                        w_invert=1.0, solver="heun")
                ref = denormalize(S.vae.decoder(ref)).clamp(0, 1)
                print(f"[verify] cfg {c:g} {v['image_name'].iloc[j]} (DR{g}): max |shared - edit_inversion| = "
                      f"{(ref - shared[c][:, j]).abs().max().item():.2e} (pixel range 0-1)", flush=True)
        rf.cfg_scale = a.cfg[0]

t0 = time.time()
for i in range(0, len(todo), a.batch):
    b = todo.iloc[i:i + a.batch]
    out = edit_all(load(b["image_name"]), b["grade"].tolist())
    for c in a.cfg:
        for t in GRADES:
            for n, im in zip(b["image_name"], out[c][t]):
                save_image(im, os.path.join(out_root(c), str(t), f"{n}.png"))
    el = time.time() - t0
    k = i + len(b)
    print(f"  {k}/{len(todo)} sources ({el / 60:.1f} min, ~{el / k * (len(todo) - k) / 60:.0f} min left)",
          flush=True)

print(f"[gen_cf] part {a.part} done -> {[out_root(c) for c in a.cfg]}", flush=True)
