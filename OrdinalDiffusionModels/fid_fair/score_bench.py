r"""Score counterfactual sets of the 1000 test eyes on one benchmark: realism, grade, faithfulness, acquisition.

A set is a PNG folder (<folder>/<target>/<image_name>.png, as gen_cf_ours.py / edit_paper.py write) or a latents
file from gen_cf_acq.py (decoded here with --decoder; the PNGs are cached in out/bench/img_<name>).

    python fid_fair/score_bench.py --set v3_cfg3=out/fid_fair/cf_v3_heun0.8_cfg3_vaeft
    python fid_fair/score_bench.py --set acq=out/bench/acq/latents_cfg3.pt --decoder out/vae_decoder_ft/vae_ft_ema.pt
    python fid_fair/score_bench.py --table
    python fid_fair/score_bench.py --compare acq v3_cfg3     # paired differences with 95 % intervals

Sources: the first --per_grade (200) eyes per grade of cf_sources_v1.csv. Real reference per grade: the eyes of
out/fid_fair/real_by_grade/<g> that are in no test or tuning set (1600 / 1238 / 1600 / 380 / 224 images).

realism   FID: Inception FD of all edits vs the 10k real pool (continuity with the scoreboard; the pool is mostly
          DR0, so it also measures grade mix). Per target t, KID x1000 (Inception, unbiased, full sets):
          KID_t      vs real grade-t eyes. It REWARDS copying dataset confounds: real DR4 photos are blurrier
                     (patch sharpness -0.71 SD vs DR0), so a model that blurs when it adds disease scores well.
          KID_acq_t  vs real grade-t eyes re-weighted so their acquisition sharpness (ori.acq) has the
                     distribution of the sources -- what an ideal edit, which keeps the source's camera and
                     focus, should look like. Floor: the real grade-t test eyes re-weighted the same way.
                     ESS_t = effective size of the re-weighted reference. KIDf_acq_t: same in fundus features.
          KID_same_t identity edits (target = source grade) vs real grade t; floor: the same real eyes.
grade     E[grade] per target: Berens plain EyePACS ResNet-50 (the grader used so far) and the robust one;
          QWK(target, argmax) and accuracy; calibration error vs the real sources' E per grade; swing
          E(DR4) - E(DR0); bleed (mean slope of E on the source grade); P(referable) (binary grader)
keep      PSNR and LPIPS-VGG vs the source: all edits, target = source, target != source
acquisition  Laplacian and vessel-contrast ratio edit / source (geometric means); sharpness change dS_t (SD
          units) per target and the blur gradient dS_4 - dS_0 (0 = the edit keeps the acquisition)
--compare A B: per metric (KID_acq_t and plain KID_t included), A - B on the full sets with a 95 % interval
          from 200 stratified half-samples of the source eyes (without replacement: the half-sample spread
          equals the full-set standard error), and how often the sign flips. Paired: both sets edit the same eyes.
Writes out/bench/scores/<name>.json and <name>_edits.csv (one row per edit).
"""
import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "fid_fair")]
from bench_metrics import DEV, FundusFeat, Graders, acq_weights, detail, ess, kid_full, read01   # noqa: E402

GRADES = [0, 1, 2, 3, 4]
MEAN = torch.tensor([0.3704248070716858, 0.2282254546880722, 0.13915641605854034]).view(1, 3, 1, 1)
STD = torch.tensor([0.23381589353084564, 0.1512117236852646, 0.09653093665838242]).view(1, 3, 1, 1)
OUT = "out/bench/scores"
FE = "out/bench/feats"

ap = argparse.ArgumentParser()
ap.add_argument("--set", action="append", default=[], help="name=path (PNG folder or latents .pt)")
ap.add_argument("--decoder", default="out/vae_decoder_ft/vae_ft_ema.pt", help="VAE state dict for latents")
ap.add_argument("--sources", default="out/fid_fair/cf_sources_v1.csv")
ap.add_argument("--per_grade", type=int, default=200)
ap.add_argument("--csv", default="dataset/processed_images_metadata.csv")
ap.add_argument("--root", default="dataset/processed_images/")
ap.add_argument("--table", action="store_true")
ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
ap.add_argument("--halves", type=int, default=200)
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
os.makedirs(FE, exist_ok=True)
SUF = "" if a.per_grade == 200 else f"_pg{a.per_grade}"


def fid_of(f, ref):
    from cleanfid import fid as cfid
    return float(cfid.frechet_distance(f.mean(0), np.cov(f, rowvar=False), ref.mean(0), np.cov(ref, rowvar=False)))


# ------------------------------------------------------------------ table / compare (no GPU needed)
def table():
    rows = [json.load(open(p)) for p in sorted(glob.glob(f"{OUT}/*.json"))]
    if not rows:
        print("nothing scored yet")
        return
    cols = ["name", "FID", "KID_acq", "KID", "KID_same", "QWK", "calib", "swing", "swing_robust", "bleed", "PSNR",
            "PSNR_same", "LPIPS", "lap", "vessel", "blur_gradient"]
    df = pd.DataFrame([{c: r.get(c) for c in cols} for r in rows])
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))
    print("\nper target DR0..DR4: KID_acq | E Berens | E robust | sharpness change (SD)")
    for r in rows:
        print(f"  {r['name']:26s} " + "/".join(f"{x:.1f}" for x in r["KID_acq_t"]) + " | "
              + "/".join(f"{x:.2f}" for x in r["E_t"]) + " | " + "/".join(f"{x:.2f}" for x in r["E_robust_t"])
              + " | " + "/".join(f"{x:+.2f}" for x in r["dS_t"]))
    probes = [(r["name"], f"out/bench/probe/{r['tag']}.csv") for r in rows]
    probes = [(n, p) for n, p in probes if os.path.exists(p)]
    if probes and os.path.exists("out/bench/probe/real.csv"):
        from sklearn.metrics import cohen_kappa_score
        rE = pd.read_csv("out/bench/probe/real.csv").groupby("grade").E.mean()
        print("\nRETFound probe referee (cluster): E per target | swing | QWK | calibration error; real eyes "
              + "/".join(f"{rE[g]:.2f}" for g in GRADES))
        for n, p in probes:
            d = pd.read_csv(p)
            E = d.groupby("target").E.mean()
            print(f"  {n:26s} " + "/".join(f"{E[t]:.2f}" for t in GRADES) + f" | {E[4] - E[0]:+.2f} | "
                  f"{cohen_kappa_score(d.target, d.pred, weights='quadratic'):.3f} | "
                  f"{np.mean([abs(E[t] - rE[t]) for t in GRADES]):.3f}")
    r = rows[0]
    print("  real floor KID_acq " + "/".join(f"{x:.1f}" for x in r["KID_acq_floor_t"]) + " | KID_same floor "
          + "/".join(f"{x:.1f}" for x in r["KID_same_floor_t"]) + " | ESS " + "/".join(f"{x:.0f}" for x in r["ESS_t"])
          + " | real E " + "/".join(f"{x:.2f}" for x in r["real_E"]))


def compare(n1, n2):
    d1, d2 = (pd.read_csv(f"{OUT}/{n}_edits.csv") for n in (n1, n2))
    m = d1.merge(d2, on=["image_name", "source", "target"], suffixes=("_1", "_2"))
    eyes = m.drop_duplicates("image_name")[["image_name", "source"]].reset_index(drop=True)
    pos = {n: i for i, n in enumerate(eyes.image_name)}
    m["eye"] = m.image_name.map(pos)
    ref = json.load(open(f"{OUT}/{n1}.json"))
    feats = {}
    for n in (n1, n2):
        tag = json.load(open(f"{OUT}/{n}.json"))["tag"]
        names_n = pd.read_csv(f"{OUT}/{n}_edits.csv").query("target == 0").image_name.tolist()
        order = [names_n.index(e) for e in eyes.image_name]
        feats[n] = [np.load(f"{FE}/{tag}_{t}_inc.npy")[order] for t in GRADES]
    REF = [np.load(f"{FE}/ref_grade{t}_inc.npy") for t in GRADES]
    S_src = np.array(ref["S_src"])[[ref["names"].index(e) for e in eyes.image_name]]
    WREF = [acq_weights(np.load(f"{FE}/ref_grade{t}_acq.npy"), S_src) for t in GRADES]

    def parts(fx, fy, wy):
        """kernel pieces of kid_full(fx[idx], fy, wy=wy) for any subset idx, computed once"""
        d = fx.shape[1]
        fx, fy = fx.astype(np.float64), fy.astype(np.float64)
        kxx = (fx @ fx.T / d + 1) ** 3
        np.fill_diagonal(kxx, 0)
        kyy = (fy @ fy.T / d + 1) ** 3
        np.fill_diagonal(kyy, 0)
        return kxx, wy @ kyy @ wy / (1 - wy @ wy), ((fx @ fy.T / d + 1) ** 3) @ wy

    def kid_idx(pc, idx):
        kxx, yy, kxy = pc
        n = len(idx)
        return 1000 * float(kxx[np.ix_(idx, idx)].sum() / (n * (n - 1)) + yy - 2 * kxy[idx].mean())

    PC = {n: [parts(feats[n][t], REF[t], WREF[t]) for t in GRADES] for n in (n1, n2)}
    PCU = {n: [parts(feats[n][t], REF[t], np.full(len(REF[t]), 1 / len(REF[t]))) for t in GRADES] for n in (n1, n2)}

    def stats(idx):
        sub = m[m.eye.isin(idx)]
        out = {}
        for k in ("1", "2"):
            g = sub.groupby("target")
            E, Er = g[f"E_{k}"].mean(), g[f"E_robust_{k}"].mean()
            dS = g[f"dS_{k}"].mean()
            out[k] = dict(
                **{f"E_{t}": E[t] for t in GRADES}, swing=E[4] - E[0], swing_robust=Er[4] - Er[0],
                PSNR=sub[f"psnr_{k}"].mean(), PSNR_same=sub[sub.source == sub.target][f"psnr_{k}"].mean(),
                LPIPS=sub[f"lpips_{k}"].mean(), lap=np.exp(np.log(sub[f"lap_{k}"]).mean()),
                vessel=np.exp(np.log(sub[f"vessel_{k}"]).mean()), blur_gradient=dS[4] - dS[0],
                **{f"KID_acq_{t}": kid_idx(PC[n1 if k == "1" else n2][t], idx) for t in GRADES},
                **{f"KID_{t}": kid_idx(PCU[n1 if k == "1" else n2][t], idx) for t in GRADES})
            out[k]["KID_acq"] = np.mean([out[k][f"KID_acq_{t}"] for t in GRADES])
            out[k]["KID"] = np.mean([out[k][f"KID_{t}"] for t in GRADES])     # plain: real grade-t eyes as they are
        return {s: out["1"][s] - out["2"][s] for s in out["1"]}, out

    full, both = stats(np.arange(len(eyes)))
    rng = np.random.default_rng(0)
    halves = []
    for _ in range(a.halves):
        idx = np.concatenate([rng.choice(np.flatnonzero(eyes.source.values == g), (eyes.source.values == g).sum() // 2,
                                         replace=False) for g in GRADES])
        halves.append(stats(idx)[0])
    print(f"{n1} - {n2} on {len(eyes)} shared eyes ({a.halves} stratified half-samples)")
    print(f"  {'metric':14s} {n1:>10s} {n2:>10s}   diff   [95 % interval]   sign flips")
    for s in full:
        h = np.array([x[s] for x in halves])
        se = h.std()
        print(f"  {s:14s} {both['1'][s]:10.3f} {both['2'][s]:10.3f} {full[s]:+8.3f} "
              f"[{full[s] - 1.96 * se:+.3f}, {full[s] + 1.96 * se:+.3f}]  {np.mean(np.sign(h) != np.sign(full[s])):.2f}")


if a.table:
    table()
    sys.exit(0)
if a.compare:
    compare(*a.compare)
    sys.exit(0)
if not a.set:
    ap.error("give --set name=path, --table or --compare A B")

# ------------------------------------------------------------------ scoring (GPU)
from cleanfid import fid as cfid                                  # noqa: E402
from cleanfid.inception_torchscript import InceptionV3W            # noqa: E402
import lpips                                                       # noqa: E402
from sklearn.metrics import cohen_kappa_score                      # noqa: E402
from torchvision.utils import save_image                           # noqa: E402
from ori.acq import sharpness                                      # noqa: E402
from ori.models.autoencoder import VAE                             # noqa: E402

src = pd.read_csv(a.sources)
src = src[src.groupby("grade").cumcount() < a.per_grade].reset_index(drop=True)
names, sgrades = list(src.image_name), src.grade.values
meta = pd.read_csv(a.csv).set_index("image_name")
X = torch.stack([read01(a.root + meta.at[n, "image_path"]) for n in names])
print(f"[bench] {len(names)} sources {np.bincount(sgrades).tolist()}", flush=True)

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


def grade_all(x):
    out = {}
    with torch.no_grad():
        for i in range(0, len(x), 50):
            for k, v in G(x[i:i + 50]).items():
                out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def sharp(x):
    return batched(lambda z: sharpness(z, normalized=False).numpy(), x, 100)


# real reference per grade: Inception + fundus features + sharpness, cached
P_i = np.load("out/fid_fair/feats/real_pool.npy")
excl = set(pd.read_csv(a.sources).image_name) | set(pd.read_csv("out/fid_fair/cf_sources_dev.csv").image_name)
REF_I, REF_F, REF_S = {}, {}, {}
for g in GRADES:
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
    REF_F[g], REF_S[g] = np.load(pf), np.load(ps)

# sources
SRC_I = inc_feats([a.root + meta.at[n, "image_path"] for n in names], "src" + SUF)
S_src = sharp(X)
g_src = grade_all(X)
D_src = np.array([detail(x) for x in X])
real_E = {g: float(g_src["berens"][sgrades == g].mean()) for g in GRADES}
W = {g: acq_weights(REF_S[g], S_src) for g in GRADES}
floors = dict(
    KID_acq_floor_t=[kid_full(SRC_I[sgrades == g], REF_I[g], wx=acq_weights(S_src[sgrades == g], S_src), wy=W[g])
                     for g in GRADES],
    KID_same_floor_t=[kid_full(SRC_I[sgrades == g], REF_I[g]) for g in GRADES],
    ESS_t=[ess(W[g]) for g in GRADES], ref_n=[len(REF_I[g]) for g in GRADES])
print("[bench] reference " + "/".join(str(n) for n in floors["ref_n"]) + " eyes, ESS after re-weighting "
      + "/".join(f"{x:.0f}" for x in floors["ESS_t"]) + " | real floor KID_acq "
      + "/".join(f"{x:.2f}" for x in floors["KID_acq_floor_t"]) + " | KID_same floor "
      + "/".join(f"{x:.2f}" for x in floors["KID_same_floor_t"]), flush=True)


def decode_latents(path, dst):
    d = torch.load(path, map_location="cpu")
    pos = {n: i for i, n in enumerate(d["names"])}
    missing = [n for n in names if n not in pos]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} test eyes missing (e.g. {missing[:2]}); merge the parts first")
    vae = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])
    vae.load_state_dict(torch.load(a.decoder, map_location="cpu"))
    vae = vae.to(DEV).eval()
    bs = 8                                      # 3 GB; 25 needs 8.7 GB, spills on an 8 GB GPU and runs 6x slower
    with torch.no_grad(), ThreadPoolExecutor(4) as pool:
        for t in GRADES:
            os.makedirs(f"{dst}/{t}", exist_ok=True)
            z = d["z"][t][[pos[n] for n in names]].float()
            jobs = []
            for i in range(0, len(z), bs):
                img = (vae.decoder(z[i:i + bs].to(DEV)).cpu() * STD + MEAN).clamp(0, 1)
                jobs += [pool.submit(save_image, im, f"{dst}/{t}/{n}.png") for n, im in zip(names[i:i + bs], img)]
            for j in jobs:
                j.result()                      # re-raise write errors, so a broken set never gets its stamp


def score(name, path):
    t0 = time.time()
    tag = name + SUF
    folder = path
    if path.endswith(".pt"):
        folder = f"out/bench/img_{name}"
        stamp, want = f"{folder}/decoded_with.txt", f"{os.path.abspath(path)}\n{os.path.abspath(a.decoder)}\n"
        if os.path.exists(stamp) and open(stamp).read() != want:    # never reuse images from another decoder
            raise SystemExit(f"{folder} holds images from other latents or another decoder (see {stamp}); "
                             f"give this set another name")
        if not all(os.path.exists(f"{folder}/{t}/{names[-1]}.png") for t in GRADES):
            decode_latents(path, folder)
            open(stamp, "w").write(want)
    rows, fi_all = [], []
    r = dict(name=name, tag=tag, path=path, decoder=a.decoder if path.endswith(".pt") else None, names=names,
             S_src=S_src.tolist(), real_E=[real_E[g] for g in GRADES], **floors,
             FID_t=[], KID_t=[], KID_acq_t=[], KIDf_acq_t=[], KID_same_t=[], E_t=[], E_robust_t=[], P_ref_t=[],
             lap_t=[], vessel_t=[], dS_t=[], PSNR_t=[], LPIPS_t=[])
    for t in GRADES:
        files = [f"{folder}/{t}/{n}.png" for n in names]
        miss = [f for f in files if not os.path.exists(f)]
        if miss:
            raise SystemExit(f"{name}: {len(miss)} edits missing for target {t}, e.g. {miss[0]}")
        imgs = torch.stack([read01(f) for f in files])
        fi = inc_feats(files, f"{tag}_{t}")
        fu = batched(ff, imgs)
        fi_all.append(fi)
        gr = grade_all(imgs)
        with torch.no_grad():
            lp = np.concatenate([L(imgs[i:i + 25].to(DEV) * 2 - 1, X[i:i + 25].to(DEV) * 2 - 1).flatten().cpu().numpy()
                                 for i in range(0, len(imgs), 25)])
        S_e = sharp(imgs)
        psnr = (10 * torch.log10(1 / ((imgs - X) ** 2).flatten(1).mean(1).clamp_min(1e-10))).numpy()
        det = np.array([detail(x) for x in imgs]) / D_src
        for j, n in enumerate(names):
            rows.append(dict(image_name=n, source=sgrades[j], target=t, E=gr["berens"][j], pred=gr["berens_pred"][j],
                             E_robust=gr["robust"][j], P_ref=gr["referable"][j], psnr=psnr[j], lpips=lp[j],
                             lap=det[j, 0], vessel=det[j, 1], dS=S_e[j] - S_src[j]))
        same = sgrades == t
        r["FID_t"].append(fid_of(fi, P_i))
        r["KID_t"].append(kid_full(fi, REF_I[t]))
        r["KID_acq_t"].append(kid_full(fi, REF_I[t], wy=W[t]))
        r["KIDf_acq_t"].append(kid_full(fu, REF_F[t], wy=W[t]))
        r["KID_same_t"].append(kid_full(fi[same], REF_I[t]))
        r["E_t"].append(float(gr["berens"].mean()))
        r["E_robust_t"].append(float(gr["robust"].mean()))
        r["P_ref_t"].append(float(gr["referable"].mean()))
        r["lap_t"].append(float(np.exp(np.log(det[:, 0]).mean())))
        r["vessel_t"].append(float(np.exp(np.log(det[:, 1]).mean())))
        r["dS_t"].append(float((S_e - S_src).mean()))
        r["PSNR_t"].append(float(psnr.mean()))
        r["LPIPS_t"].append(float(lp.mean()))
        print(f"  {name} target {t}: KID {r['KID_t'][-1]:.2f} KID_acq {r['KID_acq_t'][-1]:.2f} E {r['E_t'][-1]:.2f} "
              f"lap {r['lap_t'][-1]:.3f} dS {r['dS_t'][-1]:+.3f} PSNR {r['PSNR_t'][-1]:.2f}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/{tag}_edits.csv", index=False)
    E = d.groupby("target").E.mean()
    slopes = [np.polyfit(d[d.target == t].source, d[d.target == t].E, 1)[0] for t in GRADES]
    same, diff = d[d.source == d.target], d[d.source != d.target]
    r.update(FID=fid_of(np.concatenate(fi_all), P_i), KID=float(np.mean(r["KID_t"])),
             KID_acq=float(np.mean(r["KID_acq_t"])), KIDf_acq=float(np.mean(r["KIDf_acq_t"])),
             KID_same=float(np.mean(r["KID_same_t"])),
             QWK=float(cohen_kappa_score(d.target, d.pred, weights="quadratic")),
             acc=float((d.target == d.pred).mean()), calib=float(np.mean([abs(E[t] - real_E[t]) for t in GRADES])),
             swing=float(E[4] - E[0]), swing_robust=float(r["E_robust_t"][4] - r["E_robust_t"][0]),
             bleed=float(np.mean(slopes)), PSNR=float(d.psnr.mean()), PSNR_same=float(same.psnr.mean()),
             PSNR_diff=float(diff.psnr.mean()), LPIPS=float(d.lpips.mean()),
             lap=float(np.exp(np.log(d.lap).mean())), vessel=float(np.exp(np.log(d.vessel).mean())),
             blur_gradient=float(r["dS_t"][4] - r["dS_t"][0]), seconds=time.time() - t0)
    json.dump(r, open(f"{OUT}/{tag}.json", "w"), indent=1)
    print(f"[bench] {name}: FID {r['FID']:.2f} KID_acq {r['KID_acq']:.2f} KID {r['KID']:.2f} KID_same "
          f"{r['KID_same']:.2f} QWK {r['QWK']:.3f} calib {r['calib']:.3f} swing {r['swing']:+.2f} bleed "
          f"{r['bleed']:+.3f} PSNR {r['PSNR']:.2f} LPIPS {r['LPIPS']:.4f} lap {r['lap']:.3f} vessel {r['vessel']:.3f} "
          f"blur gradient {r['blur_gradient']:+.3f} ({r['seconds'] / 60:.1f} min)", flush=True)


for spec in a.set:
    nm, p = spec.split("=", 1)
    score(nm, p)
table()
