r"""Fine-tune v3 with new grade conditioning (opt-in; v3 and its training code are untouched).

Variants (flags), all starting from v3's weights with the new parts at zero, so step 0 == v3:
  --use_acq 1      condition on acquisition sharpness (ori.acq), dropped independently of the grade
  --cumulative 1   cumulative grade steps d_1..d_4 on top of v3's scalar grade embedding
  both 0           plain continued training: the control for "just more training + EMA"

Same objective as v3 (velocity MSE, uniform tau, 10 % label dropout, class-balanced sampler,
DiffusionTransform), plus an EMA of the weights.

Data (--split v3, default): EXACTLY v3's training split -- the patient-level GroupShuffleSplit
(10 %, seed 42) that get_dataloader made for v3 -- so every arm sees the data v3 saw and nothing
else; v3's validation split (1,932 images, never trained on by v3 or by these fine-tunes) is
where the diagnostic runs. 86 of the 1000 test eyes are in it. (--split holdout = drop every
patient of --holdout instead; that leaves only ~290 DR3 / ~150 DR4 images, too few.)

Diagnostic before and after: fixed-noise velocity MSE on up to --diag_n eyes per grade of v3's
validation split at 8 tau values (lower = the model explains unseen eyes better); for sharpness
arms with and without the sharpness input (does the model use it?). Saves the EMA weights (bf16
by default, ~0.9 GB) + meta.json with the settings and the diagnostic.

    python train_rf_acq.py --out out_rf_acq/acq --use_acq 1 --limit_steps 20      # dry run
    python train_rf_acq.py --out out_rf_acq/acq --use_acq 1 --epochs 10            # real run
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from ori.acq import ACQ_MEAN, ACQ_STD, sharpness            # noqa: E402
from ori.data import EyePacsDataset                         # noqa: E402
from ori.data.torchsampler import ImbalancedDatasetSampler  # noqa: E402
from ori.models.autoencoder import VAE                      # noqa: E402
from ori.models.dit_acq import dit_acq_from_v3              # noqa: E402

def v3_weights(exp):
    """checkpoints/model.pt, or the single .pt there (sample_rf.RFSampler takes the first .pt it finds)."""
    d = os.path.join(exp, "checkpoints")
    p = os.path.join(d, "model.pt")
    if not os.path.exists(p):
        pts = sorted(f for f in os.listdir(d) if f.endswith(".pt"))
        assert len(pts) == 1, f"expected model.pt or exactly one .pt in {d}, found {pts}"
        p = os.path.join(d, pts[0])
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="model_weights/RF_v3", help="v3 folder: hparams.yaml + checkpoints/model.pt")
    ap.add_argument("--init", default=None, help="start from this state dict instead of v3's model.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--use_acq", type=int, default=1)
    ap.add_argument("--cumulative", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--limit_steps", type=int, default=None, help="stop after N steps (dry run)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5, help="DiT weights (v3 trained at 5e-5)")
    ap.add_argument("--lr_new", type=float, default=2e-4, help="new zero-initialised parameters")
    ap.add_argument("--p_drop", type=float, default=0.1, help="grade dropout (as v3)")
    ap.add_argument("--p_acq_drop", type=float, default=0.1, help="sharpness dropout, independent of the grade")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--split", choices=["v3", "holdout"], default="v3")
    ap.add_argument("--split_seed", type=int, default=42, help="v3's cfg.seed")
    ap.add_argument("--holdout", nargs="*", default=["out/fid_fair/cf_sources_v1.csv", "out/fid_fair/cf_sources_dev.csv"],
                    help="--split holdout only")
    ap.add_argument("--holdout_patients", nargs="*", type=int, default=[39457, 13])
    ap.add_argument("--sharp_balance", type=float, default=0.0,
                    help="baseline 'rebalance the data': multiply the class-balanced sampling weights by "
                         "(p(s) / p(s | grade))^sharp_balance (decile histograms of the photo sharpness s, capped at "
                         "--ipw_cap), so every grade is drawn with the same sharpness mix. 0 = off (v3's sampler)")
    ap.add_argument("--ipw_cap", type=float, default=5.0)
    ap.add_argument("--acq_table", default="out/bench/acq_train.csv", help="per-image acq_patch_raw (sharpness)")
    ap.add_argument("--diag_n", type=int, default=100, help="eyes per grade for the diagnostic (DR3 has 74)")
    ap.add_argument("--save_dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--save_raw", type=int, default=0, help="also save the non-EMA weights")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--tiny", type=int, default=0, help="laptop smoke test: 2-block random DiT, no v3 weights")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    cfg = OmegaConf.load(os.path.join(a.exp, "hparams.yaml")).cfg
    TS = float(cfg.rectified_flow.timestep_scale) if "rectified_flow" in cfg else 999.0
    meta = pd.read_csv(cfg.data.csv_file)
    print(f"[ft] {vars(a)}", flush=True)

    # ---- model: v3 weights, new parts at zero ----------------------------------------------------
    if a.tiny:
        cfg.model.hidden_size, cfg.model.depth, cfg.model.num_heads = 192, 2, 3
        sd = None
    else:
        sd = torch.load(a.init or v3_weights(a.exp), map_location="cpu")
    model = dit_acq_from_v3(OmegaConf.to_container(cfg.model), sd, use_acq=bool(a.use_acq),
                            cumulative_grade=bool(a.cumulative)).to(dev)
    ema = dit_acq_from_v3(OmegaConf.to_container(cfg.model), None, use_acq=bool(a.use_acq),
                          cumulative_grade=bool(a.cumulative)).to(dev)
    ema.load_state_dict(model.state_dict()); ema.eval().requires_grad_(False)
    vae = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])
    vae.load_state_dict(torch.load(cfg.vae.checkpoint, map_location="cpu")); vae = vae.to(dev).eval().requires_grad_(False)
    new = [p for n, p in model.named_parameters() if n.startswith(("acq_embedder", "grade_steps"))]
    old = [p for n, p in model.named_parameters() if not n.startswith(("acq_embedder", "grade_steps"))]
    groups = [{"params": old, "lr": a.lr}] + ([{"params": new, "lr": a.lr_new}] if new else [])
    opt = torch.optim.AdamW(groups)
    print(f"[ft] DiT params {sum(p.numel() for p in old) / 1e6:.1f} M + new {sum(p.numel() for p in new) / 1e3:.1f} k", flush=True)

    # ---- data: v3's dataset and sampler, minus held-out patients ---------------------------------
    ds = EyePacsDataset(cfg.data.csv_file, cfg.data.root_dir, cfg, use_diffusion_transform=True)
    dfr = ds.data_frame
    grades_all = dfr["diagnosis_image_dr_level"].values.astype(int)
    pid = dfr["patient_id"].values
    tr_idx, va_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=a.split_seed)
                          .split(np.arange(len(dfr)), groups=pid))
    held = set(a.holdout_patients)
    if a.split == "holdout":
        for p in a.holdout:
            names = set(pd.read_csv(p).image_name)
            held |= set(meta.loc[meta.image_name.isin(names), "patient_id"])
        keep = np.flatnonzero(~dfr["patient_id"].isin(held).values)
    else:
        keep = tr_idx[~np.isin(pid[tr_idx], list(held))]
    train = Subset(ds, keep)
    va_names = sorted(dfr["image_name"].values[va_idx])
    print(f"[ft] {len(ds)} images | split {a.split}: {len(train)} training images "
          f"{np.bincount(grades_all[keep], minlength=5).tolist()} | v3 val split {len(va_idx)} images "
          f"{np.bincount(grades_all[va_idx], minlength=5).tolist()} (md5 of names "
          f"{hashlib.md5(','.join(va_names).encode()).hexdigest()[:10]})", flush=True)
    sampler = ImbalancedDatasetSampler(train)
    if a.sharp_balance > 0:
        st = pd.read_csv(a.acq_table).set_index("image_name")
        sv = st.loc[dfr["image_name"].values[keep], "acq_patch_raw"].to_numpy()
        gv = grades_all[keep]
        e = np.quantile(sv, np.linspace(0, 1, 11))
        e[0], e[-1] = -np.inf, np.inf
        b = np.clip(np.searchsorted(e, sv, side="right") - 1, 0, 9)
        p_s = np.bincount(b, minlength=10) / len(b)
        w = np.ones(len(b))
        for g in range(5):
            m = gv == g
            p_sg = np.bincount(b[m], minlength=10) / m.sum()
            w[m] = np.minimum(p_s[b[m]] / np.maximum(p_sg[b[m]], 1e-12), a.ipw_cap) ** a.sharp_balance
            w[m] /= w[m].mean()                                  # keep each grade's total weight
        sampler.weights = sampler.weights * torch.as_tensor(w, dtype=torch.float64)
        ess = [float(w[gv == g].sum() ** 2 / (w[gv == g] ** 2).sum()) for g in range(5)]
        print("[ft] sharpness-balanced sampling: mean sharpness per grade (raw) "
              + "/".join(f"{sv[gv == g].mean():.2f}" for g in range(5)) + " -> weighted "
              + "/".join(f"{np.average(sv[gv == g], weights=w[gv == g]):.2f}" for g in range(5))
              + " | effective images per grade " + "/".join(f"{x:.0f}" for x in ess), flush=True)
    loader = DataLoader(train, batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                        pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    total = a.limit_steps or int(a.epochs * len(loader))


    # ---- diagnostic: fixed-noise velocity MSE on held-out tuning eyes ----------------------------
    def diag_batches():
        d = pd.DataFrame({"image_name": dfr["image_name"].values[va_idx], "grade": grades_all[va_idx]})
        d = d[~d.image_name.isin(set(dfr["image_name"].values[keep]))]          # never trained on here
        d = d.sort_values("image_name")
        d = d[d.groupby("grade").cumcount() < a.diag_n].reset_index(drop=True)
        from ori.data import EPtransform
        tf = EPtransform((256, 256)); m = meta.set_index("image_name")
        from PIL import Image
        xs = []
        for n in d.image_name:
            im = tf(Image.open(cfg.data.root_dir + m.at[n, "image_path"]))
            if m.at[n, "image_side"] == "left":
                im = torch.flip(im, dims=[2])
            xs.append(im)
        return torch.stack(xs), torch.tensor(d.grade.values)


    DX, DY = diag_batches()
    TAUS = [0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 0.98]


    @torch.no_grad()
    def diagnostic(net, use_acq_now):
        g = torch.Generator(device="cpu").manual_seed(123)
        per, tot = torch.zeros(5), torch.zeros(5)
        for i in range(0, len(DX), 32):
            x, y = DX[i:i + 32].to(dev), DY[i:i + 32].to(dev)
            z = vae.encoder(x)[0]
            acq = sharpness(x) if use_acq_now else None
            for tau in TAUS:
                eps = torch.randn(z.shape, generator=g).to(dev)
                zt = (1 - tau) * z + tau * eps
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    v = net(zt, y.float(), torch.full((len(z),), tau * TS, device=dev), torch.zeros(len(z), device=dev),
                            None, None, acq=acq)
                err = ((v.float() - (eps - z)) ** 2).mean((1, 2, 3)).cpu()
                per.index_add_(0, y.cpu(), err); tot.index_add_(0, y.cpu(), torch.ones_like(err))
        per = per / tot
        return per.mean().item(), per.tolist()


    def report(tag):
        out = {}
        for name, use in ([("with sharpness", True), ("sharpness dropped", False)] if a.use_acq else [("", False)]):
            m, per = diagnostic(ema, use)
            out[name or "loss"] = (m, per)
            print(f"[diag] {tag} {name}: held-out velocity MSE {m:.5f} | per grade " + " / ".join(f"{p:.5f}" for p in per), flush=True)
        return out


    diag = {"before": report("v3 (step 0)")}

    # ---- train -----------------------------------------------------------------------------------
    step, t0, run = 0, time.time(), []
    ema_params, model_params = list(ema.parameters()), list(model.parameters())
    model.train()
    while step < total:
        for imgs, labels, _ in loader:
            imgs, labels = imgs.to(dev, non_blocking=True), labels.to(dev, non_blocking=True)
            with torch.no_grad():
                z = vae.encoder(imgs)[0]
                acq = sharpness(imgs) if a.use_acq else None
            n = z.shape[0]
            tau = torch.rand(n, device=dev)
            eps = torch.randn_like(z)
            zt = (1 - tau.view(-1, 1, 1, 1)) * z + tau.view(-1, 1, 1, 1) * eps
            lmask = torch.bernoulli(torch.full((n,), a.p_drop, device=dev))
            amask = torch.bernoulli(torch.full((n,), a.p_acq_drop, device=dev)) if a.use_acq else None
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v = model(zt, labels.float(), tau * TS, lmask, None, None, acq=acq, acq_mask=amask)
            loss = F.mse_loss(v.float(), eps - z)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, model_params, 1 - a.ema)
            run.append(loss.item()); step += 1
            if step % a.log_every == 0 or step == total:
                el = time.time() - t0
                extra = ""
                if a.cumulative:
                    extra += " | grade step norms " + "/".join(f"{x:.3f}" for x in model.grade_steps.norm(dim=1).tolist())
                if a.use_acq:
                    extra += f" | acq out-layer norm {model.acq_embedder.model[2].weight.norm().item():.3f}"
                print(f"[ft] step {step}/{total} loss {np.mean(run[-a.log_every:]):.4f} | {step / el:.2f} it/s, "
                      f"~{(total - step) / (step / el) / 60:.0f} min left{extra}", flush=True)
            if step >= total:
                break

    diag["after"] = report(f"EMA after {step} steps")

    # ---- save ------------------------------------------------------------------------------------
    dt = torch.bfloat16 if a.save_dtype == "bf16" else torch.float32
    torch.save({k: v.to(dt) if v.is_floating_point() else v for k, v in ema.state_dict().items()},
               os.path.join(a.out, "ema.pt"))
    if a.save_raw:
        torch.save({k: v.to(dt) if v.is_floating_point() else v for k, v in model.state_dict().items()},
                   os.path.join(a.out, "raw.pt"))
    json.dump({"args": vars(a), "steps": step, "acq_mean": ACQ_MEAN, "acq_std": ACQ_STD, "diag": diag,
               "train_images": int(len(train)), "minutes": (time.time() - t0) / 60},
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"[ft] saved {a.out}/ema.pt ({a.save_dtype}) after {step} steps, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
