r"""Fine-tune v3 for a stronger grade shift. One script, one flag per plan; with no plan flag it is the control arm.
Same recipe as train_rf_acq.py (v3's split, sampler, transforms, velocity loss, 10 % grade dropout, EMA 0.999).

  P1   --pairs out/bench/pairs_v3_cfg4.pt      reverse pairs: healthier version in, real diseased photo out
  P2   --lora 8 --freeze 1                     cumulative grade LoRA   (control: the same plus --lora_gated 0)
  P4   --vis 1                                 show mostly photos whose disease can be seen
  P7   --vis_cond 1                            tell the model which photos look like their label
  P5a  --lesion_w 1.0                          lesion-weighted loss (needs --pairs)
  P5b  --adj_w 0.1                             the true grade must explain the photo better than its neighbour
  P5c  --grader_w 0.05 --grader <latent_grader.pt>    ordinal grader loss on the clean estimate
  also --use_acq 1                             photo sharpness as a condition (the project's other contribution)

    python train_rf_shift.py --out out_shift/test --tiny 1 --limit_steps 4 --workers 0 --exp model_weights/RF_v3_hparams_local
"""
import argparse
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
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = os.path.abspath(os.environ.get("ODM_ROOT", os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path[:0] = [os.path.join(ROOT, "src")]
from ori.acq import ACQ_MEAN, ACQ_STD, sharpness             # noqa: E402
from ori.data import EyePacsDataset                          # noqa: E402
from ori.data.torchsampler import ImbalancedDatasetSampler   # noqa: E402
from ori.models.autoencoder import VAE                       # noqa: E402
from ori.models.dit_shift import dit_shift_from_v3, is_new, save_shift   # noqa: E402
from ori.visible import looks_like_label, visible_weight                 # noqa: E402

P_GRADE = np.array([0.10, 0.10, 0.35, 0.30, 0.15])           # how often each real grade is drawn from the pairs


class WithFlag(Dataset):
    """The same photos; the third item is the P7 flag instead of the image quality."""
    def __init__(self, base, flag):
        self.base, self.flag = base, flag

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y, _ = self.base[i]
        return x, y, self.flag[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="model_weights/RF_v3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit_steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5, help="v3's weights")
    ap.add_argument("--lr_new", type=float, default=2e-4, help="new parameters")
    ap.add_argument("--p_drop", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--use_acq", type=int, default=0)
    ap.add_argument("--cumulative", type=int, default=0)
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--p_pair", type=float, default=0.6, help="share of each batch that comes from the pairs")
    ap.add_argument("--p_fwd", type=float, default=0.3, help="share of the pairs drawn from the forward rows (clean healthy photo in, detour out)")
    ap.add_argument("--p_same", type=float, default=0.25, help="share of the pairs where the source is the photo itself (keep it)")
    ap.add_argument("--sig_max", type=float, default=0.8, help="most noise mixed into the source (hides traces of removed lesions)")
    ap.add_argument("--lora", type=int, default=0)
    ap.add_argument("--lora_gated", type=int, default=1)
    ap.add_argument("--freeze", type=int, default=0, help="1: train only the new parameters")
    ap.add_argument("--vis", type=int, default=0)
    ap.add_argument("--vis_cond", type=int, default=0)
    ap.add_argument("--lesion_w", type=float, default=0.0)
    ap.add_argument("--adj_w", type=float, default=0.0)
    ap.add_argument("--adj_margin", type=float, default=0.005, help="relative margin of the neighbour-grade loss")
    ap.add_argument("--grader_w", type=float, default=0.0)
    ap.add_argument("--grader", default="out/gradeshift/latent_grader.pt")
    ap.add_argument("--diag_n", type=int, default=60)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cast = lambda: torch.autocast(dev.type, dtype=torch.bfloat16)
    os.makedirs(a.out, exist_ok=True)
    print(f"[shift] {vars(a)}", flush=True)

    # ---- model ---------------------------------------------------------------------------------------------------------
    cfg = OmegaConf.load(f"{a.exp}/hparams.yaml").cfg
    hp = OmegaConf.to_container(cfg.model)
    if a.tiny:
        hp.update(hidden_size=192, depth=2, num_heads=3)
    sd = None if a.tiny else torch.load(f"{a.exp}/checkpoints/model.pt", map_location="cpu")
    opts = dict(use_acq=bool(a.use_acq), cumulative_grade=bool(a.cumulative), src_cond=bool(a.pairs), vis_cond=bool(a.vis_cond), lora_rank=a.lora,
                lora_gated=bool(a.lora_gated))
    model = dit_shift_from_v3(hp, sd, **opts).to(dev)
    ema = dit_shift_from_v3(hp, None, **opts).to(dev)
    ema.load_state_dict(model.state_dict())
    ema.eval().requires_grad_(False)
    if a.freeze:
        for n, p in model.named_parameters():
            p.requires_grad_(is_new(n))
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    new, old = [p for n, p in named if is_new(n)], [p for n, p in named if not is_new(n)]
    opt = torch.optim.AdamW([g for g in ({"params": old, "lr": a.lr}, {"params": new, "lr": a.lr_new}) if g["params"]])
    print(f"[shift] trained: {sum(p.numel() for p in old) / 1e6:.1f} M of v3 + {sum(p.numel() for p in new) / 1e6:.2f} M new", flush=True)
    train_p = [p for _, p in named]
    ema_named = dict(ema.named_parameters())
    ema_p = [ema_named[n] for n, _ in named]
    vae = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])
    vae.load_state_dict(torch.load(cfg.vae.checkpoint, map_location="cpu"))
    vae = vae.to(dev).eval().requires_grad_(False)
    judge = None
    if a.grader_w:
        from ori.models.latent_grader import LatentGrader
        ck = torch.load(a.grader, map_location="cpu")
        judge = LatentGrader(ck["ch"]).to(dev).eval().requires_grad_(False)
        judge.load_state_dict(ck["sd"])

    # ---- photos: v3's own training split, the same for every arm (only the PAIRS leave out the benchmark patients) ------
    ds = EyePacsDataset(cfg.data.csv_file, cfg.data.root_dir, cfg, use_diffusion_transform=True)
    df = ds.data_frame
    gr, pid, names = df["diagnosis_image_dr_level"].values.astype(int), df["patient_id"].values, df["image_name"].values
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=42).split(np.arange(len(df)), groups=pid))
    tr = tr[~np.isin(pid[tr], [39457, 13])]                                      # two test patients of the project
    train = Subset(ds, tr)
    sampler = ImbalancedDatasetSampler(train)                                    # class-balanced, as v3
    if a.vis:                                                                    # P4
        w = visible_weight(names[tr], gr[tr])
        for g in range(5):
            w[gr[tr] == g] /= w[gr[tr] == g].mean()                              # every grade keeps its total weight
        sampler.weights = sampler.weights * torch.as_tensor(w, dtype=torch.float64)
    n_pair = int(round(a.p_pair * a.batch)) if a.pairs else 0
    flags = looks_like_label(names[tr], gr[tr]) if a.vis_cond else np.zeros(len(tr), np.float32)                      # P7
    if a.vis_cond:
        print("[shift] photos that look like their label: " + "/".join(f"{(flags[gr[tr] == g] > 0).mean():.2f}" for g in range(5)), flush=True)
    loader = DataLoader(WithFlag(train, flags), batch_size=a.batch - n_pair, sampler=sampler, num_workers=a.workers, pin_memory=True, drop_last=True,
                        persistent_workers=a.workers > 0)
    print(f"[shift] {len(train)} photos, batch = {a.batch - n_pair} unpaired + {n_pair} from pairs", flush=True)

    # ---- pairs (P1) ----------------------------------------------------------------------------------------------------
    if a.pairs:
        PR = torch.load(a.pairs, weights_only=False)
        pg = PR["grades"].numpy()
        pw = visible_weight(PR["names"], pg) if a.vis else np.ones(len(pg))
        fwd = PR["fwd"].numpy().astype(bool) if "fwd" in PR else np.zeros(len(pg), bool)
        prob = np.zeros(len(pg))
        for g in range(5):
            m = (pg == g) & ~fwd
            if m.any():
                prob[m] = P_GRADE[g] * pw[m] / pw[m].sum()
        prob /= prob.sum()
        if fwd.any():
            prob = prob * (1 - a.p_fwd) + fwd / fwd.sum() * a.p_fwd
        z_low = PR["z_low"].to(dev)                                              # 0.45 GB in fp16
        sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fid_fair"))      # encode the real photos (as they are and mirrored), pick the right one
        from encode_latents import encode
        uniq = sorted(set(PR["names"]))
        path = pd.read_csv(cfg.data.csv_file).set_index("image_name")["image_path"]
        zz, at = encode(vae, [cfg.data.root_dir + path[n] for n in uniq], (0, 1)), {n: i for i, n in enumerate(uniq)}
        z_real = zz[PR["flip"].long(), torch.tensor([at[n] for n in PR["names"]])].to(dev)
        lmap = PR["map"].to(dev)                                                 # where the disease was, 30 = average
        pgt, fwt, low = torch.as_tensor(pg, device=dev), torch.as_tensor(fwd, device=dev), PR["low"].to(dev)
        p_vis = torch.as_tensor(looks_like_label(PR["names"], pg), device=dev) if a.vis_cond else None
        if a.use_acq:
            t = pd.read_csv("out/bench/acq_train.csv").set_index("image_name")["acq_patch_raw"]
            p_acq = torch.tensor((t.loc[PR["names"]].to_numpy() - ACQ_MEAN) / ACQ_STD, dtype=torch.float32, device=dev).clamp(-4, 4)
        print(f"[shift] {len(pg)} pairs, per real grade {np.bincount(pg[~fwd], minlength=5).tolist()} + {fwd.sum()} forward rows, drawn "
              + "/".join(f"{prob[(pg == g) & ~fwd].sum():.2f}" for g in range(5)) + f" + {prob[fwd].sum():.2f}", flush=True)

    # ---- diagnostic on v3's validation photos (never trained on): loss, and how much worse the neighbour grade explains them
    def diagnostic():
        from ori.data import EPtransform
        from PIL import Image
        tf, rows = EPtransform((256, 256)), []
        d = pd.DataFrame({"n": names[va], "p": df["image_path"].values[va], "g": gr[va]}).sort_values("n")
        d = d[d.groupby("g").cumcount() < a.diag_n]
        gen = torch.Generator().manual_seed(123)
        with torch.no_grad(), cast():
            for i in range(0, len(d), 16):
                b = d.iloc[i:i + 16]
                z = vae.encoder(torch.stack([tf(Image.open(cfg.data.root_dir + p).convert("RGB")) for p in b.p]).to(dev))[0].float()
                g = torch.tensor(b.g.values, device=dev).float()
                wrong = torch.where(g == 4, g - 1, g + 1)
                acq = None                                                       # sharpness dropped: same input for every arm
                for tau in (0.2, 0.4, 0.6, 0.8):
                    eps = torch.randn(z.shape, generator=gen).to(dev)
                    zt, t = (1 - tau) * z + tau * eps, torch.full((len(z),), tau * 999.0, device=dev)
                    e = [((ema(zt, q, t, torch.zeros(len(z), device=dev), None, None, acq=acq).float() - (eps - z)) ** 2).mean((1, 2, 3)) for q in (g, wrong)]
                    rows.append(torch.stack([g, e[0], e[1]], 1).cpu())
        r = torch.cat(rows).numpy()
        out = [(r[r[:, 0] == g, 1].mean(), (r[r[:, 0] == g, 2].mean() / r[r[:, 0] == g, 1].mean() - 1) * 100) for g in range(5) if (r[:, 0] == g).any()]
        print("[diag] validation loss per grade " + "/".join(f"{x:.4f}" for x, _ in out) + " | neighbour grade is worse by "
              + "/".join(f"{y:+.2f}" for _, y in out) + " % (higher = the model uses the grade more)", flush=True)
        return out

    diag = {"before": diagnostic()}

    # ---- training ------------------------------------------------------------------------------------------------------
    model.train()
    step, t0, log = 0, time.time(), []
    while step < a.limit_steps:
        for imgs, labels, flag in loader:
            imgs, g = imgs.to(dev, non_blocking=True), labels.to(dev, non_blocking=True)
            with torch.no_grad(), cast():
                z0 = vae.encoder(imgs)[0].float()
            n1 = len(z0)
            acq = sharpness(imgs) if a.use_acq else None
            vis = flag.to(dev).float() if a.vis_cond else None
            src = src_mask = sig = wmap = None
            if a.pairs:
                k = torch.as_tensor(np.random.choice(len(pg), n_pair, p=prob), device=dev)
                zr, zl = z_real[k].float(), z_low[k].float()
                same = torch.rand(n_pair, device=dev) < a.p_same                 # "the source is the photo itself": learn to keep it
                up = fwt[k] & ~same                                              # forward row: the real photo is the input, the edit the target
                s = torch.where((same | up).view(-1, 1, 1, 1), zr, zl)
                tgt, lab = torch.where(up.view(-1, 1, 1, 1), zl, zr), torch.where(up, low[k], pgt[k])
                sg = torch.rand(n_pair, device=dev) * a.sig_max
                s = (1 - sg.view(-1, 1, 1, 1)) * s + sg.view(-1, 1, 1, 1) * torch.randn_like(s)
                if a.lesion_w:                                                   # weight 1 + lambda * (how much more than average the disease changed this spot)
                    m = 1 + a.lesion_w * (lmap[k][:, None].float() / 30 - 1).clamp(0, 8) * (~same).view(-1, 1, 1, 1)
                    wmap = torch.cat([torch.ones(n1, 1, 64, 64, device=dev), m / m.mean((2, 3), keepdim=True)])
                z0, g = torch.cat([z0, tgt]), torch.cat([g, lab])
                src = torch.cat([torch.zeros(n1, 4, 64, 64, device=dev), s])
                src_mask = torch.cat([torch.ones(n1, device=dev), torch.zeros(n_pair, device=dev)])
                sig = torch.cat([torch.zeros(n1, device=dev), sg])
                acq = torch.cat([acq, p_acq[k]]) if a.use_acq else None
                vis = torch.cat([vis, torch.where(up, 1.0, p_vis[k])]) if a.vis_cond else None
            B = len(z0)
            tau, eps = torch.rand(B, device=dev), torch.randn_like(z0)
            t4 = tau.view(-1, 1, 1, 1)
            zt, u = (1 - t4) * z0 + t4 * eps, eps - z0
            lmask = (torch.rand(B, device=dev) < a.p_drop).float()
            amask = (torch.rand(B, device=dev) < 0.1).float() if a.use_acq else None
            vmask = (torch.rand(B, device=dev) < 0.1).float() if a.vis_cond else None
            kw = dict(acq=acq, acq_mask=amask, src=src, src_mask=src_mask, src_sig=sig, vis=vis, vis_mask=vmask)
            with cast():
                v = model(zt, g.float(), tau * 999.0, lmask, None, None, **kw).float()
            err = (v - u) ** 2
            loss = (err if wmap is None else err * wmap).mean()
            if a.adj_w:                                                          # P5b, on images whose grade was not dropped
                up = torch.where(g == 0, 1, torch.where(g == 4, -1, torch.randint(0, 2, (B,), device=dev) * 2 - 1))
                with cast():
                    vw = model(zt, (g + up).float(), tau * 999.0, lmask, None, None, **kw).float()
                e, ew = err.mean((1, 2, 3)), ((vw - u) ** 2).mean((1, 2, 3))
                loss = loss + a.adj_w * (F.relu(e * (1 + a.adj_margin) - ew) / e.detach() * (1 - lmask)).mean()
            if judge is not None:                                                # P5c, only where the clean estimate is usable
                on = (tau > 0.1) & (tau < 0.7) & (lmask == 0)
                if on.any():
                    z_hat = (zt - t4 * v)[on]
                    lg = judge(z_hat, torch.full((len(z_hat),), 0.05, device=dev)).float()
                    y = (g[on][:, None] >= torch.arange(1, 5, device=dev)).float()
                    loss = loss + a.grader_w * (F.binary_cross_entropy_with_logits(lg, y, reduction="none").mean(1) * (1 - tau[on])).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_p, 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_p, train_p, 1 - a.ema)
            step += 1
            e = err.detach().mean((1, 2, 3))
            log.append((loss.item(), e[:n1].mean().item(), e[n1:].mean().item() if n_pair else np.nan))
            if step % a.log_every == 0 or step == a.limit_steps:
                m, el = np.mean(log[-a.log_every:], 0), time.time() - t0
                print(f"[shift] step {step}/{a.limit_steps} loss {m[0]:.4f} | unpaired {m[1]:.4f} | with source {f'{m[2]:.4f}' if n_pair else '-'} | "
                      f"{step / el:.2f} it/s, ~{(a.limit_steps - step) / (step / el) / 60:.0f} min left", flush=True)
            if step >= a.limit_steps:
                break
    diag["after"] = diagnostic()
    save_shift(os.path.join(a.out, "ema.pt"), ema.state_dict(), opts, only_new=bool(a.freeze))
    json.dump({"args": vars(a), "opts": opts, "steps": step, "diag": {k: [[float(x) for x in r] for r in v] for k, v in diag.items()},
               "minutes": (time.time() - t0) / 60}, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"[shift] saved {a.out}/ema.pt after {step} steps, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
