r"""Fine-tune ONLY the VAE decoder (encoder frozen) with L1 + LPIPS + a PatchGAN adversarial loss.

Why: on 1000 real eyes the VAE round trip alone costs ~80% of the edits' realism loss (FID 9.3 -> 17.1)
and caps PSNR at 37.6 dB. The original VAE was trained on ~3,500 images (the dataset before it was
expanded to 19,165) with L1 + KL + LPIPS and no adversarial term.
The encoder is frozen, so the latent space does not change and the trained rectified-flow DiT (v3)
works unchanged with the new decoder (the same idea as Stable Diffusion's sd-vae-ft-mse).

Nothing in the existing code is modified: the VAE class, the dataset class and the DiT's training
transform are imported as they are. The decoder is trained on the same augmented images the DiT saw
(DiffusionTransform: +-15 deg rotation, flips, slight colour jitter), so it learns to decode the
latents the DiT produces.

    python train_vae_decoder_ft.py --steps 40 --batch 4 --disc_start 20 --out out/vae_dec_smoke   # smoke test
    python train_vae_decoder_ft.py                                                             # full run
    python train_vae_decoder_ft.py --vae out/vae_decoder_ft/vae_ft_ema.pt --latent mean --disc_start 999999 \
        --hf_weight 1.0 --energy_weight 2.0 --steps 4000 --batch 4 --out out/vae_dec_detail   # detail calibration

Detail calibration (opt-in, 2026-12-22; defaults 0 = the behaviour above): the phase-2 decoder smooths
away ~18 % of fine detail and vessel contrast (Laplacian / black-top-hat ratios 0.82 vs the source).
--hf_weight     L1 between the high-pass bands (x - Gaussian(x, --hf_sigma)) of output and target
--energy_weight L1 between the LOCAL high-pass energy (Gaussian(|high-pass|, --energy_sigma)): asks for
                the right AMOUNT of fine detail in each neighbourhood even where its exact position is
                uncertain, which plain L1/LPIPS regress towards zero (blur).
Validation then also prints the detail ratio (Laplacian variance of the green channel in the field of view,
EMA output / source; 1.0 = calibrated).

Held out from training: every patient with an eye in --holdout (default: the 2000 counterfactual-FID
source eyes) plus --exclude_patients (the v3 held-out patients 39457 and 13). Validation uses --n_val
of the held-out eyes, loaded exactly like the evaluation scripts (no augmentation, no left-eye flip),
and decodes mu, as the editing pipeline does.

Output in --out:
  ckpt.pt          resumable state (decoder, EMA decoder, discriminator, optimisers, step)
  vae_ft_ema.pt    full VAE state dict = original encoder + EMA decoder   (use this one)
  vae_ft_raw.pt    full VAE state dict = original encoder + raw decoder
                   both load like model_weights/VAE/checkpoints/model.pt
  val_grid.png     rows: real / original decoder / fine-tuned (EMA) decoder, 8 held-out eyes
A run that stops (time limit, crash) resumes from ckpt.pt when started again with the same --out.
"""
import argparse
import copy
import math
import os
import sys
import time
from types import SimpleNamespace

import lpips
import torchvision.transforms.functional as TF
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import v2
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ori.data import EyePacsDataset           # noqa: E402  (unchanged dataset class: filters + left-eye flip)
from ori.models.autoencoder import VAE        # noqa: E402

# training normalisation, as in ori.data / sample_rf.denormalize
MEAN = [0.3704248070716858, 0.2282254546880722, 0.13915641605854034]
STD = [0.23381589353084564, 0.1512117236852646, 0.09653093665838242]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vae", default="model_weights/VAE/checkpoints/model.pt", help="current VAE (encoder kept)")
    ap.add_argument("--csv", default="dataset/processed_images_metadata.csv")
    ap.add_argument("--root", default="dataset/processed_images/")
    ap.add_argument("--holdout", default="out/fid_fair/cf_sources_v1.csv",
                    help="CSV with an image_name column; all images of these patients are held out")
    ap.add_argument("--exclude_patients", type=int, nargs="*", default=[39457, 13])
    ap.add_argument("--out", default="out/vae_decoder_ft")
    ap.add_argument("--steps", type=int, default=20000, help="total generator steps")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5, help="decoder learning rate")
    ap.add_argument("--lr_disc", type=float, default=2e-5)
    ap.add_argument("--lpips_weight", type=float, default=0.5, help="as in the original VAE training")
    ap.add_argument("--disc_weight", type=float, default=0.5, help="scales the adaptive GAN weight")
    ap.add_argument("--disc_start", type=int, default=2000, help="steps of L1+LPIPS only before the GAN starts")
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay of the decoder weights")
    ap.add_argument("--latent", choices=["sample", "mean"], default="sample",
                    help="decode z = mu + sigma*eps (as the VAE was trained) or z = mu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n_val", type=int, default=64)
    ap.add_argument("--eval_per_grade", type=int, default=200,
                    help="validation skips the first N eyes per grade of --holdout (the later test set)")
    ap.add_argument("--psnr_tol", type=float, default=0.5,
                    help="'best' checkpoint = lowest val LPIPS with PSNR >= original decoder's - this (dB)")
    ap.add_argument("--aug", choices=["diffusion", "flip"], default="diffusion",
                    help="training images: the DiT's DiffusionTransform (default; its nearest-neighbour rotation "
                         "makes targets the decoder cannot reproduce exactly) or un-augmented + random h-flip")
    ap.add_argument("--hf_weight", type=float, default=0.0, help="high-pass L1 (0 = off, the original loss)")
    ap.add_argument("--energy_weight", type=float, default=0.0, help="local high-pass energy L1 (0 = off)")
    ap.add_argument("--hf_sigma", type=float, default=1.0)
    ap.add_argument("--energy_sigma", type=float, default=4.0)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.steps <= 0 or a.batch <= 0 or a.n_val <= 0:
        ap.error("--steps, --batch and --n_val must be positive")
    if not 0.0 <= a.ema < 1.0:
        ap.error("--ema must be in [0, 1)")
    return a


class NLayerDiscriminator(nn.Module):
    """PatchGAN discriminator (pix2pix / taming-transformers layout): one logit per ~70x70 patch."""

    def __init__(self, in_ch=3, ndf=64, n_layers=3):
        super().__init__()
        layers = [nn.Conv2d(in_ch, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers + 1):
            prev, mult = mult, min(2 ** n, 8)
            stride = 2 if n < n_layers else 1
            layers += [nn.Conv2d(ndf * prev, ndf * mult, 4, stride, 1, bias=False),
                       nn.BatchNorm2d(ndf * mult), nn.LeakyReLU(0.2, True)]
        layers += [nn.Conv2d(ndf * mult, 1, 4, 1, 1)]
        self.main = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.main(x)


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(a.out, exist_ok=True)
    amp = dict(device_type="cuda", dtype=torch.bfloat16)
    m_ = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    s_ = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    to01 = lambda x: x * s_ + m_                                   # normalised -> 0..1 (unclamped)

    # ---- data: training set without the held-out patients --------------------------------------
    for p in (a.vae, a.csv, a.holdout):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
    meta = pd.read_csv(a.csv).set_index("image_name")
    hold_names = pd.read_csv(a.holdout)["image_name"].tolist()
    unknown = [n for n in hold_names if n not in meta.index]
    if unknown:
        raise SystemExit(f"{len(unknown)} holdout images are not in {a.csv}, e.g. {unknown[:3]}")
    hold_patients = set(meta.loc[hold_names, "patient_id"].astype(int)) | set(a.exclude_patients)

    cfg = SimpleNamespace(data=SimpleNamespace(image_resolution=256))
    ds = EyePacsDataset(csv_file=a.csv, root_dir=a.root, cfg=cfg, use_diffusion_transform=(a.aug == "diffusion"))
    keep = np.flatnonzero(~ds.data_frame["patient_id"].astype(int).isin(hold_patients).values)
    if len(keep) < a.batch:
        raise SystemExit(f"only {len(keep)} training images left after the holdout")
    train_ds = Subset(ds, keep)
    assert not set(ds.data_frame["patient_id"].iloc[keep].astype(int)) & hold_patients
    loader = DataLoader(train_ds, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                        pin_memory=True, persistent_workers=a.workers > 0)
    print(f"[data] {len(ds)} usable images, {len(hold_patients)} held-out patients -> {len(keep)} for training "
          f"({len(keep) // a.batch} steps/epoch)", flush=True)

    # validation: held-out eyes, loaded like the evaluation scripts (no augmentation, no flip).
    # If the holdout CSV has a grade column, skip its first --eval_per_grade eyes of each grade (the
    # set the decoder is evaluated on afterwards), so checkpoint selection never sees the test eyes.
    hold = pd.read_csv(a.holdout)
    if "grade" in hold.columns and a.eval_per_grade > 0:
        hold = hold[hold.groupby("grade").cumcount() >= a.eval_per_grade]
    val_names = hold["image_name"].tolist()[:a.n_val]
    if not val_names:
        raise SystemExit("no validation eyes left: lower --eval_per_grade or use a larger --holdout")
    val_tf = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
    x_val = torch.stack([val_tf(Image.open(a.root + meta.at[n, "image_path"]).convert("RGB"))
                         for n in val_names]).to(dev)

    # ---- models --------------------------------------------------------------------------------
    vae = VAE(in_channels=3, latent_channels=4, ch_mult=[1, 2, 4])     # same constructor as sample_rf.py
    vae.load_state_dict(torch.load(a.vae, map_location="cpu"))
    vae = vae.to(dev)
    enc, dec = vae.encoder.eval(), vae.decoder.train()
    enc.requires_grad_(False)
    dec0 = copy.deepcopy(dec).eval().requires_grad_(False)                # original decoder (baseline)
    dec_ema = copy.deepcopy(dec).eval().requires_grad_(False)
    disc = NLayerDiscriminator().to(dev).train()
    lp = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval().requires_grad_(False)
    opt_g = torch.optim.Adam(dec.parameters(), lr=a.lr, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(disc.parameters(), lr=a.lr_disc, betas=(0.5, 0.9))
    last_w = dec.conv_out.weight

    step = 0
    best = dict(lpips=math.inf, psnr=None, step=None)
    ck = os.path.join(a.out, "ckpt.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location="cpu")
        dec.load_state_dict(st["decoder"]); dec_ema.load_state_dict(st["decoder_ema"])
        disc.load_state_dict(st["disc"]); opt_g.load_state_dict(st["opt_g"]); opt_d.load_state_dict(st["opt_d"])
        step = st["step"]
        best = st.get("best", best)
        print(f"[resume] from {ck} at step {step}", flush=True)

    def full_state(d):
        """Full VAE state dict: original (frozen) encoder + the given decoder."""
        full = {**{f"encoder.{k}": v.detach().cpu() for k, v in enc.state_dict().items()},
                **{f"decoder.{k}": v.detach().cpu() for k, v in d.state_dict().items()}}
        assert set(full) == set(vae.state_dict()), "state dict keys differ from the VAE"
        return full

    def lpips_pm1(x, y):
        # exactly the original VAE criterion: denormalise, clamp to 0..1, map to -1..1
        return lp(to01(x).clamp(0, 1) * 2 - 1, to01(y).clamp(0, 1) * 2 - 1).mean()

    def d_in(x):                       # discriminator input in -1..1 (unclamped, keeps gradients)
        return to01(x) * 2 - 1

    def gblur(x, sigma):
        k = 2 * math.ceil(3 * sigma) + 1
        return TF.gaussian_blur(x, [k, k], [sigma, sigma])

    def highpass(x01):
        return x01 - gblur(x01, a.hf_sigma)

    def detail_losses(r, x):
        """(high-pass L1, local high-pass energy L1) between output r and target x, both normalised."""
        hr, hx = highpass(to01(r)), highpass(to01(x))
        hf = F.l1_loss(hr, hx)
        en = F.l1_loss(gblur(hr.abs(), a.energy_sigma), gblur(hx.abs(), a.energy_sigma))
        return hf, en

    LAPK = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]], device=dev).view(1, 1, 3, 3)

    def lap_logvar(x01):
        """log Laplacian variance of the green channel (0-255) inside the eroded field of view, per image."""
        x255 = x01.clamp(0, 1) * 255
        fov = (x255.amax(1, keepdim=True) > 20).float()
        fov = -F.max_pool2d(-fov, 9, stride=1, padding=4)
        lap = F.conv2d(x255[:, 1:2], LAPK, padding=1)
        n = fov.sum((1, 2, 3)).clamp_min(1)
        m1 = (lap * fov).sum((1, 2, 3)) / n
        return torch.log((((lap - m1.view(-1, 1, 1, 1)) ** 2) * fov).sum((1, 2, 3)) / n)

    @torch.no_grad()
    def validate(tag):
        mu = torch.cat([enc(c)[0] for c in x_val.split(16)])         # chunks keep memory small
        rows = {}
        for name, d in (("original", dec0), ("raw", dec), ("ema", dec_ema)):
            was_training = d.training
            d.eval()
            r = torch.cat([to01(d(c)).clamp(0, 1) for c in mu.split(16)])
            d.train(was_training)
            x01 = to01(x_val).clamp(0, 1)
            mse = ((r - x01) ** 2).flatten(1).mean(1).clamp_min(1e-10)
            rows[name] = (float((10 * torch.log10(1 / mse)).mean()), float((r - x01).abs().mean()),
                          float(torch.cat([lp(rc * 2 - 1, xc * 2 - 1).flatten()
                                           for rc, xc in zip(r.split(16), x01.split(16))]).mean()), r)
        x01v = to01(x_val).clamp(0, 1)
        detail = {k: float(torch.exp(lap_logvar(v[3]) - lap_logvar(x01v)).mean()) for k, v in rows.items()}
        print(f"[val {tag}] {len(val_names)} held-out eyes, decode mu | " + " | ".join(
            f"{k}: PSNR {v[0]:.2f} dB, L1 {v[1]:.4f}, LPIPS {v[2]:.4f}, detail {detail[k]:.3f}"
            for k, v in rows.items()), flush=True)
        if step > 0:                                                 # keep the best EMA decoder so far
            psnr0, (psnr_e, _, lp_e, _) = rows["original"][0], rows["ema"]
            if psnr_e >= psnr0 - a.psnr_tol and lp_e < best["lpips"]:
                best.update(lpips=lp_e, psnr=psnr_e, step=step)
                torch.save(full_state(dec_ema), os.path.join(a.out, "vae_ft_best.pt"))
                print(f"[best] step {step}: EMA LPIPS {lp_e:.4f}, PSNR {psnr_e:.2f} dB -> vae_ft_best.pt", flush=True)
        return rows

    def save(final=False):
        tmp = ck + ".tmp"
        torch.save(dict(step=step, decoder=dec.state_dict(), decoder_ema=dec_ema.state_dict(),
                        disc=disc.state_dict(), opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(),
                        best=best, args=vars(a)), tmp)
        os.replace(tmp, ck)
        if final:
            torch.save(full_state(dec_ema), os.path.join(a.out, "vae_ft_ema.pt"))
            torch.save(full_state(dec), os.path.join(a.out, "vae_ft_raw.pt"))

    if step == 0:
        validate("start")
    if a.disc_start >= a.steps:
        print(f"[warn] --disc_start {a.disc_start} >= --steps {a.steps}: the GAN loss never starts", flush=True)

    # ---- training ------------------------------------------------------------------------------
    it = iter(loader)
    t0, s0 = time.time(), step
    acc = dict(rec=0.0, lpips=0.0, hf=0.0, en=0.0, g=0.0, d=0.0, w=0.0, n=0)
    while step < a.steps:
        try:
            x, _, _ = next(it)
        except StopIteration:
            it = iter(loader)
            x, _, _ = next(it)
        x = x.to(dev, non_blocking=True)
        if a.aug == "flip":                                           # lossless augmentation only
            f = torch.rand(x.shape[0], device=dev) < 0.5
            x = torch.where(f.view(-1, 1, 1, 1), x.flip(-1), x)
        gan_on = step >= a.disc_start

        with torch.no_grad(), torch.autocast(**amp):
            mu, logvar = enc(x)
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if a.latent == "sample" else mu

        # generator (decoder) step
        disc.requires_grad_(False)
        with torch.autocast(**amp):
            recon = dec(z)
            rec = F.l1_loss(recon.float(), x)                        # original criterion: L1 on normalised images
            p = lpips_pm1(recon.float(), x)
            nll = rec + a.lpips_weight * p
            if a.hf_weight > 0 or a.energy_weight > 0:
                hf, en = detail_losses(recon.float(), x)
                nll = nll + a.hf_weight * hf + a.energy_weight * en
            else:
                hf = en = torch.zeros((), device=dev)
            if gan_on:
                g = -disc(d_in(recon.float())).mean()
                gn = torch.autograd.grad(nll, last_w, retain_graph=True)[0].norm()
                gg = torch.autograd.grad(g, last_w, retain_graph=True)[0].norm()
                w = (gn / (gg + 1e-4)).clamp(0.0, 1e4).detach() * a.disc_weight
                loss = nll + w * g
            else:
                g = torch.zeros((), device=dev)
                w = torch.zeros((), device=dev)
                loss = nll
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}: rec {rec.item()} lpips {p.item()} g {g.item()}")
        opt_g.zero_grad(set_to_none=True)
        loss.backward()
        opt_g.step()
        with torch.no_grad():
            decay = min(a.ema, (1 + step) / (10 + step))
            for pe, pr in zip(dec_ema.parameters(), dec.parameters()):
                pe.mul_(decay).add_(pr.detach(), alpha=1 - decay)
            for be, br in zip(dec_ema.buffers(), dec.buffers()):
                be.copy_(br)

        # discriminator step (hinge loss)
        d_loss = torch.zeros((), device=dev)
        if gan_on:
            disc.requires_grad_(True)
            with torch.autocast(**amp):
                d_loss = 0.5 * (F.relu(1 - disc(d_in(x))).mean() + F.relu(1 + disc(d_in(recon.detach().float()))).mean())
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()

        step += 1
        for k, v in (("rec", rec), ("lpips", p), ("hf", hf), ("en", en), ("g", g), ("d", d_loss), ("w", w)):
            acc[k] += float(v)
        acc["n"] += 1
        if step % a.log_every == 0 or step == a.steps:
            el = time.time() - t0
            rate = (step - s0) / max(el, 1e-9)
            n = acc.pop("n")
            print(f"step {step}/{a.steps} | " + " ".join(f"{k} {v / n:.4f}" for k, v in acc.items()) +
                  f" | gan {'on' if gan_on else 'off'} | {rate:.2f} it/s | ~{(a.steps - step) / max(rate, 1e-9) / 60:.0f} min left"
                  f" | mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
            acc = dict(rec=0.0, lpips=0.0, hf=0.0, en=0.0, g=0.0, d=0.0, w=0.0, n=0)
        if step % a.val_every == 0 and step < a.steps:
            validate(f"step {step}")
        if step % a.save_every == 0 and step < a.steps:
            save()

    rows = validate("final")
    save(final=True)
    k = min(8, len(val_names))
    grid = torch.cat([to01(x_val[:k]).clamp(0, 1), rows["original"][3][:k], rows["ema"][3][:k]])
    save_image(grid, os.path.join(a.out, "val_grid.png"), nrow=k)
    print(f"[done] {step} steps -> {a.out}/vae_ft_ema.pt, vae_ft_raw.pt, val_grid.png", flush=True)
    if best["step"] is None:
        print(f"[best] no EMA checkpoint kept its PSNR within {a.psnr_tol} dB of the original decoder", flush=True)
    else:
        print(f"[best] step {best['step']}: EMA LPIPS {best['lpips']:.4f}, PSNR {best['psnr']:.2f} dB "
              f"-> {a.out}/vae_ft_best.pt", flush=True)


if __name__ == "__main__":
    main()
