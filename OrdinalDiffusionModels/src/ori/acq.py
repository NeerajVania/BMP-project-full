"""Acquisition sharpness: the nuisance factor we condition on to keep disease and blur apart.

Why: in our EyePACS subset, DR4 photos are much blurrier than the other grades (Laplacian
variance 0.62x of DR0, vessel contrast 0.77x), and v3 copies this: editing an eye to DR4 also
blurs it (sharpness ratio 0.86 -> 0.70 of the source). The graders read blur as *less* disease,
so this confound costs realism and grade fidelity at the same time.

`sharpness(x)` is the MEDIAN over 16x16 field-of-view patches of the log variance of the 4-neighbour
Laplacian of the green channel (0-255 scale), computed on the image the model sees. The median makes it a
property of the photograph (defocus, haze and compression act on every patch) rather than of the disease
(lesions are sparse and change only a few patches). On real eyes it tracks grade as strongly as the
whole-image statistic (DR4 -0.70 SD vs DR0; r = 0.88 between the two). It is standardised with fixed
constants measured once on the training images (`fit_constants`), so 0 = a typical training photo.
"""
import torch
import torch.nn.functional as F

# training normalisation of the diffusion pipeline (DiffusionTransform / EPtransform)
MEAN = (0.3704248070716858, 0.2282254546880722, 0.13915641605854034)
STD = (0.23381589353084564, 0.1512117236852646, 0.09653093665838242)

# fit_constants over the 19,165 training images (un-augmented), 2026-12-22. GLOBAL_* = whole-image variant.
# Patch-median, standardised, mean per grade DR0..DR4: +0.02 / +0.27 / -0.06 / -0.07 / -0.71 (std ~1).
ACQ_MEAN = 3.8745
ACQ_STD = 1.0230
ACQ_CLIP = 4.0    # a few near-blank photos reach -10 SD; clip so the embedder never sees wild inputs
GLOBAL_MEAN = 4.6265
GLOBAL_STD = 0.7888

_LAP = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)


def _to255(x, normalized):
    x = x.float()
    if normalized:
        m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
        s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
        x = x * s + m
    return x.clamp(0, 1) * 255.0


@torch.no_grad()
def raw_sharpness(x, normalized=True, mode="patch", patch=16):
    """x: (B,3,H,W) images, diffusion-normalised (default) or in [0, 1]. Returns (B,) raw sharpness:
    mode 'patch' = median over patches (>95 % inside the eroded FOV) of the log Laplacian variance,
    mode 'global' = log Laplacian variance over the whole eroded FOV."""
    x = _to255(x, normalized)
    fov = (x.amax(1, keepdim=True) > 20).float()
    fov = -F.max_pool2d(-fov, 9, stride=1, padding=4)                  # erode by 4 px
    lap = F.conv2d(x[:, 1:2], _LAP.to(x.device), padding=1)
    if mode == "global":
        n = fov.sum((1, 2, 3)).clamp_min(1.0)
        mu = (lap * fov).sum((1, 2, 3)) / n
        var = ((lap - mu.view(-1, 1, 1, 1)) ** 2 * fov).sum((1, 2, 3)) / n
        return torch.log(var.clamp_min(1e-3))
    frac = F.avg_pool2d(fov, patch)
    m1 = F.avg_pool2d(lap * fov, patch) / frac.clamp_min(1e-6)
    m2 = F.avg_pool2d(lap ** 2 * fov, patch) / frac.clamp_min(1e-6)
    v = torch.log((m2 - m1 ** 2).clamp_min(1e-3)).flatten(1)
    v = torch.where(frac.flatten(1) > 0.95, v, torch.full_like(v, float("nan")))
    med = torch.nanmedian(v, dim=1).values
    fallback = raw_sharpness(x / 255.0, normalized=False, mode="global") if torch.isnan(med).any() else None
    return med if fallback is None else torch.where(torch.isnan(med), fallback, med)


def sharpness(x, normalized=True):
    """Standardised acquisition sharpness (patch median), the value the model is conditioned on."""
    return ((raw_sharpness(x, normalized) - ACQ_MEAN) / ACQ_STD).clamp(-ACQ_CLIP, ACQ_CLIP)


def fit_constants(paths, batch=64, device="cpu", mode="patch"):
    """Mean and std of raw_sharpness over un-augmented training images (paths to 256x256 PNGs)."""
    import numpy as np
    from PIL import Image
    vals = []
    for i in range(0, len(paths), batch):
        x = torch.stack([torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255)
                         .permute(2, 0, 1) for p in paths[i:i + batch]]).to(device)
        vals.append(raw_sharpness(x, normalized=False, mode=mode).cpu())
    v = torch.cat(vals)
    return v.mean().item(), v.std().item(), v
