"""Ordinal grade classifier that reads NOISY latents: p(grade >= k | z_tau, tau), k = 1..4 (plan P3, ordinal guidance).

Input is the raw latent of our VAE (it is standardised inside). `log_prob(z, tau, target)` is differentiable in z.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embed(tau, dim=128):
    f = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=tau.device) / (dim // 2))
    a = tau.float()[:, None] * 1000 * f[None]
    return torch.cat([a.cos(), a.sin()], 1)


class Res(nn.Module):
    def __init__(self, i, o, e):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(32, i), nn.Conv2d(i, o, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(32, o, affine=False), nn.Conv2d(o, o, 3, padding=1)
        self.e, self.k = nn.Linear(e, 2 * o), nn.Identity() if i == o else nn.Conv2d(i, o, 1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        a, b = self.e(F.silu(e))[:, :, None, None].chunk(2, 1)
        return self.k(x) + self.c2(F.silu(self.n2(h) * (1 + a) + b))


class Att(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.h, self.n, self.q, self.p = heads, nn.GroupNorm(32, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.p.weight)
        nn.init.zeros_(self.p.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.q(self.n(x)).reshape(B, 3, self.h, C // self.h, H * W).transpose(-1, -2).unbind(1)
        return x + self.p(F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(B, C, H, W))


class LatentGrader(nn.Module):
    def __init__(self, ch=64, mult=(1, 2, 4, 6), e=256, drop=0.2):
        super().__init__()
        self.register_buffer("mu", torch.zeros(1, 4, 1, 1))
        self.register_buffer("std", torch.ones(1))
        self.te = nn.Sequential(nn.Linear(128, e), nn.SiLU(), nn.Linear(e, e))
        self.inp, self.b, c = nn.Conv2d(4, ch, 3, padding=1), nn.ModuleList(), ch
        for i, m in enumerate(mult):
            for _ in range(2):
                self.b.append(Res(c, ch * m, e))
                c = ch * m
            if i >= 2:
                self.b.append(Att(c))
            if i < len(mult) - 1:
                self.b.append(nn.Conv2d(c, c, 3, 2, 1))
        self.n, self.d, self.f = nn.GroupNorm(32, 2 * c), nn.Dropout(drop), nn.Linear(2 * c, 1, bias=False)
        self.bias = nn.Parameter(torch.tensor([1.0, 0.3, -0.3, -1.0]))

    def forward(self, z_tau, tau):
        """z_tau: (B,4,64,64) raw noisy latent, tau: (B,) -> (B,4) logits of grade >= 1, 2, 3, 4 (one shared score, CORAL)."""
        # signal and noise both live in raw latent units, so standardise with the clean statistics scaled by (1 - tau)
        t4 = tau.view(-1, 1, 1, 1)
        x = (z_tau - (1 - t4) * self.mu) / ((1 - t4) ** 2 * self.std ** 2 + t4 ** 2).sqrt()
        e = self.te(time_embed(tau))
        x = self.inp(x)
        for m in self.b:
            x = m(x, e) if isinstance(m, Res) else m(x)
        h = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)
        return self.f(self.d(F.silu(self.n(h[:, :, None, None])[:, :, 0, 0]))) + self.bias

    def probs(self, z_tau, tau):
        q = torch.sigmoid(self(z_tau, tau).float())
        return torch.cat([1 - q[:, :1], q[:, :-1] - q[:, 1:], q[:, -1:]], 1).clamp_min(1e-6)

    def log_prob(self, z_tau, tau, target):
        """log p(grade = target): pulls UP from below the target and DOWN from above it."""
        return self.probs(z_tau, tau).gather(1, target.long().view(-1, 1))[:, 0].log()


def guidance_velocity(clf, z, tau, target, scale, v_ref, cap=0.3):
    """Term to ADD to the model velocity:  - scale * tau/(1-tau) * grad_z log p(target | z_tau).
    Per image its RMS is limited to `cap` times the RMS of v_ref (the unguided velocity), so it can never take over."""
    if scale == 0 or tau <= 0:
        return torch.zeros_like(z)
    with torch.enable_grad():
        x = z.detach().float().requires_grad_(True)
        lp = clf.log_prob(x, torch.full((len(x),), float(tau), device=x.device), target)
        g = torch.autograd.grad(lp.sum(), x)[0]
    dv = -scale * tau / max(1 - tau, 1e-3) * g
    rms = lambda q: q.pow(2).mean((1, 2, 3), keepdim=True).sqrt()
    return dv * (cap * rms(v_ref) / rms(dv).clamp_min(1e-12)).clamp_max(1.0)
