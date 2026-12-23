"""Small latent U-Net for plan P1 on the laptop: v(z_tau, tau | source eye, grade). 52 M parameters. See ../../P1_reverse_pairs.md, section "Laptop version"."""
import math, torch, torch.nn as nn, torch.nn.functional as F

def temb(t, dim=128):
    f = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device) / (dim // 2)); a = t.float()[:, None] * 1000 * f[None]
    return torch.cat([a.cos(), a.sin()], 1)

class Res(nn.Module):
    def __init__(s, i, o, e):
        super().__init__(); s.n1, s.c1 = nn.GroupNorm(32, i), nn.Conv2d(i, o, 3, padding=1); s.n2, s.c2 = nn.GroupNorm(32, o, affine=False), nn.Conv2d(o, o, 3, padding=1)
        s.e = nn.Linear(e, 2 * o); s.k = nn.Identity() if i == o else nn.Conv2d(i, o, 1); nn.init.zeros_(s.c2.weight); nn.init.zeros_(s.c2.bias)
    def forward(s, x, e):
        h = s.c1(F.silu(s.n1(x))); a, b = s.e(F.silu(e))[:, :, None, None].chunk(2, 1)
        return s.k(x) + s.c2(F.silu(s.n2(h) * (1 + a) + b))

class Att(nn.Module):
    def __init__(s, c, heads=4):
        super().__init__(); s.h = heads; s.n, s.q, s.p = nn.GroupNorm(32, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1); nn.init.zeros_(s.p.weight); nn.init.zeros_(s.p.bias)
    def forward(s, x):
        B, C, H, W = x.shape; q, k, v = s.q(s.n(x)).reshape(B, 3, s.h, C // s.h, H * W).transpose(-1, -2).unbind(1)
        return x + s.p(F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(B, C, H, W))

class PairNet(nn.Module):
    """v(z_tau, tau | source latent c (noise-augmented at level sig) or none, grade g in 0..4 or -1 = null)."""
    def __init__(s, ch=96, mult=(1, 2, 3, 4), nb=2, att=(2, 3), e=384):
        super().__init__(); s.inp = nn.Conv2d(9, ch, 3, padding=1)
        s.te, s.se = nn.Sequential(nn.Linear(128, e), nn.SiLU(), nn.Linear(e, e)), nn.Sequential(nn.Linear(128, e), nn.SiLU(), nn.Linear(e, e))
        s.g0, s.gs, s.gn = nn.Parameter(torch.randn(e) * .02), nn.Parameter(torch.randn(4, e) * .02), nn.Parameter(torch.randn(e) * .02)   # base, cumulative steps, null
        s.down, s.up, chs, c = nn.ModuleList(), nn.ModuleList(), [ch], ch
        for i, m in enumerate(mult):
            for _ in range(nb):
                s.down.append(nn.ModuleList([Res(c, ch * m, e), Att(ch * m) if i in att else nn.Identity()])); c = ch * m; chs.append(c)
            if i < len(mult) - 1: s.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, 2, 1)])); chs.append(c)
        s.mid = nn.ModuleList([Res(c, c, e), Att(c), Res(c, c, e)])
        for i, m in reversed(list(enumerate(mult))):
            for j in range(nb + 1):
                s.up.append(nn.ModuleList([Res(c + chs.pop(), ch * m, e), Att(ch * m) if i in att else nn.Identity(), nn.Conv2d(ch * m, ch * m, 3, padding=1) if (j == nb and i > 0) else None])); c = ch * m
        s.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, 4, 3, padding=1)); nn.init.zeros_(s.out[2].weight); nn.init.zeros_(s.out[2].bias)
    def forward(s, z, tau, c, has, sig, g):
        B = z.shape[0]; h4 = has.view(B, 1, 1, 1).to(z.dtype); steps = torch.cat([torch.zeros_like(s.gs[:1]), s.gs.cumsum(0)]) + s.g0
        ge = torch.where((g >= 0)[:, None], steps[g.clamp_min(0)], s.gn.expand(B, -1)); e = s.te(temb(tau)) + s.se(temb(sig * has)) + ge
        x = s.inp(torch.cat([z, c * h4, h4.expand(B, 1, *z.shape[2:])], 1)); H = [x]
        for m in s.down:
            x = m[0](x) if len(m) == 1 else m[1](m[0](x, e)); H.append(x)
        x = s.mid[2](s.mid[1](s.mid[0](x, e)), e)
        for r, a, u in s.up:
            x = a(r(torch.cat([x, H.pop()], 1), e))
            if u is not None: x = u(F.interpolate(x, scale_factor=2, mode="nearest"))
        return s.out(x)

@torch.no_grad()
def add_disease(net, c, g, w=1.0, steps=30, sig=0.1, seed=0):
    """Sample from noise given the source latent c (B,4,64,64, normalised) and target grade g (B,)."""
    B, dev = c.shape[0], c.device; gen = torch.Generator(dev).manual_seed(seed); one = torch.ones(B, device=dev)
    cc = (1 - sig) * c + sig * torch.randn(c.shape, generator=gen, device=dev); z = torch.randn(c.shape, generator=gen, device=dev); ts = torch.linspace(1, 0, steps + 1).tolist()
    def v(z, t):
        with torch.autocast(z.device.type, dtype=torch.bfloat16):
            a = net(z, one * t, cc, one, one * sig, g).float()
            if w == 1: return a
            b = net(z, one * t, cc, one, one * sig, torch.full_like(g, -1)).float()
        return b + w * (a - b)
    for a, b in zip(ts[:-1], ts[1:]):
        v0 = v(z, a); zp = z + (b - a) * v0; z = zp if b == 0 else z + (b - a) * .5 * (v0 + v(zp, b))
    return z
if __name__ == "__main__":
    n = PairNet().cuda(); print(sum(p.numel() for p in n.parameters()) / 1e6, "M"); x = torch.randn(2, 4, 64, 64).cuda(); t = torch.rand(2).cuda()
    print(n(x, t, x, torch.ones(2).cuda(), t, torch.tensor([2, -1]).cuda()).shape)
