r"""Are the lesions NEW? Counts small dark and bright spots before and after an edit. No grader, no labels, no training, so it cannot be fooled the
way a grader can. Long structures (vessels), the optic disc and the rim do not count.

    python fid_fair/spots.py v3 pair          # sets that score_bench.py has decoded with the DETAIL decoder (out/bench/img_<name>), ~1 min per set

For every pair source -> target it prints, per eye:
    new        spots on places where the photo had none          <- lesions that the edit has added
    new share  new / (new + spots that were there and got stronger)
    gone       spots of the photo that vanished                  <- lesions that the edit has removed

How to read it (measured 2026-12-23, v3, 200 eyes per grade are used; the numbers in brackets are the goal):
    v3 removes disease well, so "gone" in DR2 -> DR0 says how many spots a real DR2 eye has to lose: that many NEW ones a good DR0 -> DR2 edit must add.
The count alone does not separate real DR0 from real DR2 photos (AUC 0.5: choroid and reflexes give spots too). Only use it before / after the same eye.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

T = 0.05            # strength of a spot that counts (relative contrast); half of it = "nothing was there"


def _gauss(s, order=0):
    r = int(4 * s + .5)
    x = torch.arange(-r, r + 1).float()
    g = torch.exp(-x ** 2 / (2 * s * s))
    g = g / g.sum()
    return g if order == 0 else (-x / s ** 2 * g if order == 1 else (x ** 2 / s ** 4 - 1 / s ** 2) * g)


def _sep(x, kx, ky):
    a, b = len(kx) // 2, len(ky) // 2
    return F.conv2d(F.conv2d(F.pad(x, (a, a, b, b), mode="replicate"), kx.view(1, 1, 1, -1)), ky.view(1, 1, -1, 1))


def _maxpool(x, k):                                   # the same as max_pool2d(x, k, 1, k // 2), three times faster
    return F.max_pool2d(F.max_pool2d(x, (k, 1), 1, (k // 2, 0)), (1, k), 1, (0, k // 2))


def spot_map(x, scales=(1.5, 2.2, 3.2), round_=.45):
    """x (B,3,256,256) in 0..1 -> (B,1,256,256), + bright spot, - dark spot, 0 elsewhere"""
    green = x[:, 1:2]
    inside = _sep((x.mean(1, keepdim=True) > .06).float(), _gauss(5), _gauss(5)) > .995
    c = green / _sep(green, _gauss(12), _gauss(12)).clamp_min(.05) - 1                      # contrast against the surroundings
    out = torch.zeros_like(green)
    for s in scales:                                                                        # eigenvalues of the Hessian: round = both have the same sign and size
        g0, g1, g2 = _gauss(s), _gauss(s, 1), _gauss(s, 2)
        xx, yy, xy = s * s * _sep(c, g2, g0), s * s * _sep(c, g0, g2), s * s * _sep(c, g1, g1)
        m, d = (xx + yy) / 2, (((xx - yy) / 2) ** 2 + xy ** 2).sqrt()
        l1, l2 = m + d, m - d
        lo, hi = torch.minimum(l1.abs(), l2.abs()), torch.maximum(l1.abs(), l2.abs())
        b = torch.where((l1 * l2 > 0) & (lo > round_ * hi), -torch.sign(m) * (lo * hi).sqrt(), torch.zeros_like(m))
        out = torch.where(b.abs() > out.abs(), b, out)
    big = _sep(x.mean(1, keepdim=True) * inside, _gauss(9), _gauss(9))                      # optic disc = brightest large region; leave out 30 px around it
    H, W = big.shape[-2:]
    k = big.flatten(1).argmax(1).view(-1, 1, 1)
    Y, X = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    return out * inside * ((Y - k // W) ** 2 + (X - k % W) ** 2 >= 900)[:, None]


def compare(before, after, r=3, signs=(1, -1)):
    """two spot maps of the same eyes -> per eye: new, made stronger, gone (signs: 1 = bright spots, -1 = dark spots)"""
    def one(b, o):                                  # spots of b, looked up in o
        new = strong = 0
        for sign in signs:
            p, q = (sign * b).clamp_min(0), _maxpool((sign * o).clamp_min(0), 2 * r + 1)
            peak = (p == _maxpool(p, 7)) & (p > T)
            new = new + (peak & (q < T / 2)).sum((1, 2, 3))
            strong = strong + (peak & (q >= T / 2) & (q < T) & (p > 1.3 * q)).sum((1, 2, 3))
        return new.float().numpy(), strong.float().numpy()
    new, strong = one(after, before)
    return new, strong, one(before, after)[0]


def read_all(paths):
    with ThreadPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(lambda p: np.asarray(Image.open(p).convert("RGB")), paths)))
    return torch.cat([spot_map(q.float() / 255) for q in torch.from_numpy(X).permute(0, 3, 1, 2).split(50)])


if __name__ == "__main__":
    os.chdir(os.environ.get("ODM_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
    np.set_printoptions(precision=2, suppress=True, linewidth=140)
    L = torch.load("out/bench/v3_inversion/latents_cfg3.pt", weights_only=False)
    N, g = L["names"], L["grades"].numpy()
    B0 = read_all([f"out/bench/img_dec_detail/{n}.png" for n in N])                          # the photos after the VAE with the same (detail) decoder
    for name in sys.argv[1:]:
        B = [read_all([f"out/bench/img_{name}/{t}/{n}.png" for n in N]) for t in range(5)]
        A = np.stack([np.stack(compare(B0, b)) for b in B])                                 # target x (new, stronger, gone) x eye
        mean = lambda k: np.array([[A[t, k, g == s].mean() for t in range(5)] for s in range(5)])
        new, strong, gone = mean(0), mean(1), mean(2)
        print(f"\n{name} (rows = source grade, columns = target)\nnew spots per eye\n{new}\nnew share\n{new / (new + strong)}\ngone\n{gone}")
        print("goal: new 0->t should be about gone t->0:", " | ".join(
            f"0->{t}: {new[0, t]:.1f} +- {A[t, 0, g == 0].std() / (g == 0).sum() ** .5:.1f} of {gone[t, 0]:.1f}" for t in (2, 3, 4)))
        for word, q in (("dark (red dots, haemorrhages)", -1), ("bright (exudates, cotton wool, scars)", 1)):
            print(f"      only {word}: " + " | ".join(f"0->{t}: {compare(B0[g == 0], B[t][g == 0], signs=(q,))[0].mean():.1f} of "
                                                       f"{compare(B0[g == t], B[0][g == t], signs=(q,))[2].mean():.1f}" for t in (2, 3, 4)))
