r"""Train the noise-aware ordinal grader of plan P3 on cached latents (encode_latents.py). Laptop: about 12 minutes.

    python fid_fair/train_latent_grader.py --latents out/gradeshift/train_latents.pt --out out/gradeshift/latent_grader.pt
Prints QWK and AUC per noise level on v3's validation photos, which it never trains on.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = os.path.abspath(os.environ.get("ODM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(ROOT)
sys.path[:0] = [os.path.join(ROOT, "src")] + ([os.environ["ODM_NEW"]] if "ODM_NEW" in os.environ else [])
try:
    from ori.models.latent_grader import LatentGrader          # noqa: E402
except ImportError:                                            # tests run before the file is copied into the project
    from latent_grader import LatentGrader

ap = argparse.ArgumentParser()
ap.add_argument("--latents", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--minutes", type=float, default=12)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--ch", type=int, default=64)
ap.add_argument("--tau_max", type=float, default=0.95)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
np.random.seed(0)
torch.backends.cuda.matmul.allow_tf32 = True
L = torch.load(a.latents)
G, V, Z = L["grades"].numpy(), L["val"].numpy(), L["z"]
tr = [np.flatnonzero(~V & (G == g)) for g in range(5)]
va = np.flatnonzero(V)
print("train per grade", [len(x) for x in tr], "| validation", np.bincount(G[va]).tolist(), flush=True)
net, ema = LatentGrader(a.ch).to(dev), LatentGrader(a.ch).to(dev)
sub = Z[0][np.random.default_rng(0).permutation(len(G))[:2000]].float()
net.mu.copy_(sub.mean((0, 2, 3)).view(1, 4, 1, 1))
net.std.copy_(sub.std())
ema.load_state_dict(net.state_dict())
ema.eval().requires_grad_(False)
opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
P, E = list(net.parameters()), list(ema.parameters())
t0, it, run, T = time.time(), 0, [], a.minutes * 60
while time.time() - t0 < T:
    g = np.random.choice(5, a.batch, p=[0.3, 0.15, 0.25, 0.15, 0.15])
    z = Z[np.random.randint(0, len(Z), a.batch), [np.random.choice(tr[q]) for q in g]].to(dev).float()
    if it % 2:
        z = z.flip(2)                                          # upside-down eyes as extra augmentation
    tau = torch.rand(a.batch, device=dev) * a.tau_max
    t4, y = tau.view(-1, 1, 1, 1), torch.tensor(g, device=dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16):
        lg = net((1 - t4) * z + t4 * torch.randn_like(z), tau)
    loss = F.binary_cross_entropy_with_logits(lg.float(), (y[:, None] >= torch.arange(1, 5, device=dev)).float())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(P, 1.0)
    for q in opt.param_groups:
        q["lr"] = 3e-4 * min(1, (it + 1) / 300) * max(0.03, 1 - ((time.time() - t0) / T) ** 2)
    opt.step()
    it += 1
    run.append(loss.item())
    with torch.no_grad():
        torch._foreach_lerp_(E, P, 1 - min(0.999, (1 + it) / (10 + it)))
    if it % 500 == 0:
        print(f"step {it}, {time.time() - t0:.0f} s, loss {np.mean(run[-500:]):.4f}", flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
torch.save({"sd": ema.state_dict(), "ch": a.ch, "steps": it}, a.out)
gen, rows = torch.Generator(dev).manual_seed(1), []
with torch.no_grad():
    for tau in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        p = []
        for i in range(0, len(va), 128):
            z = Z[0][va[i:i + 128]].to(dev).float()
            z = (1 - tau) * z + tau * torch.randn(z.shape, generator=gen, device=dev)
            p.append(ema.probs(z, torch.full((len(z),), tau, device=dev)).cpu())
        p, y = torch.cat(p).numpy(), G[va]
        e = p @ np.arange(5)
        rows.append([tau, cohen_kappa_score(y, np.rint(e), weights="quadratic"), roc_auc_score(y >= 2, p[:, 2:].sum(1)),
                     roc_auc_score(y[y < 2], e[y < 2])] + [e[y == g].mean() for g in range(5)])
print(pd.DataFrame(rows, columns=["tau", "QWK", "AUC DR2+", "AUC DR1 vs DR0", "E|DR0", "E|DR1", "E|DR2", "E|DR3", "E|DR4"]).round(3).to_string(index=False))
print("steps", it, "->", a.out)
