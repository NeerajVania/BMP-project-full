r"""Checks for the grade-shift code. CPU, under a minute, no weights needed:   python test_shift.py
1  an untrained DiTShift gives exactly v3's output (with the source input, the LoRA steps, or both)
2  the grade steps: DR0 and the null label stay exactly v3, grade g uses steps 1..g only; the P7 flag never reaches the null label
3  a dropped source = no source
4  sign and factor of the ordinal guidance, on a toy problem whose true velocities are known
5  the ordinal push goes up from below the target and down from above it
6  save / load gives the same model
"""
import os
import sys
import tempfile

import torch

ROOT = os.path.abspath(os.environ.get("ODM_ROOT", os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src")]
from ori.models.DiT import DiT                                                                       # noqa: E402
from ori.models.dit_shift import dit_shift_from_v3, load_shift, save_shift                           # noqa: E402
from ori.models.latent_grader import LatentGrader, guidance_velocity                                 # noqa: E402

torch.manual_seed(0)
hp = dict(patch_size=2, in_channels=4, hidden_size=192, depth=2, num_heads=3, mlp_ratio=4.0, learn_sigma=False, ordinal_input=True,
          learned_ordinal_input=False, use_structure=False)
v3 = DiT(input_size=64, **{k: v for k, v in hp.items()})
for p in v3.parameters():
    if p.requires_grad:
        p.data += 0.05 * torch.randn_like(p)                  # v3's zero-initialised output layers would hide any difference
v3.eval()
B = 6
z, t, src = torch.randn(B, 4, 64, 64), torch.rand(B) * 999, torch.randn(B, 4, 64, 64)
g, mask = torch.tensor([0.0, 1, 2, 3, 4, 2]), torch.tensor([0.0, 0, 0, 0, 0, 1])
none = (torch.zeros(B, 1024), torch.ones(B))
ref = v3(z, g, t, mask, *none)
diff = lambda a, b: (a - b).abs().max().item()
with torch.no_grad():
    for kw in ({}, dict(src_cond=True), dict(lora_rank=4), dict(vis_cond=True),
               dict(src_cond=True, vis_cond=True, lora_rank=4, use_acq=True, cumulative_grade=True)):
        m = dit_shift_from_v3(hp, v3.state_dict(), **kw).eval()
        d = diff(m(z, g, t, mask, None, None, src=src if kw.get("src_cond") else None, src_sig=torch.rand(B), vis=torch.ones(B)), ref)
        print(f"1  untrained DiTShift {kw or 'plain'}: max difference to v3 {d:.1e}")
        assert d < 1e-5
    m = dit_shift_from_v3(hp, v3.state_dict(), src_cond=True, lora_rank=4).eval()
    for n, p in m.named_parameters():
        if n.endswith("lora_B") or n.startswith(("src_embedder", "sig_embedder")):
            p.data += 0.02 * torch.randn_like(p)              # pretend it was trained
    d = (m(z, g, t, mask, None, None) - ref).abs().amax((1, 2, 3))
    print("2  after 'training', change per image (DR0, 1, 2, 3, 4, null):", [f"{x:.3f}" for x in d.tolist()])
    assert d[0] < 1e-5 and d[5] < 1e-5 and (d[1:5] > 1e-3).all()
    q = m.blocks[0].attn.qkv
    x = torch.randn(1, 7, 192)
    r = q.rank
    for k in range(5):
        m.gates.value = (torch.tensor([[float(k)]]) >= torch.arange(1, 5)).float()
        want = q.base(x) + x @ q.lora_A[:k * r].T @ q.lora_B[:, :k * r].T
        assert diff(q(x), want) < 1e-5
    print("2  grade g uses exactly steps 1..g")
    q = dit_shift_from_v3(hp, v3.state_dict(), vis_cond=True).eval()
    for p in q.vis_embedder.parameters():
        p.data += 0.05 * torch.randn_like(p)
    f = lambda s: (q(z, g, t, mask, None, None, vis=torch.full((B,), s)) - ref).abs().amax((1, 2, 3))
    print("2  P7 flag +1 changes DR0..DR4:", [f"{x:.3f}" for x in f(1.0)[:5].tolist()], "| null label:", f"{f(1.0)[5]:.3f}",
          "| flag dropped:", f"{diff(q(z, g, t, mask, None, None, vis=torch.ones(B), vis_mask=torch.ones(B)), ref):.3f}")
    assert (f(1.0)[:5] > 1e-3).all() and f(1.0)[5] < 1e-5 and diff(q(z, g, t, mask, None, None, vis=torch.ones(B), vis_mask=torch.ones(B)), ref) < 1e-5
    assert diff(q(z, g, t, mask, None, None, vis=torch.ones(B)), q(z, g, t, mask, None, None, vis=-torch.ones(B))) > 1e-3
    a = m(z, g, t, mask, None, None, src=src, src_mask=torch.ones(B), src_sig=torch.rand(B))
    assert diff(a, m(z, g, t, mask, None, None)) < 1e-6 and diff(a, m(z, g, t, mask, None, None, src=src)) > 1e-3
    print("3  a dropped source equals no source; a present one changes the output")

# 4: five Gaussian "grades" in a 4x2x2 space; exact velocities, exact classifier
mean, s2 = torch.randn(5, 16) * 1.5, 0.3
prior = torch.tensor([0.3, 0.2, 0.2, 0.2, 0.1])


class Exact:
    def logits(self, x, tau):
        var = (1 - tau) ** 2 * s2 + tau ** 2
        return prior.log() - ((x.flatten(1)[:, None] - (1 - tau) * mean[None]) ** 2).sum(-1) / (2 * var)

    def log_prob(self, x, tau, target):
        return self.logits(x, float(tau[0])).log_softmax(1).gather(1, target.long().view(-1, 1))[:, 0]


def v_grade(x, tau, k):
    f, var = x.flatten(1), (1 - tau) ** 2 * s2 + tau ** 2
    z0 = mean[k] + (1 - tau) * s2 / var * (f - (1 - tau) * mean[k])
    return ((f - z0) / tau).view_as(x)


for tau in (0.2, 0.5, 0.8):
    x = torch.randn(8, 4, 2, 2) * 1.5
    post = Exact().logits(x, tau).softmax(1)
    v_null = sum(post[:, k].view(-1, 1, 1, 1) * v_grade(x, tau, k) for k in range(5))
    target = torch.full((8,), 2)
    got = v_null + guidance_velocity(Exact(), x, tau, target, 1.0, v_null, cap=1e9)
    e = diff(got, v_grade(x, tau, 2))
    print(f"4  tau {tau}: null velocity + guidance = true DR2 velocity, max error {e:.1e}")
    assert e < 1e-3

# 5: ordinal push of the real classifier class
c = LatentGrader(ch=32, mult=(1, 2, 2, 2)).eval()
with torch.no_grad():
    for p in c.parameters():
        p += 0.05 * torch.randn_like(p)
    c.bias.copy_(torch.tensor([3.0, 1.0, -1.0, -3.0]))
x = torch.randn(16, 4, 64, 64)
tt = torch.full((16,), 0.5)
score = lambda q: (c(q, tt) - c.bias)[:, 0]
with torch.no_grad():
    c.f.weight *= 6 / score(x).std()
    c.bias -= score(x).mean()
y = torch.full((16,), 2.0)
lo = c.probs(x, tt)[:, :2].sum(1) > c.probs(x, tt)[:, 3:].sum(1)                       # images the grader puts below DR2
step = -guidance_velocity(c, x, 0.5, y, 1.0, torch.ones_like(x), cap=1e9)              # points along + grad log p
with torch.no_grad():
    change = score(x + 1e-3 * step / step.flatten(1).norm(dim=1).view(-1, 1, 1, 1)) - score(x)
print(f"5  below DR2: {int(lo.sum())} images, severity score goes up in {int((change[lo] > 0).sum())}; above: {int((~lo).sum())}, goes down in {int((change[~lo] < 0).sum())}")
assert (change[lo] > 0).all() and (change[~lo] < 0).all()

with tempfile.TemporaryDirectory() as tmp:
    opts = dict(src_cond=True, lora_rank=4)
    for only_new in (True, False):
        save_shift(f"{tmp}/m.pt", m.state_dict(), opts, only_new)
        n = load_shift(f"{tmp}/m.pt", hp, v3.state_dict()).eval()
        with torch.no_grad():
            d = diff(n(z, g, t, mask, None, None, src=src), m(z, g, t, mask, None, None, src=src))
        print(f"6  save/load, only_new={only_new}: {os.path.getsize(f'{tmp}/m.pt') / 1e6:.1f} MB, max difference {d:.1e} (bf16 rounding)")
        assert d < 0.1
print("ALL TESTS PASSED")
