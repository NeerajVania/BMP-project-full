"""v3 with three opt-in extensions for a stronger grade shift. All start at zero, so an untrained DiTShift equals v3.

src_cond (plan P1, reverse pairs): the source eye's latent enters as extra input channels (4 latent channels + 1 "source is
    present" channel) through its own zero-initialised patch embedding, like InstructPix2Pix. `src_sig` = how much noise was mixed
    into the source (0 = clean); it is embedded like the grade. `src_mask` = 1 drops the source.
grade_lora (plan P2, cumulative grade LoRA): every attention / MLP linear layer gets four small low-rank steps. An image of grade g
    switches on steps 1..g:  y = W x + sum_{k <= g} B_k A_k x.  DR0 and the null label switch on nothing, so they stay exactly v3.
    Because the step acts on the patch feature x, its effect differs from patch to patch (v3's grade input cannot do that).
    lora_gated=False switches all steps on for every image: the control that has the same capacity but no grade information.
vis_cond (plan P7, the "looks like its label" flag): +1 / -1 per photo (ori/visible.py), embedded like the grade. The null label
    drops the flag as well, so there is still only one null input.
"""
import math

import torch
import torch.nn as nn
from timm.models.vision_transformer import PatchEmbed

from .dit_acq import DiTAcq
from .DiT import EmbedFC

NEW = ("acq_embedder", "grade_steps", "src_embedder", "sig_embedder", "vis_embedder")      # parameter names that v3 does not have
LORA = ("lora_A", "lora_B")


class Gates:
    """Shared by all GradeLoRA layers of one model; the forward pass writes the per-image switches here."""
    value = None


class GradeLoRA(nn.Module):
    def __init__(self, base: nn.Linear, rank, gates):
        super().__init__()
        self.base, self.rank, self.gates = base, rank, gates
        self.lora_A = nn.Parameter(torch.randn(4 * rank, base.in_features) / math.sqrt(base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, 4 * rank))

    def forward(self, x):                                               # x: (B, N, D)
        y = self.base(x)
        g = self.gates.value                                            # (B, 4), 1 = step k is on
        if g is None:
            return y
        h = nn.functional.linear(x, self.lora_A) * g.repeat_interleave(self.rank, 1)[:, None].to(x.dtype)
        return y + nn.functional.linear(h, self.lora_B)


class DiTShift(DiTAcq):
    def __init__(self, *args, src_cond=False, vis_cond=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.src_cond, self.vis_cond, self.gates, self.lora_gated = src_cond, vis_cond, Gates(), True
        hidden, size, patch = self.pos_embed.shape[-1], self.x_embedder.img_size[0], self.patch_size
        if vis_cond:
            self.vis_embedder = EmbedFC(1, hidden)
            nn.init.zeros_(self.vis_embedder.model[2].weight)
            nn.init.zeros_(self.vis_embedder.model[2].bias)
        if src_cond:
            self.src_embedder = PatchEmbed(size, patch, self.in_channels + 1, hidden, bias=True)
            self.sig_embedder = EmbedFC(1, hidden)
            for p in (self.src_embedder.proj.weight, self.src_embedder.proj.bias, self.sig_embedder.model[2].weight,
                      self.sig_embedder.model[2].bias):
                nn.init.zeros_(p)

    def add_grade_lora(self, rank, gated=True, layers=("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")):
        """Call AFTER loading v3's weights: it wraps the linear layers in place."""
        self.lora_gated = gated
        for block in self.blocks:
            for name in layers:
                parent, child = name.split(".")
                m = getattr(block, parent)
                setattr(m, child, GradeLoRA(getattr(m, child), rank, self.gates))
        return self

    def forward(self, x, labels, t, label_mask, s, structure_mask, acq=None, acq_mask=None, src=None, src_mask=None, src_sig=None,
                vis=None, vis_mask=None):
        B, dev = x.shape[0], x.device
        h = self.x_embedder(x) + self.pos_embed
        t = self.t_embedder(t)
        y = self.grade_embedding(labels)
        off = torch.zeros(B, device=dev) if label_mask is None else label_mask.float()
        y = y * (1 - off.view(-1, 1))
        if self.use_acq and acq is not None:
            a = self.acq_embedder(acq.float().view(-1, 1))
            y = y + (a if acq_mask is None else a * (1 - acq_mask.float().view(-1, 1)))
        if self.vis_cond and vis is not None:
            on = (1 - off) * (1 if vis_mask is None else 1 - vis_mask.float())
            y = y + self.vis_embedder(vis.float().view(-1, 1)) * on.view(-1, 1)
        if self.src_cond and src is not None:
            keep = torch.ones(B, device=dev) if src_mask is None else 1 - src_mask.float()
            k4 = keep.view(-1, 1, 1, 1).to(src.dtype)
            # times `keep`: a dropped source adds exactly nothing, the same as calling the model with src=None
            h = h + self.src_embedder(torch.cat([src * k4, k4.expand(B, 1, *src.shape[2:])], 1)) * keep.view(-1, 1, 1)
            sig = torch.zeros(B, device=dev) if src_sig is None else src_sig.float()
            y = y + self.sig_embedder((sig * keep).view(-1, 1)) * keep.view(-1, 1)
        if s is not None and structure_mask is not None:
            s = s * (1 - structure_mask.float().view(-1, 1))
        c = t + y + s if (self.use_structure and s is not None) else t + y
        if self.lora_gated:                                             # step k is on for grades >= k, never for the null label
            self.gates.value = (labels.float().round().view(-1, 1) >= torch.arange(1, 5, device=dev)).float() * (1 - off.view(-1, 1))
        else:
            self.gates.value = torch.ones(B, 4, device=dev)
        for block in self.blocks:
            h = block(h, c)
        return self.unpatchify(self.final_layer(h, c))


def is_new(name):
    return name.startswith(NEW) or name.endswith(LORA)


def dit_shift_from_v3(hp, v3_state=None, use_acq=False, cumulative_grade=False, src_cond=False, vis_cond=False, lora_rank=0,
                      lora_gated=True, input_size=64):
    """hp = hparams.yaml's cfg.model as a dict. v3_state = v3's state dict (None: random weights, for tests)."""
    model = DiTShift(input_size=input_size, patch_size=hp["patch_size"], in_channels=hp["in_channels"], hidden_size=hp["hidden_size"],
                     depth=hp["depth"], num_heads=hp["num_heads"], mlp_ratio=hp["mlp_ratio"], learn_sigma=hp.get("learn_sigma", False),
                     ordinal_input=hp["ordinal_input"], learned_ordinal_input=hp["learned_ordinal_input"], use_structure=hp["use_structure"],
                     use_acq=use_acq, cumulative_grade=cumulative_grade, src_cond=src_cond, vis_cond=vis_cond)
    if v3_state is not None:
        missing, unexpected = model.load_state_dict(v3_state, strict=False)
        bad = [k for k in missing if not is_new(k)]
        if bad or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing {bad[:5]}, unexpected {list(unexpected)[:5]}")
    if lora_rank:
        model.add_grade_lora(lora_rank, gated=lora_gated)
    return model


def save_shift(path, state, opts, only_new):
    """state = (EMA) state dict. only_new=True keeps just the new parameters (v3 frozen): about 25 MB instead of 900 MB."""
    keep = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in state.items() if is_new(k) or not only_new}
    torch.save({"sd": keep, "opts": opts, "only_new": only_new}, path)


def load_shift(path, hp, v3_state, input_size=64):
    """Rebuild a fine-tuned DiTShift. v3_state is needed when only the new parameters were saved."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = dit_shift_from_v3(hp, v3_state if ck["only_new"] else None, input_size=input_size, **ck["opts"])
    missing, unexpected = model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["sd"].items()}, strict=False)
    bad = [k for k in missing if is_new(k) or not ck["only_new"]]
    if bad or unexpected:
        raise RuntimeError(f"{path}: missing {bad[:5]}, unexpected {list(unexpected)[:5]}")
    return model
