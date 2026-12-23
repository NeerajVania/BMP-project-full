"""DiT with two opt-in conditioning extensions, both zero-initialised so the model starts as v3.

1. Acquisition conditioning (`use_acq`): a scalar image-sharpness value (ori.acq.sharpness) is
   embedded like the grade (EmbedFC(1, D)) and added to the conditioning vector. Its last layer
   starts at zero. During training it is dropped independently of the grade (`acq_mask`), so the
   model learns p(x | grade, sharpness), p(x | grade), p(x | sharpness) and p(x). At edit time the
   source's sharpness is held fixed in BOTH guidance branches, so classifier-free guidance pushes
   the grade only, not the blur that comes with it in the data.

2. Cumulative grade steps (`cumulative_grade`): four learnable vectors d_1..d_4; grade g adds
   d_1 + ... + d_g on top of the scalar grade embedding. v3's grades lie on one line (DR2 is
   "half of DR4" and sits next to the null label); the steps let each grade add its own direction
   while keeping the order (DR3 = DR2 + d_3). Start at zero.

With both options off, or before any training, the output equals DiT's exactly.
`AcqBound` lets the existing samplers (which call model(x, labels, t, label_mask, s, s_mask))
use a DiTAcq with a fixed per-sample sharpness.
"""
import torch
import torch.nn as nn

from .DiT import DiT, EmbedFC


class DiTAcq(DiT):
    def __init__(self, *args, use_acq=True, cumulative_grade=False, **kwargs):
        super().__init__(*args, **kwargs)
        hidden = self.pos_embed.shape[-1]
        self.use_acq = use_acq
        self.cumulative_grade = cumulative_grade
        if use_acq:
            self.acq_embedder = EmbedFC(1, hidden)
            nn.init.normal_(self.acq_embedder.model[0].weight, std=0.02)
            nn.init.zeros_(self.acq_embedder.model[0].bias)
            nn.init.zeros_(self.acq_embedder.model[2].weight)
            nn.init.zeros_(self.acq_embedder.model[2].bias)
        if cumulative_grade:
            self.grade_steps = nn.Parameter(torch.zeros(4, hidden))

    def grade_embedding(self, labels):
        if self.ordinal_input:
            y = self.y_embedder(labels.float())
        elif self.learned_ordinal_input:
            y = self.y_embedder(labels.float())
        else:
            y = self.y_embedder(nn.functional.one_hot(labels.long(), num_classes=5).float())
        if self.cumulative_grade:
            steps = torch.cat([torch.zeros_like(self.grade_steps[:1]), self.grade_steps.cumsum(0)])
            y = y + steps[labels.float().round().clamp(0, 4).long()]
        return y

    def forward(self, x, labels, t, label_mask, s, structure_mask, acq=None, acq_mask=None):
        x = self.x_embedder(x) + self.pos_embed
        t = self.t_embedder(t)
        y = self.grade_embedding(labels)
        if label_mask is not None:
            y = y * (1 - label_mask.to(torch.float32).view(-1, 1))
        if self.use_acq and acq is not None:
            a = self.acq_embedder(acq.float().view(-1, 1))
            if acq_mask is not None:
                a = a * (1 - acq_mask.to(torch.float32).view(-1, 1))
            y = y + a
        if structure_mask is not None and s is not None:
            s = s * (1 - structure_mask.to(torch.float32).view(-1, 1))
        # s = None means "no structure" (= a masked, all-zero structure embedding)
        c = t + y + s if (self.use_structure and s is not None) else t + y
        for block in self.blocks:
            x = block(x, c)
        x = self.final_layer(x, c)
        return self.unpatchify(x)


class AcqBound(nn.Module):
    """Wraps a DiTAcq so the samplers can keep calling model(x, labels, t, label_mask, s, s_mask).

    `acq` is a (B,) tensor for the B images being edited, or None (sharpness dropped = the model's
    p(x | grade)). The samplers stack the conditional and unconditional branches along the batch
    (2B rows), and some calls use 5B rows (all targets at once): the value is tiled to match, and is
    NOT masked in the unconditional branch, so guidance acts on the grade alone.
    """

    def __init__(self, model, acq=None):
        super().__init__()
        self.model = model
        self.acq = acq

    def forward(self, x, labels, t, label_mask, s, structure_mask):
        if self.acq is None or not getattr(self.model, "use_acq", False):
            return self.model(x, labels, t, label_mask, s, structure_mask)
        n, b = x.shape[0], self.acq.shape[0]
        assert n % b == 0, f"batch {n} is not a multiple of the {b} sharpness values"
        return self.model(x, labels, t, label_mask, s, structure_mask, acq=self.acq.repeat(n // b))

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)


def dit_acq_from_v3(hparams_model, state_dict=None, use_acq=True, cumulative_grade=False, input_size=64):
    """Build a DiTAcq with v3's architecture; load v3 (or a fine-tuned DiTAcq) weights if given."""
    m = hparams_model
    model = DiTAcq(input_size=input_size, patch_size=m["patch_size"], in_channels=m["in_channels"],
                   hidden_size=m["hidden_size"], depth=m["depth"], num_heads=m["num_heads"],
                   mlp_ratio=m["mlp_ratio"], learn_sigma=m.get("learn_sigma", False),
                   ordinal_input=m["ordinal_input"], learned_ordinal_input=m["learned_ordinal_input"],
                   use_structure=m["use_structure"], use_acq=use_acq, cumulative_grade=cumulative_grade)
    if state_dict is not None:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        new = {k for k in missing if k.startswith(("acq_embedder", "grade_steps"))}
        bad = set(missing) - new
        if bad or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing {sorted(bad)[:5]}, unexpected {sorted(unexpected)[:5]}")
    return model
