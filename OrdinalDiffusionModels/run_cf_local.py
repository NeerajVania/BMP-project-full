r"""Generate DR counterfactuals on this Windows machine instead of the cluster.

    python run_cf_local.py --image "C:\Users\WIN\Pictures\my_eye.jpg"

Why this wrapper exists rather than calling sample_rf.py directly:

1. `ori` is pip-installed in editable mode pointing at an OLDER copy of this
   project (D:\counter_factual_project\...), which has no rf_sampler.py or
   retfound_encoder.py. Prepending this repo's src/ to sys.path shadows it.
2. hparams.yaml stores vae.checkpoint as a RELATIVE path, so the process must
   run with this directory as the cwd no matter where it is invoked from.
3. The source image may live anywhere on the PC, so it is resolved to an
   absolute path BEFORE the chdir.
4. RETFound-DINOv2 is a 1.61 GB gated download; this gives a precise error
   instead of a TLS/auth traceback from deep inside huggingface_hub.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Must come before any `ori` import -- see note 1 above.
sys.path.insert(0, os.path.join(HERE, "src"))

EXP_PATH = "model_weights/RF"
# Where to look for a manually-placed RETFound checkpoint, in priority order.
RETFOUND_CANDIDATES = [
    os.path.join(HERE, "model_weights", "RETFound", "RETFound_dinov2_meh.pth"),
    os.path.join(HERE, "model_weights", "RETFound_dinov2_meh.pth"),
]


def resolve_retfound(explicit):
    """Return a local .pth path, or None to fall back to the HuggingFace cache."""
    for cand in [explicit, os.environ.get("RETFOUND_CKPT")] + RETFOUND_CANDIDATES:
        if cand and os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True,
                    help="Source fundus image anywhere on this PC (jpg/jpeg/png).")
    ap.add_argument("--grades", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                    help="Target DR severities to generate.")
    ap.add_argument("--cfg_scale", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--out", default="out_local",
                    help="Output directory, relative to the project root.")
    ap.add_argument("--retfound", default=None,
                    help="Path to RETFound_dinov2_meh.pth if not in the HF cache.")
    ap.add_argument("--seed", type=int, default=None,
                    help="Fix the noise so the five grades share a starting point.")
    args = ap.parse_args()

    src = os.path.abspath(args.image)          # before the chdir -- see note 3
    if not os.path.isfile(src):
        sys.exit(f"ERROR: no such image: {src}")

    retfound = resolve_retfound(args.retfound)
    os.chdir(HERE)                             # see note 2

    import torch
    from omegaconf import OmegaConf
    from torchvision.utils import save_image

    hp_path = os.path.join(EXP_PATH, "hparams.yaml")
    if not os.path.isfile(hp_path):
        sys.exit(f"ERROR: {hp_path} missing. Copy it from "
                 f"out_rf/lightning_logs/version_0/hparams.yaml")

    if retfound:
        # RFSampler reads encoder.checkpoint straight out of hparams.yaml and
        # has no injection point, so record the resolved path there.
        hp = OmegaConf.load(hp_path)
        if hp.cfg.encoder.checkpoint != retfound:
            hp.cfg.encoder.checkpoint = retfound
            OmegaConf.save(hp, hp_path)
            print(f"[local] pinned encoder.checkpoint -> {retfound}")
    else:
        hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub",
                           "models--YukunZhou--RETFound_dinov2_meh")
        if not os.path.isdir(hub):
            sys.exit(
                "ERROR: RETFound-DINOv2 weights not found on this PC.\n"
                "  Counterfactual mode needs them -- the source image's anatomy is\n"
                "  encoded by RETFound, and generate_counterfactual() calls the\n"
                "  encoder unconditionally, so there is no way to skip it.\n\n"
                "  Fetch the 1.61 GB checkpoint once with your HF token:\n"
                '    hf download YukunZhou/RETFound_dinov2_meh RETFound_dinov2_meh.pth '
                '--local-dir model_weights/RETFound\n'
            )
        print(f"[local] using HuggingFace cache: {hub}")

    from sample_rf import RFSampler, denormalize

    print(f"[local] device: "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    sampler = RFSampler(exp_path=EXP_PATH, cfg_scale=args.cfg_scale,
                        num_steps=args.steps)

    out_dir = os.path.join(args.out, f"counterfactual_rf_gw{args.cfg_scale}")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src))[0]

    source = sampler.load_source_image(src)
    # Save the preprocessed source alongside the outputs, so the comparison is
    # against what the model actually saw (256x256, resized) and not the original.
    save_image(denormalize(source).clamp(0, 1),
               os.path.join(out_dir, f"{stem}_source.png"))

    for grade in args.grades:
        if args.seed is not None:
            # Same noise for every grade, so differences across the five
            # outputs come from the label alone and not from the sample.
            torch.manual_seed(args.seed)
        img = sampler.generate_counterfactual(source, grade)
        path = os.path.join(out_dir, f"{stem}_to_DR{grade}.png")
        save_image(img, path)
        print(f"[local] DR{grade} -> {path}")

    print(f"[local] done. {len(args.grades)} images in {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    main()
