"""
Rectified Flow sampler for counterfactual fundus image generation.

Implements Euler integration of the learned velocity field from tau=1 (noise)
to tau=0 (clean data), with optional classifier-free guidance.

Time convention (consistent with training):
    tau = 0: clean data latent (z_data)
    tau = 1: Gaussian noise (epsilon)
    t_scaled = tau * timestep_scale  (for the sinusoidal timestep embedder)
"""

import torch
import torch.nn.functional as F


class RectifiedFlowSampler:
    """
    First-order Euler sampler for Rectified Flow.

    Integrates the learned velocity field backward from tau=1 (noise) to tau=0
    (clean data) using uniform time steps.

    Args:
        model: DiT model that predicts velocity v(z_tau, tau, c_y, s).
        vae: Frozen VAE decoder for converting latents to images.
        num_steps: Number of Euler integration steps.
        cfg_scale: Classifier-free guidance scale. 1.0 = no guidance.
        timestep_scale: Scale factor for mapping tau to timestep embedder input.
        latent_channels: Number of latent channels (default 4).
        latent_resolution: Spatial resolution of latents (default 64).
        guidance_interval: None (default: guidance at every step) or (tau_lo, tau_hi).
            Opt-in, editing samplers only (`_integrate`): a guidance weight w > 1 is
            used only while tau_lo <= tau <= tau_hi, and the plain conditional
            velocity (w = 1) elsewhere (Kynkaanniemi et al. 2024, "Applying guidance
            in a limited interval improves sample and distribution quality").
    """

    def __init__(
        self,
        model,
        vae,
        num_steps=50,
        cfg_scale=4.0,
        timestep_scale=999,
        latent_channels=4,
        latent_resolution=64,
        structure_dim=1024,
        guidance_interval=None,
    ):
        self.model = model
        self.vae = vae
        self.num_steps = num_steps
        self.cfg_scale = cfg_scale
        self.timestep_scale = timestep_scale
        self.latent_channels = latent_channels
        self.latent_resolution = latent_resolution
        self.structure_dim = structure_dim
        self.guidance_interval = guidance_interval

    @torch.no_grad()
    def sample(self, labels, structure_embedding=None, device=None,
               z_init=None, tau_start=1.0):
        """
        Generate latents by integrating the velocity field.

        Args:
            labels: [B] tensor of target DR grades (0-4), float.
            structure_embedding: [B, 1024] RETFound embedding of the source
                fundus image, or None for unconditional generation.
            device: torch device.
            z_init: [B, C, H, W] clean latent to start from (SDEdit), e.g. the
                VAE mean of the source image. Ignored when tau_start == 1.0.
            tau_start: noise level to start integrating from, in (0, 1].
                1.0 (default) = pure noise, the original behaviour. Lower values
                keep more of z_init: z = (1-tau_start)*z_init + tau_start*eps,
                which is exactly the training marginal at that tau.

        Returns:
            z_0: [B, C, H, W] clean latent (ready for VAE decoding).
        """
        B = labels.shape[0]
        if device is None:
            device = labels.device

        if not 0.0 < tau_start <= 1.0:
            raise ValueError(f"tau_start must be in (0, 1], got {tau_start}")

        if z_init is None or tau_start >= 1.0:
            # Start from Gaussian noise at tau=1
            z = torch.randn(
                B, self.latent_channels, self.latent_resolution, self.latent_resolution,
                device=device,
            )

            # Uniform time steps from tau=1 to tau=0
            tau_steps = torch.linspace(1.0, 0.0, self.num_steps + 1, device=device)
        else:
            # SDEdit: start partway along the straight path from z_init to noise.
            # Training draws z_tau = (1-tau)*z_data + tau*eps, so this point is
            # in-distribution for the model at tau_start; num_steps are then
            # spent on the shorter interval [tau_start, 0].
            expected = (B, self.latent_channels, self.latent_resolution, self.latent_resolution)
            if tuple(z_init.shape) != expected:
                raise ValueError(f"z_init shape {tuple(z_init.shape)} != {expected}")
            eps = torch.randn(expected, device=device)
            z = (1.0 - tau_start) * z_init.to(device) + tau_start * eps
            tau_steps = torch.linspace(tau_start, 0.0, self.num_steps + 1, device=device)

        for i in range(self.num_steps):
            tau_current = tau_steps[i]
            tau_next = tau_steps[i + 1]
            dt = tau_next - tau_current  # negative (going from 1 to 0)

            # Map tau to timestep embedder scale
            t_scaled = torch.full((B,), tau_current.item() * self.timestep_scale, device=device)

            # Predict velocity (with optional CFG)
            v = self._predict_velocity(
                z, labels, t_scaled, structure_embedding, device
            )

            # Euler step: z_next = z_current + dt * v
            z = z + dt * v

        return z

    def _predict_velocity(self, z, labels, t_scaled, structure_embedding, device):
        """
        Predict velocity with optional classifier-free guidance.

        When cfg_scale > 1.0, runs the model twice:
        - Conditioned on label (and structure if provided)
        - Unconditional (label masked out, structure preserved for counterfactual)

        CFG is applied only to the label conditioning. Structure conditioning
        is always active during counterfactual generation to preserve anatomy.
        """
        B = z.shape[0]

        if self.cfg_scale > 1.0:
            # Duplicate inputs for conditioned + unconditional pass
            z_in = z.repeat(2, 1, 1, 1)
            labels_in = labels.repeat(2)
            t_in = t_scaled.repeat(2)

            # Label mask: first half conditioned (0), second half masked (1)
            label_mask = torch.zeros(2 * B, dtype=torch.float32, device=device)
            label_mask[B:] = 1.0

            # Structure: always active for counterfactual (never masked during sampling)
            if structure_embedding is not None:
                s_in = structure_embedding.repeat(2, 1)
                structure_mask = torch.zeros(2 * B, dtype=torch.float32, device=device)
            else:
                s_in = torch.zeros(2 * B, self.structure_dim, device=device)
                structure_mask = torch.ones(2 * B, dtype=torch.float32, device=device)

            v_pred = self.model(z_in, labels_in, t_in, label_mask, s_in, structure_mask)

            # Split and apply guidance
            v_cond, v_uncond = v_pred.chunk(2, dim=0)
            v = v_uncond + self.cfg_scale * (v_cond - v_uncond)
        else:
            # No guidance: single forward pass
            label_mask = torch.zeros(B, dtype=torch.float32, device=device)
            if structure_embedding is not None:
                structure_mask = torch.zeros(B, dtype=torch.float32, device=device)
                s = structure_embedding
            else:
                s = torch.zeros(B, self.structure_dim, device=device)
                structure_mask = torch.ones(B, dtype=torch.float32, device=device)

            v = self.model(z, labels, t_scaled, label_mask, s, structure_mask)

        return v

    # ------------------------------------------------------------------
    # Image-editing samplers (opt-in; `sample` above is unchanged).
    # All take and return latents. `labels=None` means the null (masked)
    # label, which the model learned through CFG label dropout.
    # ------------------------------------------------------------------

    def _velocity_w(self, z, labels, tau, w, structure_embedding=None):
        """Velocity at scalar time `tau` with guidance weight `w`.

        w = 1 -> purely conditional, w = 0 -> purely unconditional, w > 1 -> CFG.
        Unlike `_predict_velocity`, the weight is an argument, so inversion and
        generation can use different guidance.
        """
        B, device = z.shape[0], z.device
        t_scaled = torch.full((B,), float(tau) * self.timestep_scale, device=device)
        if structure_embedding is not None:
            s = structure_embedding
            s_mask = torch.zeros(B, dtype=torch.float32, device=device)
        else:
            s = torch.zeros(B, self.structure_dim, device=device)
            s_mask = torch.ones(B, dtype=torch.float32, device=device)
        if labels is None or w == 0.0:
            lab = torch.zeros(B, device=device)
            return self.model(z, lab, t_scaled, torch.ones(B, device=device), s, s_mask)
        if w == 1.0:
            return self.model(z, labels, t_scaled, torch.zeros(B, device=device), s, s_mask)
        label_mask = torch.cat([torch.zeros(B, device=device), torch.ones(B, device=device)])
        v = self.model(z.repeat(2, 1, 1, 1), labels.repeat(2), t_scaled.repeat(2),
                       label_mask, s.repeat(2, 1), s_mask.repeat(2))
        v_cond, v_uncond = v.chunk(2, dim=0)
        return v_uncond + w * (v_cond - v_uncond)

    def _w_at(self, w, tau):
        """Guidance weight at time `tau` under self.guidance_interval (see class docstring).

        Weights w <= 1 (inversion with the source label, unconditional) are never changed.
        """
        if self.guidance_interval is None or w <= 1.0:
            return w
        lo, hi = self.guidance_interval
        return w if lo <= tau <= hi else 1.0

    def _integrate(self, z, tau_from, tau_to, labels, w, solver="euler",
                   structure_embedding=None):
        """Integrate dz/dtau = v from tau_from to tau_to in self.num_steps steps.

        tau_from < tau_to runs towards noise (inversion); tau_from > tau_to
        runs towards data (generation). solver: 'euler' or 'heun' (2nd order,
        2 model calls per step).
        """
        taus = torch.linspace(float(tau_from), float(tau_to), self.num_steps + 1).tolist()
        for i in range(self.num_steps):
            t0, t1 = taus[i], taus[i + 1]
            v0 = self._velocity_w(z, labels, t0, self._w_at(w, t0), structure_embedding)
            if solver == "euler":
                z = z + (t1 - t0) * v0
            elif solver == "heun":
                z_pred = z + (t1 - t0) * v0
                v1 = self._velocity_w(z_pred, labels, t1, self._w_at(w, t1), structure_embedding)
                z = z + (t1 - t0) * 0.5 * (v0 + v1)
            else:
                raise ValueError(f"unknown solver {solver!r}")
        return z

    @torch.no_grad()
    def edit_inversion(self, z_src, target_labels, tau_start=1.0, source_labels=None,
                       w_invert=0.0, solver="euler", structure_embedding=None):
        """Inversion editing: run the ODE source -> noise, then noise -> target.

        Step 1 integrates the source latent from tau=0 up to tau_start with the
        source condition (`source_labels`, or the null label if None) and guidance
        `w_invert`. Step 2 integrates back from tau_start to 0 with the target
        grade and the sampler's cfg_scale. With target == source condition and
        matching guidance the round trip returns z_src up to solver error.
        """
        z = self._integrate(z_src, 0.0, tau_start, source_labels, w_invert, solver,
                            structure_embedding)
        return self._integrate(z, tau_start, 0.0, target_labels, self.cfg_scale, solver,
                               structure_embedding)

    @torch.no_grad()
    def edit_flowedit(self, z_src, source_labels, target_labels, tau_start=1.0,
                      n_avg=1, structure_embedding=None, cfg_src=None, cfg_tar=None):
        """FlowEdit (Kulikov et al., ICCV 2025), adapted to this time convention.

        Inversion-free: z_edit starts at z_src and moves by the difference between
        the target- and source-conditioned velocities, evaluated on noisy copies
        that share the same noise. Steps run from tau_start down to 0; with
        target == source and cfg_src == cfg_tar, z_edit stays exactly z_src.
        cfg_src / cfg_tar default to self.cfg_scale; the paper uses a larger
        target scale (SD3: 3.5 -> 13.5).
        """
        cfg_src = self.cfg_scale if cfg_src is None else cfg_src
        cfg_tar = self.cfg_scale if cfg_tar is None else cfg_tar
        z_edit = z_src.clone()
        taus = torch.linspace(float(tau_start), 0.0, self.num_steps + 1).tolist()
        for i in range(self.num_steps):
            t0, t1 = taus[i], taus[i + 1]
            dv = torch.zeros_like(z_src)
            for _ in range(n_avg):
                eps = torch.randn_like(z_src)
                z_src_t = (1.0 - t0) * z_src + t0 * eps
                z_tar_t = z_edit + z_src_t - z_src
                dv += (self._velocity_w(z_tar_t, target_labels, t0, cfg_tar, structure_embedding)
                       - self._velocity_w(z_src_t, source_labels, t0, cfg_src, structure_embedding))
            z_edit = z_edit + (t1 - t0) * dv / n_avg
        return z_edit

    @torch.no_grad()
    def sample_and_decode(self, labels, structure_embedding=None, device=None,
                          z_init=None, tau_start=1.0):
        """
        Generate images by sampling latents and decoding through the frozen VAE.

        Args:
            labels: [B] tensor of target DR grades (0-4), float.
            structure_embedding: [B, 1024] RETFound embedding of source image.
            device: torch device.

        Returns:
            images: [B, 3, 256, 256] generated fundus images (in diffusion
                pipeline normalization space).
        """
        z_0 = self.sample(labels, structure_embedding, device,
                          z_init=z_init, tau_start=tau_start)
        images = self.vae.decoder(z_0)
        return images


def generate_counterfactual(
    source_image,
    target_dr_grade,
    model,
    vae,
    retfound_encoder,
    num_steps=50,
    cfg_scale=4.0,
    timestep_scale=999,
    device=None,
    tau_start=1.0,
):
    """
    Generate a counterfactual fundus image for a specified DR grade,
    preserving the anatomical structure of the source image.

    Args:
        source_image: [1, 3, 256, 256] or [B, 3, 256, 256] source fundus image,
            normalized with the diffusion pipeline mean/std.
        target_dr_grade: int or float (0-4), or [B] tensor of target grades.
        model: Trained DiT model (in eval mode).
        vae: Frozen VAE (with encoder and decoder).
        retfound_encoder: Frozen RETFound-DINOv2 encoder.
        num_steps: Number of Euler integration steps.
        cfg_scale: Classifier-free guidance scale.
        timestep_scale: Scale for mapping tau to timestep embedder input.
        device: torch device.
        tau_start: SDEdit start level in (0, 1]. 1.0 (default) samples from pure
            noise as before; below 1.0 the source image's own VAE latent seeds
            the trajectory, so its spatial anatomy carries into the output.

    Returns:
        generated_image: [B, 3, 256, 256] counterfactual fundus image.

    Example:
        >>> # Source image is DR2, generate DR4 counterfactual
        >>> cf_image = generate_counterfactual(
        ...     source_image=dr2_image,   # [1, 3, 256, 256]
        ...     target_dr_grade=4,
        ...     model=dit_model,
        ...     vae=vae_model,
        ...     retfound_encoder=retfound,
        ... )
    """
    if device is None:
        device = next(model.parameters()).device

    source_image = source_image.to(device)

    # Ensure batch dimension
    if source_image.ndim == 3:
        source_image = source_image.unsqueeze(0)
    B = source_image.shape[0]

    # Extract structural representation from source image
    with torch.no_grad():
        s = retfound_encoder(source_image)  # [B, 1024]

    # Prepare target label
    if isinstance(target_dr_grade, (int, float)):
        labels = torch.full((B,), float(target_dr_grade), device=device)
    else:
        labels = target_dr_grade.float().to(device)

    # Sample using RF with structure conditioning
    sampler = RectifiedFlowSampler(
        model=model,
        vae=vae,
        num_steps=num_steps,
        cfg_scale=cfg_scale,
        timestep_scale=timestep_scale,
    )

    # SDEdit seed: the same deterministic encoding training uses for z_data
    # (VAE mean, no scale factor -- see RFLightningWrapper.__step).
    z_init = None
    if tau_start < 1.0:
        with torch.no_grad():
            z_init, _ = vae.encoder(source_image)

    generated_image = sampler.sample_and_decode(
        labels=labels,
        structure_embedding=s,
        device=device,
        z_init=z_init,
        tau_start=tau_start,
    )

    return generated_image
