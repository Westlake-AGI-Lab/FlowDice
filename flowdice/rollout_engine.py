"""Fast compile-friendly rollout, exact prefix-sharing, and batched drift-probe engines."""
from __future__ import annotations

from contextlib import contextmanager

import torch


LATENT_SHAPE = (16, 64, 64)


def initial_latent(seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(LATENT_SHAPE, generator=generator, dtype=torch.float32)


def euler_step(latents, velocity, sigma, sigma_next):
    """Integrate velocity in FP32 before restoring the rollout precision."""
    current = torch.as_tensor(sigma, dtype=torch.float32, device=latents.device)
    following = torch.as_tensor(sigma_next, dtype=torch.float32, device=latents.device)
    return (latents.float() + (following - current) * velocity.float()).to(latents.dtype)


@torch.no_grad()
def rollout_latents_to_01(
    backend,
    prompts: list[str],
    steps: int,
    guidance_scale: float,
    latents: torch.Tensor,
    *,
    steering,
    cand_idx: torch.Tensor | None,
    transformer_override=None,
    return_latents: bool = False,
    decode: bool = True,
) -> torch.Tensor | tuple[torch.Tensor | None, torch.Tensor]:
    """Run full denoising trajectory on GPU and return `[N, 3, H, W]` in `[0, 1]`."""

    pipe = backend.pipe
    device = backend.device
    embeds = backend.embeds(prompts)
    do_cfg = guidance_scale > 1.0
    pe = torch.cat((embeds[1], embeds[0]), dim=0) if do_cfg else embeds[0]
    ppe = torch.cat((embeds[3], embeds[2]), dim=0) if do_cfg else embeds[2]

    pipe.scheduler.set_timesteps(steps, device=device)
    sigmas = pipe.scheduler.sigmas.float()
    tr = transformer_override if transformer_override is not None else pipe.transformer

    if steering is not None:
        steering.guided = do_cfg
        steering.set_cand_idx(cand_idx)

    z = latents
    for idx in range(len(sigmas) - 1):
        sigma = sigmas[idx]
        z_in = torch.cat((z, z), dim=0) if do_cfg else z
        t = torch.full((z_in.shape[0],), sigma * 1000.0, device=device, dtype=torch.long)
        with torch.autocast(device.type, dtype=backend.dtype, enabled=backend.dtype != torch.float32):
            v = tr(
                hidden_states=z_in,
                timestep=t,
                encoder_hidden_states=pe,
                pooled_projections=ppe,
                return_dict=False,
            )[0]
        v = v.to(pe.dtype)
        if do_cfg:
            vu, vc = v.chunk(2)
            v = vu + guidance_scale * (vc - vu)
        z = euler_step(z, v, sigma, sigmas[idx + 1])

    if steering is not None:
        steering.set_cand_idx(None)
    if not decode:
        return (None, z) if return_latents else z

    z_dec = (z / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    with torch.autocast(device.type, dtype=backend.dtype, enabled=backend.dtype != torch.float32):
        img = pipe.vae.decode(z_dec.to(dtype=pipe.vae.dtype), return_dict=False)[0]
    imgs_01 = (img / 2.0 + 0.5).clamp(0.0, 1.0)
    if return_latents:
        return imgs_01, z
    return imgs_01


@torch.no_grad()
def rollout_with_prefix_sharing(
    backend,
    steering,
    unique_prompts: list[str],
    unique_latents: torch.Tensor,
    *,
    steps: int,
    guidance_scale: float,
    prefix_cutoff: float,
    batch_img: int,
    n_cands: int,
    cand_ids: list[int] | None = None,
    transformer_override=None,
) -> torch.Tensor:
    """Exact prefix sharing when active perturbations only affect `sigma < prefix_cutoff`.

    Returns `[len(unique_prompts) * n_c, 3, H, W]` in `[0, 1]` ordered `(p0_c0..p0_cK, p1_c0..)`.
    """

    pipe = backend.pipe
    device = backend.device
    do_cfg = guidance_scale > 1.0
    pipe.scheduler.set_timesteps(steps, device=device)
    sigmas = pipe.scheduler.sigmas.float()
    tr = transformer_override if transformer_override is not None else pipe.transformer
    cand_t = torch.arange(n_cands, device=device, dtype=torch.long) if cand_ids is None else torch.tensor(cand_ids, device=device, dtype=torch.long)
    n_c = int(cand_t.numel())

    split_idx = 0
    while split_idx < len(sigmas) - 1 and float(sigmas[split_idx].item()) >= prefix_cutoff:
        split_idx += 1

    if split_idx == 0:
        P = len(unique_prompts)
        all_p = [p for p in unique_prompts for _ in range(n_c)]
        all_l = unique_latents.repeat_interleave(n_c, dim=0)
        all_c = cand_t.repeat(P)
        out = []
        for s in range(0, len(all_p), batch_img):
            e = min(s + batch_img, len(all_p))
            out.append(
                rollout_latents_to_01(
                    backend, all_p[s:e], steps, guidance_scale, all_l[s:e],
                    steering=steering, cand_idx=all_c[s:e], transformer_override=tr,
                )
            )
        return torch.cat(out, dim=0)

    # Stage 1: Shared prefix [0, split_idx) on P unique trajectories only
    P = len(unique_prompts)
    embeds_u = backend.embeds(unique_prompts)
    pe_u = torch.cat((embeds_u[1], embeds_u[0]), dim=0) if do_cfg else embeds_u[0]
    ppe_u = torch.cat((embeds_u[3], embeds_u[2]), dim=0) if do_cfg else embeds_u[2]

    steering.guided = do_cfg
    steering.set_cand_idx(torch.zeros(P, dtype=torch.long, device=device))

    z_early = unique_latents.clone()
    for idx in range(split_idx):
        sigma = sigmas[idx]
        z_in = torch.cat((z_early, z_early), dim=0) if do_cfg else z_early
        t = torch.full((z_in.shape[0],), sigma * 1000.0, device=device, dtype=torch.long)
        with torch.autocast(device.type, dtype=backend.dtype, enabled=backend.dtype != torch.float32):
            v = tr(
                hidden_states=z_in,
                timestep=t,
                encoder_hidden_states=pe_u,
                pooled_projections=ppe_u,
                return_dict=False,
            )[0]
        v = v.to(pe_u.dtype)
        if do_cfg:
            vu, vc = v.chunk(2)
            v = vu + guidance_scale * (vc - vu)
        z_early = euler_step(z_early, v, sigma, sigmas[idx + 1])

    # Stage 2: Expand P -> P * n_c for suffix [split_idx, steps)
    total_imgs = P * n_c
    all_p_idx = torch.arange(P, device=device).repeat_interleave(n_c)
    all_c_idx = cand_t.repeat(P)
    z_all = z_early[all_p_idx]

    out_imgs = []
    for s in range(0, total_imgs, batch_img):
        e = min(s + batch_img, total_imgs)
        p_idx_b = all_p_idx[s:e]
        p_sub = [unique_prompts[idx] for idx in p_idx_b.tolist()]
        emb_s = backend.embeds(p_sub)
        pe_s = torch.cat((emb_s[1], emb_s[0]), dim=0) if do_cfg else emb_s[0]
        ppe_s = torch.cat((emb_s[3], emb_s[2]), dim=0) if do_cfg else emb_s[2]
        steering.set_cand_idx(all_c_idx[s:e])
        z_b = z_all[s:e].clone()

        for idx in range(split_idx, len(sigmas) - 1):
            sigma = sigmas[idx]
            z_in = torch.cat((z_b, z_b), dim=0) if do_cfg else z_b
            t = torch.full((z_in.shape[0],), sigma * 1000.0, device=device, dtype=torch.long)
            with torch.autocast(device.type, dtype=backend.dtype, enabled=backend.dtype != torch.float32):
                v = tr(
                    hidden_states=z_in,
                    timestep=t,
                    encoder_hidden_states=pe_s,
                    pooled_projections=ppe_s,
                    return_dict=False,
                )[0]
            v = v.to(pe_s.dtype)
            if do_cfg:
                vu, vc = v.chunk(2)
                v = vu + guidance_scale * (vc - vu)
            z_b = euler_step(z_b, v, sigma, sigmas[idx + 1])

        z_dec = (z_b / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
        with torch.autocast(device.type, dtype=backend.dtype, enabled=backend.dtype != torch.float32):
            img = pipe.vae.decode(z_dec.to(dtype=pipe.vae.dtype), return_dict=False)[0]
        out_imgs.append((img / 2.0 + 0.5).clamp(0.0, 1.0))

    steering.set_cand_idx(None)
    return torch.cat(out_imgs, dim=0)


class BatchedForwardDriftProbe:
    """Capture one trajectory and re-evaluate selected states in CFG order."""

    def __init__(self, backend, indices):
        self.backend = backend
        self.indices = set(indices)
        self.states = []
        self.old = None

    @contextmanager
    def capture(self):
        count = 0

        def collect(module, args, kwargs):
            nonlocal count
            if count in self.indices:
                self.states.append({
                    key: kwargs[key].detach().clone()
                    for key in ("hidden_states", "timestep", "encoder_hidden_states", "pooled_projections")
                })
            count += 1

        handle = self.backend.pipe.transformer.register_forward_pre_hook(collect, with_kwargs=True)
        try:
            yield
        finally:
            handle.remove()

    @torch.no_grad()
    def predictions(self):
        if not self.states:
            raise ValueError("No captured forward probe states")
        backend = self.backend
        scale = backend.cfg["guidance_scale"]
        # Each capture contains one prompt, with the unconditional branch first under CFG.
        branches = range(2 if scale > 1.0 else 1)
        batch = {
            key: torch.stack([state[key][i] for i in branches for state in self.states])
            for key in self.states[0]
        }
        with torch.autocast(backend.device.type, dtype=backend.dtype, enabled=backend.dtype != torch.float32):
            velocity = backend.pipe.transformer(**batch, return_dict=False)[0]
        if scale > 1.0:
            uncond, cond = velocity.to(batch["encoder_hidden_states"].dtype).chunk(2)
            velocity = uncond + scale * (cond - uncond)
        if not torch.isfinite(velocity).all():
            raise ValueError("Nonfinite behavior probe")
        return velocity.float()

    def anchor(self):
        self.old = self.predictions()

    def drift(self):
        if self.old is None:
            raise ValueError("Probe has no frozen center predictions")
        delta = (self.predictions() - self.old).double().flatten(1)
        norm = self.old.double().flatten(1).square().mean(1)
        return delta.square().mean(1) / norm.clamp_min(1e-6)
