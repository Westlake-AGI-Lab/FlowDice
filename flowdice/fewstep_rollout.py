"""Four-step Euler rollout, cold-start LoRA merge and velocity drift probes."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
from pathlib import Path
import re

import torch
import torch.nn.functional as F

from flowdice.fewstep_steering import FOUR_STEP_SIGMAS, fewstep_bin_cutoffs
from flowdice.rollout_engine import euler_step


@torch.no_grad()
def merge_cold_start_lora(
    transformer: torch.nn.Module,
    ckpt_path: str | Path,
    *,
    expected_sha256: str | None = None,
    rank: int = 32,
    alpha: float = 64.0,
) -> dict[str, int | float]:
    """Merge AC-DMD cold-start LoRA into transformer weights using exact FP32 deltas."""
    ckpt = Path(ckpt_path)
    if expected_sha256:
        got = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        if got != expected_sha256:
            raise ValueError("Cold-start checkpoint SHA-256 mismatch")

    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for name, weight in state.items():
        match = re.fullmatch(r"(.+)\.lora_([AB])(?:\.default)?\.weight", name)
        if not match or not torch.is_tensor(weight):
            raise ValueError(f"Unexpected cold-start tensor key: {name}")
        pairs.setdefault(match[1], {})[match[2]] = weight
    if not pairs:
        raise ValueError(f"No LoRA pairs found in {ckpt}")

    named_mods = dict(transformer.named_modules())
    checked = []
    for mod_name, pair in pairs.items():
        if set(pair) != {"A", "B"}:
            raise ValueError(f"Incomplete cold-start LoRA pair for {mod_name}")
        if mod_name not in named_mods:
            raise ValueError(f"Missing target module {mod_name} in transformer")
        layer = named_mods[mod_name]
        base = layer.get_base_layer() if hasattr(layer, "get_base_layer") else layer
        a, b = pair["A"], pair["B"]
        if (
            a.ndim != 2
            or b.ndim != 2
            or a.shape[0] != rank
            or b.shape[1] != rank
            or tuple(base.weight.shape) != (b.shape[0], a.shape[1])
            or not torch.isfinite(a).all()
            or not torch.isfinite(b).all()
        ):
            raise ValueError(f"Invalid cold-start LoRA shape/value on {mod_name}")
        checked.append((base.weight, a, b))

    scale = float(alpha) / float(rank)
    for weight, a, b in checked:
        delta = b.to(weight.device, torch.float32) @ a.to(weight.device, torch.float32)
        weight.add_((scale * delta).to(weight.dtype))
    return {"merged_pairs": len(checked), "rank": int(rank), "alpha": float(alpha)}


class FewStepPromptEncoder:
    """Exact SD3.5-M text encoder (2xCLIP-77 + T5-128) with an LRU embedding cache."""

    def __init__(
        self,
        text_encoders: list,
        tokenizers: list,
        device: torch.device,
        *,
        max_t5_length: int = 128,
        max_lru_cache: int = 4096,
    ):
        self.text_encoders = text_encoders
        self.tokenizers = tokenizers
        self.device = device
        self.max_t5_length = int(max_t5_length)
        self.max_lru_cache = int(max_lru_cache)
        self._lru: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()

    @torch.inference_mode()
    def _encode_chunk(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        clip_embeds_list = []
        pooled_list = []
        for encoder, tokenizer in zip(self.text_encoders[:2], self.tokenizers[:2]):
            ids = tokenizer(
                prompts,
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(self.device)
            out = encoder(ids, output_hidden_states=True)
            clip_embeds_list.append(out.hidden_states[-2].to(dtype=encoder.dtype, device=self.device))
            pooled_list.append(out[0])
        clip_embeds = torch.cat(clip_embeds_list, dim=-1)
        pooled = torch.cat(pooled_list, dim=-1)

        t5_ids = self.tokenizers[2](
            prompts,
            padding="max_length",
            max_length=self.max_t5_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        ).input_ids.to(self.device)
        t5_embeds = self.text_encoders[2](t5_ids)[0].to(dtype=self.text_encoders[2].dtype, device=self.device)
        clip_embeds = F.pad(clip_embeds, (0, t5_embeds.shape[-1] - clip_embeds.shape[-1]))
        return torch.cat([clip_embeds, t5_embeds], dim=-2), pooled

    @torch.inference_mode()
    def encode(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        resolved: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        seen_miss: set[str] = set()
        missing = []
        for p in prompts:
            if p in resolved or p in seen_miss:
                continue
            if p in self._lru:
                self._lru.move_to_end(p)
                resolved[p] = self._lru[p]
            else:
                seen_miss.add(p)
                missing.append(p)

        for s in range(0, len(missing), 32):
            chunk = missing[s : s + 32]
            pe, ppe = self._encode_chunk(chunk)
            pe_cpu, ppe_cpu = pe.detach().cpu(), ppe.detach().cpu()
            for idx, p in enumerate(chunk):
                entry = (pe_cpu[idx], ppe_cpu[idx])
                resolved[p] = entry
                if self.max_lru_cache > 0:
                    self._lru[p] = entry
                    self._lru.move_to_end(p)
                    while len(self._lru) > self.max_lru_cache:
                        self._lru.popitem(last=False)

        pe_list = [resolved[p][0] for p in prompts]
        ppe_list = [resolved[p][1] for p in prompts]
        return torch.stack(pe_list, dim=0).to(self.device), torch.stack(ppe_list, dim=0).to(self.device)


def select_fewstep_probe_indices(
    sigmas: tuple[float, ...],
    time_bins: int,
    active_bin: int | None,
) -> tuple[int, ...]:
    """Return Euler step indices handled by `active_bin`, or all steps when unsplit."""
    n_steps = len(sigmas) - 1
    if active_bin is None:
        return tuple(range(n_steps))
    cutoffs = fewstep_bin_cutoffs(time_bins)
    matched = []
    for idx in range(n_steps):
        t = float(sigmas[idx])
        assigned = 0
        for bi in range(1, len(cutoffs)):
            if t < cutoffs[bi]:
                assigned = bi
        if assigned == active_bin:
            matched.append(idx)
    return tuple(matched) if matched else tuple(range(n_steps))


@torch.no_grad()
def fewstep_rollout_to_01(
    transformer,
    vae,
    encoder: FewStepPromptEncoder,
    prompts: list[str],
    latents: torch.Tensor,
    *,
    steering,
    cand_idx: torch.Tensor | None,
    sigmas: tuple[float, ...] = FOUR_STEP_SIGMAS,
    autocast_dtype: torch.dtype = torch.bfloat16,
    transformer_override=None,
    return_latents: bool = False,
    decode: bool = True,
) -> torch.Tensor | tuple[torch.Tensor | None, torch.Tensor]:
    """Run full 4-step Euler rollout (`CFG=1.0`, FP32 Euler math) -> `[N, 3, H, W]` in `[0, 1]`."""
    device = encoder.device
    tr = transformer_override if transformer_override is not None else transformer
    pe, ppe = encoder.encode(prompts)
    if steering is not None:
        steering.set_cand_idx(cand_idx)
    elif cand_idx is not None:
        raise ValueError("Candidate indices require FlowDice steering")

    n_steps = len(sigmas) - 1
    x = latents.to(device=device, dtype=torch.float32)
    N = x.shape[0]
    for idx in range(n_steps):
        sigma = float(sigmas[idx])
        sigma_next = float(sigmas[idx + 1])
        t_batch = torch.full((N,), sigma * 1000.0, device=device, dtype=torch.float32)
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=(device.type == "cuda" and autocast_dtype != torch.float32)):
            v = tr(
                hidden_states=x,
                timestep=t_batch,
                encoder_hidden_states=pe,
                pooled_projections=ppe,
                return_dict=False,
            )[0]
        x = euler_step(x, v, sigma, sigma_next)

    if steering is not None:
        steering.set_cand_idx(None)
    if not decode:
        return (None, x) if return_latents else x
    z_dec = (x / vae.config.scaling_factor) + vae.config.shift_factor
    with torch.autocast(device.type, dtype=autocast_dtype, enabled=(device.type == "cuda" and autocast_dtype != torch.float32)):
        img = vae.decode(z_dec.to(dtype=vae.dtype), return_dict=False)[0]
        img = (img / 2.0 + 0.5).clamp(0.0, 1.0)
    if return_latents:
        return img.float(), x.detach().float()
    return img.float()


@torch.no_grad()
def fewstep_rollout_with_prefix_sharing(
    transformer,
    vae,
    encoder: FewStepPromptEncoder,
    unique_prompts: list[str],
    unique_latents: torch.Tensor,
    *,
    steering,
    prefix_cutoff: float,
    batch_img: int,
    cand_ids: list[int],
    sigmas: tuple[float, ...] = FOUR_STEP_SIGMAS,
    autocast_dtype: torch.dtype = torch.bfloat16,
    transformer_override=None,
) -> torch.Tensor:
    """Exact prefix sharing when active perturbations only apply for `sigma < prefix_cutoff`.

    Returns `[len(unique_prompts) * len(cand_ids), 3, H, W]` ordered `(p0_c0..p0_cK, p1_c0..)`.
    """
    device = encoder.device
    tr = transformer_override if transformer_override is not None else transformer
    cand_t = torch.tensor(cand_ids, device=device, dtype=torch.long)
    n_c = int(cand_t.numel())
    n_steps = len(sigmas) - 1

    split_idx = 0
    while split_idx < n_steps and float(sigmas[split_idx]) >= prefix_cutoff:
        split_idx += 1

    P = len(unique_prompts)
    if split_idx == 0:
        all_p = [p for p in unique_prompts for _ in range(n_c)]
        expanded = unique_latents.repeat_interleave(n_c, dim=0)
        all_c = cand_t.repeat(P)
        out = []
        for s in range(0, len(all_p), batch_img):
            e = min(s + batch_img, len(all_p))
            out.append(
                fewstep_rollout_to_01(
                    transformer, vae, encoder, all_p[s:e], expanded[s:e],
                    steering=steering, cand_idx=all_c[s:e], sigmas=sigmas,
                    autocast_dtype=autocast_dtype, transformer_override=tr,
                )
            )
        return torch.cat(out, dim=0)

    # Stage 1: shared prefix [0, split_idx) on P unique trajectories
    pe_u, ppe_u = encoder.encode(unique_prompts)
    steering.set_cand_idx(torch.zeros(P, dtype=torch.long, device=device))
    x_early = unique_latents.to(device=device, dtype=torch.float32)
    for idx in range(split_idx):
        sigma = float(sigmas[idx])
        sigma_next = float(sigmas[idx + 1])
        t_batch = torch.full((P,), sigma * 1000.0, device=device, dtype=torch.float32)
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=(device.type == "cuda" and autocast_dtype != torch.float32)):
            v = tr(
                hidden_states=x_early,
                timestep=t_batch,
                encoder_hidden_states=pe_u,
                pooled_projections=ppe_u,
                return_dict=False,
            )[0]
        x_early = euler_step(x_early, v, sigma, sigma_next)

    # Stage 2: expand P -> P * n_c on suffix [split_idx, n_steps)
    total_imgs = P * n_c
    all_p_idx = torch.arange(P, device=device).repeat_interleave(n_c)
    all_c_idx = cand_t.repeat(P)
    x_all = x_early[all_p_idx]
    out_imgs = []
    for s in range(0, total_imgs, batch_img):
        e = min(s + batch_img, total_imgs)
        p_idx_b = all_p_idx[s:e]
        p_idx_cpu = p_idx_b.cpu()
        p_sub = [unique_prompts[pi] for pi in p_idx_cpu.tolist()]
        pe_s, ppe_s = encoder.encode(p_sub)
        steering.set_cand_idx(all_c_idx[s:e])
        x_b = x_all[s:e].clone()
        bs = e - s
        for idx in range(split_idx, n_steps):
            sigma = float(sigmas[idx])
            sigma_next = float(sigmas[idx + 1])
            t_batch = torch.full((bs,), sigma * 1000.0, device=device, dtype=torch.float32)
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=(device.type == "cuda" and autocast_dtype != torch.float32)):
                v = tr(
                    hidden_states=x_b,
                    timestep=t_batch,
                    encoder_hidden_states=pe_s,
                    pooled_projections=ppe_s,
                    return_dict=False,
                )[0]
            x_b = euler_step(x_b, v, sigma, sigma_next)

        z_dec = (x_b / vae.config.scaling_factor) + vae.config.shift_factor
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=(device.type == "cuda" and autocast_dtype != torch.float32)):
            img = vae.decode(z_dec.to(dtype=vae.dtype), return_dict=False)[0]
            img = (img / 2.0 + 0.5).clamp(0.0, 1.0)
        out_imgs.append(img.float())

    steering.set_cand_idx(None)
    return torch.cat(out_imgs, dim=0)


class FewStepDriftProbe:
    """Pure-forward relative velocity drift probe on unperturbed 4-step Euler trajectory states."""

    def __init__(
        self,
        transformer,
        encoder: FewStepPromptEncoder,
        *,
        probe_indices: tuple[int, ...],
        sigmas: tuple[float, ...] = FOUR_STEP_SIGMAS,
        autocast_dtype: torch.dtype = torch.bfloat16,
    ):
        self.transformer = transformer
        self.encoder = encoder
        self.probe_indices = tuple(probe_indices)
        self.sigmas = sigmas
        self.autocast_dtype = autocast_dtype
        self._hs: torch.Tensor | None = None
        self._ts: torch.Tensor | None = None
        self._pe: torch.Tensor | None = None
        self._ppe: torch.Tensor | None = None
        self._v_ref: torch.Tensor | None = None

    @torch.no_grad()
    def capture_and_anchor(self, prompt: str, latents: torch.Tensor) -> None:
        device = self.encoder.device
        pe, ppe = self.encoder.encode([prompt])
        n_steps = len(self.sigmas) - 1
        x = latents.unsqueeze(0).to(device=device, dtype=torch.float32)
        hs_list, ts_list, vref_list = [], [], []
        capture_set = set(self.probe_indices)

        for idx in range(n_steps):
            sigma = float(self.sigmas[idx])
            sigma_next = float(self.sigmas[idx + 1])
            t_b = torch.full((1,), sigma * 1000.0, device=device, dtype=torch.float32)
            with torch.autocast(device.type, dtype=self.autocast_dtype, enabled=(device.type == "cuda" and self.autocast_dtype != torch.float32)):
                v = self.transformer(
                    hidden_states=x,
                    timestep=t_b,
                    encoder_hidden_states=pe,
                    pooled_projections=ppe,
                    return_dict=False,
                )[0]
            if idx in capture_set:
                vf = v.float()
                if not torch.isfinite(vf).all():
                    raise ValueError("Nonfinite unperturbed velocity in drift probe")
                hs_list.append(x)
                ts_list.append(t_b)
                vref_list.append(vf)
            if idx < max(self.probe_indices):
                x = euler_step(x, v, sigma, sigma_next)

        self._hs = torch.cat(hs_list, dim=0)
        self._ts = torch.cat(ts_list, dim=0)
        m = len(hs_list)
        self._pe = pe.repeat(m, 1, 1)
        self._ppe = ppe.repeat(m, 1)
        self._v_ref = torch.cat(vref_list, dim=0)

    @torch.no_grad()
    def drift(self) -> torch.Tensor:
        if self._hs is None or self._v_ref is None:
            raise ValueError("Probe must be captured and anchored before measuring drift")
        device = self.encoder.device
        with torch.autocast(device.type, dtype=self.autocast_dtype, enabled=(device.type == "cuda" and self.autocast_dtype != torch.float32)):
            v = self.transformer(
                hidden_states=self._hs,
                timestep=self._ts,
                encoder_hidden_states=self._pe,
                pooled_projections=self._ppe,
                return_dict=False,
            )[0].float()
        if not torch.isfinite(v).all():
            raise ValueError("Nonfinite trial velocity in drift probe")
        diff_sq = (v - self._v_ref).square().mean(dim=(1, 2, 3))
        ref_sq = self._v_ref.square().mean(dim=(1, 2, 3)).clamp_min(1e-8)
        return diff_sq / ref_sq
