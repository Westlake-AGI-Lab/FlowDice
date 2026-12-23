"""FlowDice parameter space, orthogonal probes and reward-weighted updates."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import math

import torch
import torch.distributed as dist
import torch.nn.functional as F


def seed_for(*parts: object) -> int:
    """Stable across Python processes, independent of PYTHONHASHSEED/global RNG."""
    payload = repr(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)


class ParameterSpace:
    """FP32 CPU centers with active tensor-slice selection for time-bin & block cycling."""

    def __init__(self, named_parameters, *, scale_overrides: dict[str, float] | None = None):
        self.params = sorted(list(named_parameters), key=lambda item: item[0])
        if not self.params:
            raise ValueError("Empty parameter selection")
        if len({n for n, _ in self.params}) != len(self.params):
            raise ValueError("Duplicate parameter names")
        self.center = {n: p.detach().float().cpu().clone() for n, p in self.params}
        self.scales = {n: 1.0 for n, _ in self.params}
        if scale_overrides is not None:
            if set(scale_overrides) != set(self.center):
                raise ValueError("Scale overrides must cover exactly the selected parameters")
            if any(not math.isfinite(v) or v <= 0 for v in scale_overrides.values()):
                raise ValueError("Scale overrides must be finite and positive")
            self.scales = dict(scale_overrides)
        self.numel = sum(p.numel() for _, p in self.params)
        self._active = False
        self.active_names = {n for n, _ in self.params}
        self.active_bin: int | None = None
        self.time_bins = self._infer_time_bins()

    def _infer_time_bins(self) -> int:
        for _, p in self.params:
            if p.ndim >= 3 and p.shape[0] in (1, 2):
                return int(p.shape[1])
        return 2

    def is_binned_param(self, name: str) -> bool:
        p = self.center[name]
        return p.ndim >= 3 and p.shape[0] in (1, 2) and p.shape[1] == self.time_bins

    def _slice_view(self, tensor: torch.Tensor, name: str) -> torch.Tensor:
        if self.active_bin is not None and self.is_binned_param(name):
            return tensor[:, self.active_bin, ...]
        return tensor

    @property
    def active_params(self):
        return [(n, p) for n, p in self.params if n in self.active_names]

    @property
    def active_numel(self) -> int:
        total = 0
        for n, _ in self.active_params:
            total += self._slice_view(self.center[n], n).numel()
        return total

    def set_active_parameters(self, names, *, active_bin: int | None = None):
        names_set = set(names)
        if self._active or not names_set or not names_set.issubset(self.center):
            raise ValueError("Invalid active parameter update")
        if active_bin is not None and not (0 <= active_bin < self.time_bins):
            raise ValueError(f"active_bin={active_bin} out of range [0, {self.time_bins})")
        self.active_names = names_set
        self.active_bin = active_bin

    @torch.no_grad()
    def restore(self, *, active_only: bool = False):
        for name, param in (self.active_params if active_only else self.params):
            param.copy_(self.center[name])


def _qr_orthonormal_rows(n_rows: int, dim: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    """Generate `[n_rows, dim]` rows with exact row norm `sqrt(dim)` and orthogonal chunks."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    chunks = []
    remaining = n_rows
    while remaining > 0:
        k = min(remaining, dim)
        z = torch.randn((dim, k), generator=gen, device=device, dtype=torch.float32)
        q, r = torch.linalg.qr(z, mode="reduced")
        diag = torch.diagonal(r)
        signs = torch.where(diag < 0, -1.0, 1.0)
        q = q * signs.unsqueeze(0)
        chunks.append((q.T * math.sqrt(float(dim))).contiguous())
        remaining -= k
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def sample_directions(
    space: ParameterSpace,
    seed: int,
    step: int,
    n_dirs: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Return `{param_name: Tensor[n_dirs, *active_slice_shape]}` on `device`.

    When running under `torch.distributed`, rank 0 constructs the directions and
    broadcasts them in sorted order so every rank holds bit-identical perturbations.
    """
    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if is_dist else 0

    if not is_dist or rank == 0:
        total_d = space.active_numel
        gen = torch.Generator(device=device).manual_seed(seed_for(seed, "v2-es-dirs", step))

        if total_d <= 65536:
            eps = _qr_orthonormal_rows(n_dirs, total_d, gen, device)
            dirs: dict[str, torch.Tensor] = {}
            offset = 0
            for name, _ in space.active_params:
                sl = space._slice_view(space.center[name], name)
                sz = sl.numel()
                dirs[name] = eps[:, offset : offset + sz].reshape(n_dirs, *sl.shape).contiguous()
                offset += sz
        else:
            # Factor each tensor separately to bound QR memory.
            dirs = {}
            for idx, (name, _) in enumerate(space.active_params):
                sl = space._slice_view(space.center[name], name)
                sz = sl.numel()
                p_gen = torch.Generator(device=device).manual_seed(seed_for(seed, "v2-es-dir-p", step, idx))
                row = _qr_orthonormal_rows(n_dirs, sz, p_gen, device)
                dirs[name] = row.reshape(n_dirs, *sl.shape).contiguous()
    else:
        dirs = {}
        for name, _ in space.active_params:
            sl = space._slice_view(space.center[name], name)
            dirs[name] = torch.empty((n_dirs, *sl.shape), device=device, dtype=torch.float32)

    if is_dist:
        for name, _ in space.active_params:
            dist.broadcast(dirs[name], src=0)
    return dirs


@contextmanager
@torch.no_grad()
def apply_population_directions(
    transformer,
    space: ParameterSpace,
    dirs_gpu: dict[str, torch.Tensor],
    sigma: float,
    cand_indices: list[int] | None = None,
):
    """Build exact `[len(cand_indices), *param.shape]` population_weight on GPU once per step.

    Assigns `population_weight` on EVERY parameter in `space.params` (perturbed for
    `space.active_names`, unperturbed contiguous `center` copy for inactive params) so
    `torch.compile` never hits `None` vs Tensor guard failures across block/bin cycles.
    """
    assigned = []
    n_dirs = next(iter(dirs_gpu.values())).shape[0]
    total_specs = 2 * n_dirs
    c_ids = list(range(total_specs)) if cand_indices is None else cand_indices
    idx_t = torch.tensor(c_ids, device=next(iter(dirs_gpu.values())).device, dtype=torch.long)
    signs = torch.where(idx_t < n_dirs, 1.0, -1.0)
    dir_idx = torch.where(idx_t < n_dirs, idx_t, idx_t - n_dirs)
    try:
        for name, param in space.params:
            mod = transformer.get_submodule(name.removesuffix(".weight"))
            if not hasattr(mod, "population_weight") or mod.population_weight is not None:
                raise ValueError(f"Invalid population module state for {name}")
            base = space.center[name].to(device=param.device, dtype=torch.float32)
            weights = base.unsqueeze(0).repeat(len(c_ids), *([1] * base.ndim))
            if name in space.active_names:
                d_mat = dirs_gpu[name].to(device=param.device)
                sc = sigma * space.scales[name]
                delta = d_mat[dir_idx.to(device=param.device)] * (signs.to(device=param.device) * sc).view(
                    -1, *([1] * (d_mat.ndim - 1))
                )
                if space.active_bin is not None and space.is_binned_param(name):
                    weights[:, :, space.active_bin, ...] += delta
                else:
                    weights += delta
            mod.population_weight = weights
            assigned.append(mod)
        yield
    finally:
        for mod in assigned:
            mod.population_weight = None


class StepProposal:
    """Reversible FP32 CPU parameter proposal supporting active time-bin slices."""

    @torch.no_grad()
    def __init__(self, space: ParameterSpace, dirs_gpu: dict[str, torch.Tensor], coeffs: list[float]):
        if space._active:
            raise ValueError("Cannot build proposal while space is active")
        self.space = space
        self.committed = False
        self.deltas: dict[str, torch.Tensor] = {}
        c_ten = torch.tensor(coeffs, dtype=torch.float32)
        square = 0.0
        for name, _ in space.active_params:
            d_gpu = dirs_gpu[name]
            c_dev = c_ten.to(device=d_gpu.device)
            sl_delta = torch.tensordot(c_dev, d_gpu, dims=([0], [0])).cpu()
            square += sl_delta.double().square().sum().item()
            full_delta = torch.zeros_like(space.center[name])
            if space.active_bin is not None and space.is_binned_param(name):
                full_delta[:, space.active_bin, ...] = sl_delta * space.scales[name]
            else:
                full_delta = sl_delta * space.scales[name]
            self.deltas[name] = full_delta
        self.normalized_rms = math.sqrt(square / max(space.active_numel, 1))

    @classmethod
    @torch.no_grad()
    def from_deltas(cls, space: ParameterSpace, deltas: dict[str, torch.Tensor]) -> "StepProposal":
        if space._active:
            raise ValueError("Cannot build proposal while space is active")
        prop = cls.__new__(cls)
        prop.space = space
        prop.committed = False
        prop.deltas = {}
        square = 0.0
        for name, _ in space.active_params:
            d = deltas[name].detach().to(dtype=torch.float32, device="cpu")
            prop.deltas[name] = d.clone()
            d_sl = space._slice_view(d, name)
            square += (d_sl.double() / space.scales[name]).square().sum().item()
        prop.normalized_rms = math.sqrt(square / max(space.active_numel, 1))
        return prop

    def __enter__(self):
        if self.space._active:
            raise RuntimeError("Nested parameter proposal")
        self.space._active = True
        return self

    @torch.no_grad()
    def set_trial(self, eta: float):
        if not self.space._active or self.committed or not math.isfinite(eta) or eta < 0:
            raise ValueError("Invalid trial coefficient or state")
        for name, param in self.space.active_params:
            param.copy_(self.space.center[name] + eta * self.deltas[name])

    @torch.no_grad()
    def commit(self, eta: float):
        self.set_trial(eta)
        for name, d in self.deltas.items():
            self.space.center[name].add_(d, alpha=eta)
        self.committed = True

    def __exit__(self, *exc):
        try:
            self.space.restore(active_only=True)
        finally:
            self.space._active = False


def estimate_step_update(
    comp_scores: dict[str, torch.Tensor],
    *,
    sigma: float,
    reward_floor: float = 0.01,
    hps_weight: float = 1.0,
    pick_weight: float = 1.0,
    clip_weight: float = 1.0,
    comp_floor: float = 0.002,
    eb_min_weight: float = 0.0,
    clip_pcgrad: bool = False,
    eb_cos_override: tuple[float, float, float] | None = None,
    cand_penalty: torch.Tensor | None = None,
) -> tuple[list[float], dict[str, float]]:
    """Compute antithetic ES coefficients and per-component diagnostics.

    `comp_scores[k]` has shape `[2 * n_dirs, n_cols]` with `+` in first half, `-` in second half.
    """
    hps = comp_scores["hpsv2"].double()
    pick = comp_scores["pickscore"].double()
    clip = comp_scores["clipscore"].double()
    n, p = hps.shape
    if n % 2 != 0:
        raise ValueError("Expected even candidate count for antithetic pairs")
    n_dirs = n // 2

    def _safe_mean(mat: torch.Tensor) -> float:
        fin = mat[torch.isfinite(mat)]
        return float(fin.mean().item()) if fin.numel() > 0 else 0.0

    if not (torch.isfinite(hps).all() and torch.isfinite(pick).all() and torch.isfinite(clip).all()):
        return [0.0] * n_dirs, {
            "nonfinite_candidates": 1.0,
            "prompt_reward_std_mean": 0.0,
            "hps_std_mean": 0.0,
            "pick_std_mean": 0.0,
            "clip_std_mean": 0.0,
            "split_half_direction_cosine": 0.0,
            "split_half_hps_cosine": 0.0,
            "split_half_pick_cosine": 0.0,
            "split_half_clip_cosine": 0.0,
            "eb_w_hps": 0.0,
            "eb_w_pick": 0.0,
            "eb_w_clip": 0.0,
            "clip_pcgrad_applied": 0.0,
            "advantage_abs_mean": 0.0,
            "rollout_hps_mean": _safe_mean(hps),
            "rollout_pick_mean": _safe_mean(pick),
            "rollout_clip_mean": _safe_mean(clip),
        }

    def _norm_mat(mat: torch.Tensor, floor: float) -> tuple[torch.Tensor, torch.Tensor]:
        cent = mat - mat.mean(0, keepdim=True)
        std = cent.std(0, unbiased=False)
        denom = std.clamp_min(floor)
        normed = torch.where(std > 1e-10, cent / denom, torch.zeros_like(cent))
        return normed, std

    hps_norm, hps_std = _norm_mat(hps, comp_floor)
    pick_norm, pick_std = _norm_mat(pick, comp_floor)
    clip_norm, clip_std = _norm_mat(clip, comp_floor)

    def _split_half(mat: torch.Tensor) -> float:
        if p < 2:
            return 0.0
        paired = mat[:n_dirs] - mat[n_dirs:]
        ha = paired[:, ::2].mean(1)
        hb = paired[:, 1::2].mean(1)
        if ha.norm().item() < 1e-12 or hb.norm().item() < 1e-12:
            return 0.0
        return float(F.cosine_similarity(ha, hb, dim=0).item())

    cosines = (_split_half(hps_norm), _split_half(pick_norm), _split_half(clip_norm))
    # Spearman-Brown correction for the agreement between prompt halves.
    def reliability(cosine):
        c = max(0.0, cosine)
        return 2 * c / (1 + c)

    weights = [reliability(c) for c in (eb_cos_override or cosines)]
    strongest = max(weights)
    floor = eb_min_weight if eb_min_weight > 0 else 0.05
    if strongest > 1e-8:
        weights = [max(floor, weight / strongest) for weight in weights]
    else:
        weights = [floor] * 3
    w_h, w_p, w_c = weights
    combined = (w_h * hps_weight) * hps + (w_p * pick_weight) * pick + (w_c * clip_weight) * clip
    adv, comb_std = _norm_mat(combined, reward_floor)
    fitness = adv.mean(1)
    if cand_penalty is not None:
        cp = cand_penalty.to(device=fitness.device, dtype=torch.float64)
        if torch.isfinite(cp).all() and cp.shape == fitness.shape and float(cp.abs().max().item()) > 0.0:
            pen_scale = max(float(comb_std.mean().item()), float(reward_floor))
            fitness = fitness - (cp - cp.mean()) / pen_scale
    if fitness.abs().max().item() < 1e-12:
        coeffs = torch.zeros(n_dirs, device=hps.device, dtype=torch.float64)
    else:
        coeffs = sigma * (fitness[:n_dirs] - fitness[n_dirs:]) / float(n)

    clip_pcgrad_applied = 0.0
    if clip_pcgrad and coeffs.abs().max().item() > 1e-12:
        clip_grad = (clip[:n_dirs] - clip[n_dirs:]).mean(1)
        clip_sq = float(torch.dot(clip_grad, clip_grad).item())
        if clip_sq > 1e-18:
            dot_c = float(torch.dot(coeffs, clip_grad).item())
            if dot_c < 0.0:
                coeffs = coeffs - (dot_c / clip_sq) * clip_grad
                clip_pcgrad_applied = 1.0

    diag = {
        "nonfinite_candidates": 0.0,
        "prompt_reward_std_mean": float(comb_std.mean().item()),
        "hps_std_mean": float(hps_std.mean().item()),
        "pick_std_mean": float(pick_std.mean().item()),
        "clip_std_mean": float(clip_std.mean().item()),
        "split_half_direction_cosine": _split_half(adv),
        "split_half_hps_cosine": cosines[0],
        "split_half_pick_cosine": cosines[1],
        "split_half_clip_cosine": cosines[2],
        "eb_w_hps": w_h,
        "eb_w_pick": w_p,
        "eb_w_clip": w_c,
        "clip_pcgrad_applied": clip_pcgrad_applied,
        "advantage_abs_mean": float(adv.abs().mean().item()),
        "rollout_hps_mean": float(hps.mean().item()),
        "rollout_pick_mean": float(pick.mean().item()),
        "rollout_clip_mean": float(clip.mean().item()),
    }
    return coeffs.cpu().tolist(), diag
