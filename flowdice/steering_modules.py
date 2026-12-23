"""Spectral adapters for classifier-free guidance and shared basis construction."""
from __future__ import annotations

from pathlib import Path
import torch
from torch import nn


def resolve_targets(transformer, targets: tuple[str, ...], rank: int):
    """Resolve top-level and per-block projections in the requested order."""
    resolved = {}
    for target in targets:
        name, _, override = target.partition(":")
        name = name.strip()
        target_rank = int(override) if override else rank
        if target_rank <= 0:
            raise ValueError(f"Expected a positive rank for {name}")
        try:
            top = transformer.get_submodule(name)
        except AttributeError:
            top = None
        if isinstance(top, nn.Linear):
            resolved.setdefault(name, (top, target_rank))
            continue
        for idx, block in enumerate(transformer.transformer_blocks):
            if block.context_pre_only and any(
                key in name for key in ("to_add_out", "add_", "ff_context", "norm1_context")
            ):
                continue
            try:
                mod = block.get_submodule(name)
            except AttributeError:
                continue
            if isinstance(mod, nn.Linear):
                resolved.setdefault(f"transformer_blocks.{idx}.{name}", (mod, target_rank))
    if not resolved:
        raise ValueError(f"No linear projections matched {targets}")
    return [(name, mod, rank) for name, (mod, rank) in resolved.items()]


@torch.no_grad()
def load_adapter(steering, center, *, allow_partial=False):
    """Load spectral tensors, allowing extra zero-valued weights from older checkpoints."""
    names = {name for name, _ in steering.parameters}
    if not allow_partial and any(t.count_nonzero().item() for key, t in center.items() if key not in names):
        raise ValueError("Checkpoint contains active weights outside the configured spectral adapter")
    matched = []
    for name, parameter in steering.parameters:
        if name not in center or center[name].shape != parameter.shape:
            if allow_partial:
                continue
            raise ValueError(f"Missing or incompatible adapter tensor: {name}")
        matched.append((parameter, center[name]))
    if not matched:
        raise ValueError("Checkpoint has no compatible FlowDice spectral tensors")
    for parameter, value in matched:
        parameter.copy_(value)


def spectral_basis(weight: torch.Tensor, rank: int, dtype: torch.dtype):
    """Fix singular vector signs so learned mixing coefficients transfer across loads."""
    if rank < 1:
        raise ValueError("SVF rank must be positive")
    u, values, vh = torch.linalg.svd(weight.float(), full_matrices=False)
    u = u[:, :rank]
    peaks = u.abs().argmax(dim=0)
    columns = torch.arange(rank, device=weight.device)
    signs = torch.where(u[peaks, columns] < 0, -1.0, 1.0)
    v = (vh[:rank] * signs[:, None]).T
    us = (u * signs * values[:rank]).T
    return v.to(dtype).contiguous(), us.to(dtype).contiguous()


class FastSVFMix(nn.Module):
    """Top-k spectral rotation matrix M_k[k, k] shared across timesteps & CFG passes."""

    def __init__(self, mix_rank: int, device: torch.device):
        super().__init__()
        self.mix_rank = int(mix_rank)
        self.weight = nn.Parameter(
            torch.zeros(self.mix_rank, self.mix_rank, device=device, dtype=torch.float32),
            requires_grad=False,
        )
        self.register_buffer("population_weight", None, persistent=False)
        self.cand_idx: torch.Tensor | None = None

    def select_matrix(self, batch: int, guided: bool) -> torch.Tensor:
        weights = self.population_weight
        if weights is None:
            return self.weight.unsqueeze(0).expand(batch, -1, -1)
        if self.cand_idx is not None:
            idx = torch.cat((self.cand_idx, self.cand_idx), dim=0) if guided else self.cand_idx
            return weights[idx]
        return torch.cat((weights, weights), dim=0) if guided else weights


class FastSVFBlock(nn.Module):
    """Unified Block-Diagonal Spectral Subspace module (Block-Diag SVFT) for Multi-Step CFG:
    W(theta) = W + U_r diag(sigma_r) blockdiag(M_1, ..., M_{r/b}) V_r^T.
    Shared across uncond/cond CFG passes, optionally time-binned `[1, time_bins, nb, b, b]`.
    """

    def __init__(self, rank: int, blk_size: int, device: torch.device, *, time_bins: int = 1):
        super().__init__()
        self.rank = int(rank)
        self.blk_size = int(blk_size)
        assert self.rank % self.blk_size == 0, f"rank={rank} must be divisible by blk_size={blk_size}"
        self.n_blocks = self.rank // self.blk_size
        self.time_bins = int(time_bins)
        self.weight = nn.Parameter(
            torch.zeros(1, self.time_bins, self.n_blocks, self.blk_size, self.blk_size, device=device, dtype=torch.float32),
            requires_grad=False,
        )
        self.register_buffer("population_weight", None, persistent=False)
        self.cand_idx: torch.Tensor | None = None

    def forward_delta(
        self,
        x: torch.Tensor,
        V_r: torch.Tensor,
        U_sigma_r: torch.Tensor,
        late: torch.Tensor,
        guided: bool,
    ) -> torch.Tensor:
        weights = self.population_weight
        batch = x.shape[0]
        if self.time_bins == 1:
            if weights is None:
                m = self.weight[0, 0].unsqueeze(0).expand(batch, -1, -1, -1)
            elif self.cand_idx is not None:
                idx = torch.cat((self.cand_idx, self.cand_idx), dim=0) if guided else self.cand_idx
                m = weights[idx, 0, 0]
            else:
                w0 = weights[:, 0, 0]
                m = torch.cat((w0, w0), dim=0) if guided else w0
        else:
            if weights is None:
                m = self.weight[0, late]
            elif self.cand_idx is not None:
                idx = torch.cat((self.cand_idx, self.cand_idx), dim=0) if guided else self.cand_idx
                m = weights[idx, 0, late]
            else:
                count = weights.shape[0]
                rows = torch.arange(count, device=late.device).repeat(2) if guided else torch.arange(count, device=late.device)
                m = weights[rows, 0, late]
        h = torch.matmul(x.to(V_r.dtype), V_r)
        hb = h.view(*h.shape[:-1], self.n_blocks, self.blk_size)
        mb = m.to(h.dtype)
        if hb.ndim == 3:
            hm = torch.einsum("bni,bnij->bnj", hb, mb).reshape(h.shape)
        else:
            hm = torch.einsum("blni,bnij->blnj", hb, mb).reshape(h.shape)
        return torch.matmul(hm, U_sigma_r)


class FastSVF(nn.Module):
    """Scale and mix pretrained singular modes on the selected guidance branches."""

    def __init__(self, rank: int, device: torch.device, *, mix_rank: int = 0, cond_only: bool = False, uncond_scale: float = 1.0):
        super().__init__()
        self.rank = int(rank)
        self.mix_rank = min(int(mix_rank), self.rank)
        self.cond_only = bool(cond_only) or (float(uncond_scale) <= 0.0)
        self.uncond_scale = 0.0 if self.cond_only else float(uncond_scale)
        self.weight = nn.Parameter(torch.zeros(self.rank, device=device, dtype=torch.float32), requires_grad=False)
        self.register_buffer("population_weight", None, persistent=False)
        self.cand_idx: torch.Tensor | None = None
        self.mix = FastSVFMix(self.mix_rank, device) if self.mix_rank > 0 else None

    def forward_delta(
        self,
        x: torch.Tensor,
        V_r: torch.Tensor,
        U_sigma_r: torch.Tensor,
        late: torch.Tensor,
        guided: bool,
    ) -> torch.Tensor:
        weights = self.population_weight
        batch = x.shape[0]
        calc_dtype = torch.bfloat16 if x.dtype == torch.float16 else x.dtype
        V_c = V_r if V_r.dtype == calc_dtype else V_r.to(calc_dtype)
        Us_c = U_sigma_r if U_sigma_r.dtype == calc_dtype else U_sigma_r.to(calc_dtype)

        if self.cond_only and guided:
            half = batch // 2
            x_in = x[half:]
            if weights is None:
                s = self.weight.unsqueeze(0).expand(half, -1)
            elif self.cand_idx is not None:
                s = weights[self.cand_idx]
            else:
                s = weights
            h = torch.matmul(x_in.to(calc_dtype), V_c)
            s_view = s.to(calc_dtype) if h.ndim == 2 else s[:, None, :].to(calc_dtype)
            h_mod = h * s_view
            if self.mix is not None:
                m = self.mix.select_matrix(half, False).to(calc_dtype)
                k = self.mix_rank
                hk = h[..., :k]
                rot = torch.bmm(hk.unsqueeze(1), m).squeeze(1) if hk.ndim == 2 else torch.bmm(hk, m)
                h_mod = torch.cat((h_mod[..., :k] + rot, h_mod[..., k:]), dim=-1)
            delta_c = torch.matmul(h_mod, Us_c).to(x.dtype)
            return torch.cat((torch.zeros_like(delta_c), delta_c), dim=0)

        if weights is None:
            s = self.weight.unsqueeze(0).expand(batch, -1)
        elif self.cand_idx is not None:
            idx = torch.cat((self.cand_idx, self.cand_idx), dim=0) if guided else self.cand_idx
            s = weights[idx]
        else:
            s = torch.cat((weights, weights), dim=0) if guided else weights
        h = torch.matmul(x.to(calc_dtype), V_c)
        s_view = s.to(calc_dtype) if h.ndim == 2 else s[:, None, :].to(calc_dtype)
        h_mod = h * s_view
        if self.mix is not None:
            m = self.mix.select_matrix(batch, guided).to(calc_dtype)
            k = self.mix_rank
            hk = h[..., :k]
            rot = torch.bmm(hk.unsqueeze(1), m).squeeze(1) if hk.ndim == 2 else torch.bmm(hk, m)
            h_mod = torch.cat((h_mod[..., :k] + rot, h_mod[..., k:]), dim=-1)
        delta = torch.matmul(h_mod, Us_c).to(x.dtype)
        if guided and self.uncond_scale < 1.0:
            half = batch // 2
            delta = torch.cat((delta[:half] * self.uncond_scale, delta[half:]), dim=0)
        return delta


def bin_cutoffs(time_bins: int, time_cutoff: float) -> tuple[float, ...]:
    """Return upper sigma bound at which each time bin index becomes active.

    Index 0 is early (active up to 1.0); later indices activate below their cutoff.
    """
    if time_bins == 1:
        return (1.01,)
    if time_bins == 2:
        return (1.01, float(time_cutoff))
    if time_bins == 4:
        b3 = float(time_cutoff) if float(time_cutoff) < 0.70 else 0.45
        return (1.01, 0.88, 0.75, b3)
    raise ValueError(f"Unsupported time_bins={time_bins}; expected 1, 2, or 4")


class SD3Steering:

    def __init__(
        self,
        backend,
        device: torch.device,
        *,
        time_cutoff: float = 0.75,
        time_bins: int = 1,
        svf_rank: int = 0,
        svf_targets: tuple[str, ...] = (),
        svf_mix_rank: int = 0,
        svf_blk_size: int = 0,
        svf_cond_only: bool = False,
        svf_uncond_scale: float = 1.0,
        clean_tail_taper: tuple[float, float] | None = None,
        init_center_path: Path | None = None,
    ):
        self.transformer = backend.pipe.transformer
        self.device = device
        self.time_cutoff = float(time_cutoff)
        self.time_bins = int(time_bins)
        self.svf_rank = int(svf_rank)
        self.svf_targets = tuple(t.strip() for t in svf_targets if t.strip())
        self.svf_mix_rank = int(svf_mix_rank)
        self.svf_blk_size = int(svf_blk_size)
        self.svf_cond_only = bool(svf_cond_only) or (float(svf_uncond_scale) <= 0.0)
        self.svf_uncond_scale = 0.0 if self.svf_cond_only else float(svf_uncond_scale)
        self.clean_tail_taper = tuple(float(x) for x in clean_tail_taper) if clean_tail_taper is not None else None
        self.tail_scale: torch.Tensor | None = None
        self.late: torch.Tensor | None = None
        self.guided = False
        self.cand_idx: torch.Tensor | None = None
        self._modules: list[nn.Module] = []
        self.parameters: list[tuple[str, nn.Parameter]] = []
        self._svf_V: dict[str, torch.Tensor] = {}
        self._svf_Us: dict[str, torch.Tensor] = {}

        self.transformer.register_forward_pre_hook(self.select_bins, with_kwargs=True)
        if self.svf_rank <= 0 or not self.svf_targets:
            raise ValueError("Specify a positive SVF rank and at least one target")
        self._mount_svf()

        if init_center_path is not None:
            center = torch.load(init_center_path, map_location="cpu", weights_only=True)["center"]
            load_adapter(self, center, allow_partial=True)

    def set_cand_idx(self, cand_idx: torch.Tensor | None):
        self.cand_idx = cand_idx
        for m in self._modules:
            m.cand_idx = cand_idx

    def _mount_svf(self) -> None:
        device = self.device
        svf_blk_size = self.svf_blk_size
        svf_mix_rank = self.svf_mix_rank
        resolved = resolve_targets(self.transformer, self.svf_targets, self.svf_rank)
        with torch.no_grad():
            for full, mod, rank in resolved:
                r_eff = min(rank, *mod.weight.shape)
                V_r, U_sigma_r = spectral_basis(mod.weight, r_eff, mod.weight.dtype)
                self._svf_V[full] = V_r
                self._svf_Us[full] = U_sigma_r
                if svf_blk_size > 0:
                    svf_mod = FastSVFBlock(r_eff, svf_blk_size, device, time_bins=self.time_bins)
                else:
                    svf_mod = FastSVF(
                        r_eff, device, mix_rank=svf_mix_rank,
                        cond_only=self.svf_cond_only, uncond_scale=self.svf_uncond_scale,
                    )
                mod.add_module("svf_scale", svf_mod)
                self._modules.append(svf_mod)
                self.parameters.append((f"{full}.svf_scale.weight", svf_mod.weight))
                if getattr(svf_mod, "mix", None) is not None:
                    self._modules.append(svf_mod.mix)
                    self.parameters.append((f"{full}.svf_scale.mix.weight", svf_mod.mix.weight))
                mod.register_forward_hook(self._make_svf_hook(full))

    def _make_svf_hook(self, full_name: str):
        V_r = self._svf_V[full_name]
        U_sigma_r = self._svf_Us[full_name]

        def fn(mod, args, output):
            x = args[0]
            B = output.shape[0]
            svf_mod = mod.svf_scale
            pop_w = svf_mod.population_weight
            guided = self.guided or (pop_w is not None and self.cand_idx is None and B == 2 * pop_w.shape[0])
            late = self.late if self.late.shape[0] == B else self.late.expand(B)
            delta = svf_mod.forward_delta(x, V_r, U_sigma_r, late, guided).to(output.dtype)
            if self.tail_scale is not None:
                ts = self.tail_scale if self.tail_scale.shape[0] == B else self.tail_scale.expand(B)
                ts_view = ts[:, None] if delta.ndim == 2 else ts[:, None, None]
                delta = delta * ts_view.to(delta.dtype)
            return output + delta

        return fn

    def select_bins(self, module, args, kwargs):
        """Pure-tensor timestep binning without `.item()` to avoid torch.compile graph breaks."""
        t = kwargs["timestep"].float()
        t = torch.where(t > 2.0, t * 0.001, t)
        if self.time_bins == 1:
            self.late = torch.zeros_like(t, dtype=torch.long)
        elif self.time_bins == 4:
            b3_cut = self.time_cutoff if self.time_cutoff < 0.70 else 0.45
            b = torch.zeros_like(t, dtype=torch.long)
            b = torch.where(t < 0.88, torch.ones_like(b), b)
            b = torch.where(t < 0.75, torch.full_like(b, 2), b)
            b = torch.where(t < b3_cut, torch.full_like(b, 3), b)
            self.late = b
        else:
            self.late = (t < self.time_cutoff).long()
        if self.clean_tail_taper is not None:
            t_lo, t_hi = self.clean_tail_taper
            span = max(t_hi - t_lo, 1e-5)
            u = ((t - t_lo) / span).clamp(0.0, 1.0)
            self.tail_scale = 0.5 * (1.0 - torch.cos(torch.pi * u))
        else:
            self.tail_scale = None
