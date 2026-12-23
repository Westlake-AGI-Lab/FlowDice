"""Spectral adapters for the four-step model at unit guidance."""
from __future__ import annotations

from pathlib import Path
import torch
from torch import nn

from flowdice.steering_modules import resolve_targets, spectral_basis

FOUR_STEP_SIGMAS = (1.0, 0.9, 0.75, 0.5, 0.0)


def _select_binned_slice(
    weight: torch.Tensor,
    pop_weight: torch.Tensor | None,
    cand_idx: torch.Tensor | None,
    late: torch.Tensor,
) -> torch.Tensor:
    """Select `[B, *trailing]` slice from `weight[1, T, ...]` or `pop_weight[C, 1, T, ...]`."""
    if pop_weight is None:
        return weight[0, late]
    if cand_idx is not None:
        return pop_weight[cand_idx, 0, late]
    rows = torch.arange(pop_weight.shape[0], device=late.device)
    return pop_weight[rows, 0, late]


class FastCFG1SVFMix(nn.Module):
    """Top-k spectral rotation matrix M_k[1, time_bins, k, k] using standard `.weight`/`.population_weight`."""

    def __init__(self, mix_rank: int, device: torch.device, *, time_bins: int = 1):
        super().__init__()
        self.mix_rank = int(mix_rank)
        self.time_bins = int(time_bins)
        self.weight = nn.Parameter(
            torch.zeros(1, self.time_bins, self.mix_rank, self.mix_rank, device=device, dtype=torch.float32),
            requires_grad=False,
        )
        self.register_buffer("population_weight", None, persistent=False)
        self.cand_idx: torch.Tensor | None = None

    def select_matrix(self, late: torch.Tensor) -> torch.Tensor:
        return _select_binned_slice(self.weight, self.population_weight, self.cand_idx, late)


class FastCFG1SVFBlock(nn.Module):
    """Single-pass (CFG=1.0) Block-Diagonal Spectral Subspace module (Block-Diag SVFT):
    W(theta) = W + U_r diag(sigma_r) blockdiag(M_1, ..., M_{r/b}) V_r^T.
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
    ) -> torch.Tensor:
        m = _select_binned_slice(self.weight, self.population_weight, self.cand_idx, late)  # [B, nb, b, b]
        h = torch.matmul(x.to(V_r.dtype), V_r)
        hb = h.view(*h.shape[:-1], self.n_blocks, self.blk_size)
        mb = m.to(h.dtype)
        if hb.ndim == 3:
            hm = torch.einsum("bni,bnij->bnj", hb, mb).reshape(h.shape)
        else:
            hm = torch.einsum("blni,bnij->blnj", hb, mb).reshape(h.shape)
        return torch.matmul(hm, U_sigma_r)


class FastCFG1SVF(nn.Module):
    """Scale singular modes and mix the leading modes within each time bin."""

    def __init__(self, rank: int, device: torch.device, *, time_bins: int = 1, mix_rank: int = 0):
        super().__init__()
        self.rank = int(rank)
        self.mix_rank = min(int(mix_rank), self.rank)
        self.time_bins = int(time_bins)
        self.weight = nn.Parameter(
            torch.zeros(1, self.time_bins, self.rank, device=device, dtype=torch.float32),
            requires_grad=False,
        )
        self.register_buffer("population_weight", None, persistent=False)
        self.cand_idx: torch.Tensor | None = None
        self.mix = FastCFG1SVFMix(self.mix_rank, device, time_bins=self.time_bins) if self.mix_rank > 0 else None

    def forward_delta(
        self,
        x: torch.Tensor,
        V_r: torch.Tensor,
        U_sigma_r: torch.Tensor,
        late: torch.Tensor,
    ) -> torch.Tensor:
        s = _select_binned_slice(self.weight, self.population_weight, self.cand_idx, late)
        h = torch.matmul(x.to(V_r.dtype), V_r)
        s_view = s.to(h.dtype) if h.ndim == 2 else s[:, None, :].to(h.dtype)
        h_mod = h * s_view
        if self.mix is not None:
            m = self.mix.select_matrix(late).to(h.dtype)
            k = self.mix_rank
            hk = h[..., :k]
            if hk.ndim == 2:
                rot = torch.bmm(hk.unsqueeze(1), m).squeeze(1)
            else:
                rot = torch.bmm(hk, m)
            h_mod = torch.cat((h_mod[..., :k] + rot, h_mod[..., k:]), dim=-1)
        return torch.matmul(h_mod, U_sigma_r)


def fewstep_bin_cutoffs(time_bins: int) -> tuple[float, ...]:
    """Return upper sigma cutoffs mapping 4-step Euler `[1.0, 0.9, 0.75, 0.5]` to bins.

    For `time_bins == 4`, maps `1.0 -> 0`, `0.9 -> 1`, `0.75 -> 2`, `0.5 -> 3` 1-to-1.
    """
    if time_bins == 4:
        return (1.01, 0.95, 0.82, 0.62)
    if time_bins == 2:
        return (1.01, 0.82)
    if time_bins == 1:
        return (1.01,)
    raise ValueError(f"Unsupported time_bins={time_bins}; expected 1, 2, or 4")


class SD3FewStepSteering:
    def __init__(
        self,
        transformer: nn.Module,
        device: torch.device,
        *,
        time_bins: int = 1,
        svf_rank: int = 0,
        svf_targets: tuple[str, ...] = (),
        svf_mix_rank: int = 0,
        svf_blk_size: int = 0,
        autocast_dtype: torch.dtype = torch.bfloat16,
        init_center_path: Path | None = None,
        clean_tail_taper: tuple[float, float] | None = None,
        step_sigmas: tuple[float, ...] = FOUR_STEP_SIGMAS,
    ):
        self.transformer = transformer
        self.device = device
        self.time_bins = int(time_bins)
        self.cutoffs = fewstep_bin_cutoffs(self.time_bins)
        self.svf_rank = int(svf_rank)
        self.svf_targets = tuple(t.strip() for t in svf_targets if t.strip())
        self.svf_mix_rank = int(svf_mix_rank)
        self.svf_blk_size = int(svf_blk_size)
        self.clean_tail_taper = (
            (float(clean_tail_taper[0]), float(clean_tail_taper[1]))
            if clean_tail_taper is not None
            else None
        )
        self._step_sigmas = torch.tensor(step_sigmas[:-1], device=device, dtype=torch.float32)
        self._step_mids = torch.tensor(
            [0.5 * (step_sigmas[i] + step_sigmas[i + 1]) for i in range(len(step_sigmas) - 1)],
            device=device,
            dtype=torch.float32,
        )

        self.late: torch.Tensor | None = None
        self.tail_scale: torch.Tensor | None = None
        self.cand_idx: torch.Tensor | None = None
        self._modules: list[nn.Module] = []
        self.parameters: list[tuple[str, nn.Parameter]] = []
        self._svf_V: dict[str, torch.Tensor] = {}
        self._svf_Us: dict[str, torch.Tensor] = {}

        self.transformer.register_forward_pre_hook(self.select_bins, with_kwargs=True)
        if self.svf_rank <= 0 or not self.svf_targets:
            raise ValueError("Specify a positive SVF rank and at least one target")
        self._mount_svf(autocast_dtype)

        if init_center_path is not None:
            self.load_center_compatible(init_center_path, strict_existing=False)

    def load_center_compatible(self, checkpoint_path: Path, *, strict_existing: bool = False) -> int:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["center"]
        loaded = 0
        with torch.no_grad():
            for name, param in self.parameters:
                if name not in saved:
                    if strict_existing:
                        raise ValueError(f"Missing parameter {name} in {checkpoint_path}")
                    continue
                val = saved[name].float()
                if val.ndim == 3 and val.shape[0] == 2 and param.shape[0] == 1:
                    val = val[1:2]
                if val.shape == param.shape:
                    param.copy_(val.to(device=param.device, dtype=param.dtype))
                    loaded += 1
                elif param.ndim == 3 and val.ndim == 3 and param.shape[0] == val.shape[0] and param.shape[2] == val.shape[2]:
                    if val.shape[1] == 1 and param.shape[1] > 1:
                        param.copy_(val.expand_as(param).to(device=param.device, dtype=param.dtype))
                        loaded += 1
                    elif val.shape[1] == 2 and param.shape[1] == 4:
                        param[:, 0, :].copy_(val[:, 0, :].to(param.device))
                        param[:, 1, :].copy_(val[:, 0, :].to(param.device))
                        param[:, 2, :].copy_(val[:, 1, :].to(param.device))
                        param[:, 3, :].copy_(val[:, 1, :].to(param.device))
                        loaded += 1
                elif param.ndim == 4 and val.ndim == 4 and param.shape[0] == val.shape[0] and param.shape[2:] == val.shape[2:]:
                    if val.shape[1] == 1 and param.shape[1] > 1:
                        param.copy_(val.expand_as(param).to(device=param.device, dtype=param.dtype))
                        loaded += 1
                elif param.ndim == 4 and val.ndim == 4 and param.shape[0] == val.shape[0] and val.shape[2] <= param.shape[2] and val.shape[3] <= param.shape[3]:
                    # Preserve the learned submatrix when expanding the mixing rank.
                    v_exp = val.expand(param.shape[0], param.shape[1], val.shape[2], val.shape[3]) if val.shape[1] == 1 else val
                    if v_exp.shape[1] == param.shape[1]:
                        param.zero_()
                        param[:, :, : val.shape[2], : val.shape[3]].copy_(v_exp.to(device=param.device, dtype=param.dtype))
                        loaded += 1
                elif param.ndim == 5 and val.ndim == 3 and param.shape[0] == val.shape[0] and param.shape[2] * param.shape[3] == val.shape[2] and param.shape[3] == param.shape[4]:
                    # Transfer diagonal scales into a block-diagonal adapter.
                    nb, bsz = param.shape[2], param.shape[3]
                    v_exp = val.expand(param.shape[0], param.shape[1], val.shape[2]) if val.shape[1] == 1 else val
                    if v_exp.shape[1] == param.shape[1]:
                        param.zero_()
                        diag_vals = v_exp.view(param.shape[0], param.shape[1], nb, bsz).to(device=param.device, dtype=param.dtype)
                        idx = torch.arange(bsz, device=param.device)
                        param[:, :, :, idx, idx] = diag_vals
                        loaded += 1
                elif param.ndim == 5 and val.ndim == 5 and param.shape[0] == val.shape[0] and param.shape[2:] == val.shape[2:]:
                    if val.shape[1] == 1 and param.shape[1] > 1:
                        param.copy_(val.expand_as(param).to(device=param.device, dtype=param.dtype))
                        loaded += 1
        if not loaded:
            raise ValueError("Checkpoint has no compatible FlowDice spectral tensors")
        return loaded

    def set_cand_idx(self, cand_idx: torch.Tensor | None) -> None:
        self.cand_idx = cand_idx
        for m in self._modules:
            m.cand_idx = cand_idx

    def clear_population_weights(self) -> None:
        for m in self._modules:
            m.population_weight = None
        self.set_cand_idx(None)

    def _mount_svf(self, autocast_dtype: torch.dtype) -> None:
        svf_blk_size = self.svf_blk_size
        svf_mix_rank = self.svf_mix_rank
        target_mods = resolve_targets(self.transformer, self.svf_targets, self.svf_rank)
        target_dtype = autocast_dtype if self.device.type == "cuda" else torch.float32
        with torch.no_grad():
            for full, mod, rank in target_mods:
                w_f = mod.weight.detach().float()
                r_eff = min(rank, *w_f.shape)
                if svf_blk_size > 1:
                    r_eff = (r_eff // svf_blk_size) * svf_blk_size
                V_r, U_sigma_r = spectral_basis(w_f, r_eff, target_dtype)
                self._svf_V[full] = V_r
                self._svf_Us[full] = U_sigma_r
                if svf_blk_size > 1:
                    svf_mod = FastCFG1SVFBlock(r_eff, svf_blk_size, self.device, time_bins=self.time_bins)
                else:
                    svf_mod = FastCFG1SVF(r_eff, self.device, time_bins=self.time_bins, mix_rank=svf_mix_rank)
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
            late = self.late if self.late.shape[0] == B else self.late.expand(B)
            delta = mod.svf_scale.forward_delta(x, V_r, U_sigma_r, late).to(output.dtype)
            if self.tail_scale is not None:
                ts = self.tail_scale if self.tail_scale.shape[0] == B else self.tail_scale.expand(B)
                ts_view = ts[:, None] if delta.ndim == 2 else ts[:, None, None]
                delta = delta * ts_view.to(delta.dtype)
            return output + delta

        return fn

    def select_bins(self, module, args, kwargs):
        """Pure-tensor timestep binning and smooth Clean-Tail cosine gate without `.item()`."""
        t = kwargs["timestep"].float()
        t = torch.where(t > 2.0, t * 0.001, t)
        b = torch.zeros_like(t, dtype=torch.long)
        for bi in range(1, len(self.cutoffs)):
            b = torch.where(t < self.cutoffs[bi], torch.full_like(b, bi), b)
        self.late = b
        if self.clean_tail_taper is not None:
            t_lo, t_hi = self.clean_tail_taper
            span = max(t_hi - t_lo, 1e-5)
            idx = (t[:, None] - self._step_sigmas.to(t.device)[None, :]).abs().argmin(dim=-1)
            t_mid = self._step_mids.to(t.device)[idx]
            u = ((t_mid - t_lo) / span).clamp(0.0, 1.0)
            self.tail_scale = 0.5 * (1.0 - torch.cos(torch.pi * u))
        else:
            self.tail_scale = None
