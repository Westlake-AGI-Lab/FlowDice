"""Shared FlowDice training, step scheduling and worker synchronization."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist

from flowdice.es_engines import StepProposal, estimate_step_update, seed_for


def read_prompts(path):
    prompts = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not prompts or len(set(prompts)) != len(prompts):
        raise ValueError(f"Empty or duplicate prompts: {path}")
    return prompts


def setup_distributed() -> tuple[int, int, int, torch.device]:
    import datetime as _dt
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    if world_env > 1:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", timeout=_dt.timedelta(seconds=7200))
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank % max(torch.cuda.device_count(), 1))))
    else:
        rank, world, local_rank = 0, 1, 0
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return rank, world, local_rank, device


def is_dist_active() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def barrier_if_dist() -> None:
    if is_dist_active():
        dist.barrier()


def stop_requested(args, device, primary):
    stop = primary and ((args.output / "stop").exists() or (args.stop_file is not None and args.stop_file.exists()))
    if is_dist_active():
        flag = torch.tensor(int(stop), device=device)
        dist.broadcast(flag, src=0)
        stop = bool(flag.item())
    return stop


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    with tmp.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def log_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(record) + "\n")
        fp.flush()


def clone_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().float().cpu().clone() for k, v in state.items()}


@torch.no_grad()
def apply_center_dict(space, state: dict[str, torch.Tensor]) -> None:
    for name, param in space.params:
        param.copy_(state[name].to(device=param.device, dtype=param.dtype))


def build_step_columns(
    train_prompts: list[str],
    *,
    seed: int,
    step: int,
    prompts_per_step: int,
    n_panels: int,
    seed_prefix: str = "",
) -> list[tuple[str, int]]:
    rng = random.Random(seed_for(seed, f"{seed_prefix}step-prompts", step))
    chosen = rng.sample(train_prompts, min(prompts_per_step, len(train_prompts)))
    cols = []
    for pi, pr in enumerate(chosen):
        for pan in range(n_panels):
            cols.append((pr, seed_for(seed, f"{seed_prefix}step-lat", step, pi, pan)))
    return cols


def plan_rank_work(
    *,
    n_cols: int,
    n_cands: int,
    rank: int,
    world: int,
    prefix_cutoff: float | None,
) -> tuple[list[tuple[int, int]], list[int], bool]:
    if prefix_cutoff is not None and n_cols % world == 0:
        my_cols = list(range(rank, n_cols, world))
        my_cands = list(range(n_cands))
        tasks = [(col, c) for col in my_cols for c in my_cands]
        return tasks, my_cands, True
    if prefix_cutoff is not None and n_cols < world and world % n_cols == 0:
        groups_per_col = world // n_cols
        col = rank // groups_per_col
        grp = rank % groups_per_col
        c_start = (grp * n_cands) // groups_per_col
        c_end = ((grp + 1) * n_cands) // groups_per_col
        my_cands = list(range(c_start, c_end))
        tasks = [(col, c) for c in my_cands]
        return tasks, my_cands, bool(my_cands)

    my_tasks = [divmod(i, n_cands) for i in range(rank, n_cols * n_cands, world)]
    return my_tasks, list(range(n_cands)), False


def save_center_checkpoint(path, *, step, space, steering, center_override=None):
    meta = {
        "time_bins": steering.time_bins,
        "svf_rank": steering.svf_rank,
        "svf_targets": list(steering.svf_targets),
        "svf_mix_rank": steering.svf_mix_rank,
        "svf_blk_size": steering.svf_blk_size,
        "clean_tail_taper": steering.clean_tail_taper,
    }
    if hasattr(steering, "time_cutoff"):
        meta.update(
            time_cutoff=steering.time_cutoff,
            svf_cond_only=steering.svf_cond_only,
            svf_uncond_scale=steering.svf_uncond_scale,
            model_dtype=str(steering.transformer.dtype).removeprefix("torch."),
        )
    payload = {
        "step": step,
        "center": space.center if center_override is None else center_override,
        "scales": space.scales,
        "meta": meta,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def latent_hf_std(z: torch.Tensor) -> torch.Tensor:
    z4 = z.float().unsqueeze(0) if z.ndim == 3 else z.float()
    hf = z4 - torch.nn.functional.avg_pool2d(z4, kernel_size=3, stride=1, padding=1)
    out = hf.flatten(1).std(dim=1).clamp_min(1e-6)
    return out[0] if z.ndim == 3 else out


def hf_ratio_penalty_tensor(
    hf_ratio: torch.Tensor,
    ref_hf_beta: float,
    ref_hf_floor: float = 0.0,
    ref_hf_ceil: float = 0.0,
) -> torch.Tensor:
    if ref_hf_beta <= 0.0:
        return torch.zeros_like(hf_ratio)
    r = hf_ratio.clamp_min(1e-4)
    if ref_hf_floor > 0.0 or ref_hf_ceil > 0.0:
        pen = torch.zeros_like(r)
        if ref_hf_floor > 0.0:
            err_lo = torch.clamp(math.log(ref_hf_floor) - torch.log(r), min=0.0)
            pen = pen + err_lo * err_lo
        if ref_hf_ceil > 0.0:
            err_hi = torch.clamp(torch.log(r) - math.log(ref_hf_ceil), min=0.0)
            pen = pen + err_hi * err_hi
        return float(ref_hf_beta) * pen
    log_r = torch.log(r)
    return float(ref_hf_beta) * (log_r * log_r)


def hf_ratio_penalty_scalar(
    hf_ratio: float,
    ref_hf_beta: float,
    ref_hf_floor: float = 0.0,
    ref_hf_ceil: float = 0.0,
) -> float:
    if ref_hf_beta <= 0.0:
        return 0.0
    lr = math.log(max(hf_ratio, 1e-4))
    if ref_hf_floor > 0.0 or ref_hf_ceil > 0.0:
        pen = 0.0
        if ref_hf_floor > 0.0:
            err_lo = max(0.0, math.log(ref_hf_floor) - lr)
            pen += err_lo * err_lo
        if ref_hf_ceil > 0.0:
            err_hi = max(0.0, lr - math.log(ref_hf_ceil))
            pen += err_hi * err_hi
        return float(ref_hf_beta) * pen
    return float(ref_hf_beta) * (lr * lr)


def mse_penalty_tensor(mse: torch.Tensor, ref_kl_beta: float, ref_mse_ceil: float = 0.0) -> torch.Tensor:
    if ref_kl_beta <= 0.0:
        return torch.zeros_like(mse)
    if ref_mse_ceil > 0.0:
        over = torch.clamp(mse - float(ref_mse_ceil), min=0.0)
        return float(ref_kl_beta) * (over * over)
    return float(ref_kl_beta) * mse


def mse_penalty_scalar(mse: float, ref_kl_beta: float, ref_mse_ceil: float = 0.0) -> float:
    if ref_kl_beta <= 0.0:
        return 0.0
    if ref_mse_ceil > 0.0:
        over = max(0.0, float(mse) - float(ref_mse_ceil))
        return float(ref_kl_beta) * (over * over)
    return float(ref_kl_beta) * float(mse)


def pixel_tv(images: torch.Tensor) -> torch.Tensor:
    """Per-image total variation across adjacent pixels in an NCHW batch."""
    x = images.float()
    horizontal = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean(dim=(1, 2, 3))
    vertical = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean(dim=(1, 2, 3))
    return horizontal + vertical


def tv_penalty_tensor(tv_ratio: torch.Tensor, beta: float, ceil: float = 0.0) -> torch.Tensor:
    if beta <= 0.0 or ceil <= 0.0:
        return torch.zeros_like(tv_ratio)
    over = torch.clamp(torch.log(tv_ratio.clamp_min(1e-4)) - math.log(float(ceil)), min=0.0)
    return float(beta) * (over * over)


def tv_penalty_scalar(tv_ratio: float, beta: float, ceil: float = 0.0) -> float:
    if beta <= 0.0 or ceil <= 0.0:
        return 0.0
    over = max(0.0, math.log(max(float(tv_ratio), 1e-4)) - math.log(float(ceil)))
    return float(beta) * (over * over)


@torch.no_grad()
def jacobian_scales(parameters, probe, seed, direction_key):
    """Scale each spectral tensor by its inverse velocity sensitivity."""
    scales = {}
    eps = 0.05
    for index, (name, parameter) in enumerate(parameters):
        base = parameter.detach().float().clone()
        drifts = []
        for rep in range(2):
            generator = torch.Generator(device=parameter.device).manual_seed(seed_for(seed, direction_key, index, rep))
            direction = torch.randn(parameter.shape, generator=generator, device=parameter.device, dtype=torch.float32)
            direction = direction / direction.square().mean().sqrt().clamp_min(1e-8)
            parameter.copy_(base + eps * direction)
            drifts.append(probe.drift().mean())
        parameter.copy_(base)
        mean = torch.stack(drifts).mean()
        if is_dist_active():
            mean = mean / dist.get_world_size()
            dist.all_reduce(mean)
        sensitivity = math.sqrt(max(mean.item(), 1e-16)) / eps
        scales[name] = 1.0 / max(sensitivity, 1e-6)
    return scales


def _momentum_proposal(proposal, momentum, beta):
    if beta <= 0 or proposal.normalized_rms <= 1e-12:
        return proposal
    space = proposal.space
    mixed = {}
    for name, delta in proposal.deltas.items():
        buffer = space._slice_view(momentum[name], name)
        direction = space._slice_view(delta, name) / proposal.normalized_rms
        buffer.mul_(beta).add_(direction, alpha=1.0 - beta)
        mixed[name] = torch.zeros_like(delta)
        space._slice_view(mixed[name], name).copy_(buffer)
    return StepProposal.from_deltas(space, mixed)


def _try_update(proposal, probe, length, mean_limit, max_limit, max_growth):
    """Increase a conservative first trial, then backtrack until both drift bounds hold."""
    with proposal:
        for attempt in range(7):
            proposal.set_trial(length)
            drift = probe.drift()
            mean, peak = drift.mean(), drift.max()
            if is_dist_active():
                mean = mean / dist.get_world_size()
                dist.all_reduce(mean)
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            mean, peak = mean.item(), peak.item()
            if attempt == 0 and max_growth > 1.0:
                growth = min(
                    max_growth,
                    math.sqrt(0.5 * mean_limit / max(mean, 1e-12)),
                    math.sqrt(0.5 * max_limit / max(peak, 1e-12)),
                )
                if growth > 1.0:
                    length *= growth
                    continue
            if mean <= mean_limit and peak <= max_limit:
                proposal.commit(length)
                return length * proposal.normalized_rms, mean, peak
            length *= 0.5
    return 0.0, mean, peak


@torch.no_grad()
def optimizer_step(
    args, space, state, probe, directions, scores, *,
    sigma, penalty, ema, momentum, update_scale, budget_scale,
):
    """Estimate a paired update and constrain it using the cached velocity probe."""
    coeffs, diag = estimate_step_update(
        scores,
        sigma=sigma,
        reward_floor=args.reward_floor,
        hps_weight=args.hps_weight,
        pick_weight=args.pick_weight,
        clip_weight=args.clip_weight,
        comp_floor=args.comp_floor,
        eb_min_weight=args.eb_min_weight,
        clip_pcgrad=args.clip_pcgrad,
        eb_cos_override=tuple(ema),
        cand_penalty=penalty,
    )
    if not diag["nonfinite_candidates"]:
        beta = min(max(args.eb_ema_beta, 0.0), 0.999)
        for i, key in enumerate(("split_half_hps_cosine", "split_half_pick_cosine", "split_half_clip_cosine")):
            value = diag[key]
            if math.isfinite(value):
                ema[i] = beta * ema[i] + (1.0 - beta) * value
    diag.update(eb_ema_cos_h=ema[0], eb_ema_cos_p=ema[1], eb_ema_cos_c=ema[2])

    proposal = _momentum_proposal(StepProposal(space, directions, coeffs), momentum, args.momentum_beta)
    agreement = diag["split_half_direction_cosine"]
    if proposal.normalized_rms <= 1e-12 or (
        args.snr_skip_threshold is not None and agreement < args.snr_skip_threshold
    ):
        return 0.0, 0.0, 0.0, diag

    length = state["update_rms"] * update_scale * budget_scale / proposal.normalized_rms
    max_growth = args.max_update_growth
    if args.snr_step_gate and agreement < 0.0:
        length *= 0.35
        max_growth = 1.0
    accepted, mean, peak = _try_update(
        proposal, probe, length,
        state["velocity_mean_budget"] * budget_scale,
        state["velocity_max_budget"] * budget_scale,
        max_growth,
    )
    if accepted > 0 and args.weight_decay > 0:
        decay = max(0.0, 1.0 - args.weight_decay)
        for name, _ in space.active_params:
            space._slice_view(space.center[name], name).mul_(decay)
        space.restore(active_only=True)
    return accepted, mean, peak, diag


def update_schedule(state, args, step):
    """Anneal perturbations and drift limits at the end of each local update block."""
    if args.cosine_min_scale is None:
        return
    progress = step / args.max_steps
    scale = args.cosine_min_scale + (1 - args.cosine_min_scale) * (1 + math.cos(math.pi * progress)) / 2
    state["sigma"] = max(args.min_sigma, args.sigma * scale)
    state["update_rms"] = max(args.min_update_rms, args.update_rms * scale)
    state["velocity_mean_budget"] = max(args.min_drift_budget, args.velocity_mean_budget * scale)
    state["velocity_max_budget"] = 4.0 * state["velocity_mean_budget"]


def _average_workers(directory, center, args, device, primary):
    if primary:
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / f".rank-{args.sync_rank}.{os.getpid()}.tmp"
        torch.save({"center": center}, tmp)
        os.replace(tmp, directory / f"rank-{args.sync_rank}.pt")
        paths = [directory / f"rank-{rank}.pt" for rank in range(args.sync_world)]
        while not all(path.is_file() for path in paths):
            time.sleep(1)
        centers = [torch.load(path, map_location="cpu", weights_only=True)["center"] for path in paths]
        average = {key: sum(c[key] for c in centers) / len(centers) for key in center}
    else:
        average = {key: torch.empty_like(value) for key, value in center.items()}
    if is_dist_active():
        for key, value in average.items():
            tensor = value.to(device)
            dist.broadcast(tensor, src=0)
            average[key] = tensor.cpu()
    return average


def synchronize(args, step, space, previous, momentum, state, line_search, device, primary, stop):
    """Line search from the previous center toward the current worker average."""
    multi = args.sync_world > 1
    if multi:
        directory = args.sync_dir / f"step-{step:06d}"
        target = _average_workers(directory, space.center, args, device, primary)
        decision_path = directory / "decision.json"
    else:
        target = space.center

    search = not multi or args.sync_line_search
    if not multi or args.sync_rank == 0:
        alpha, scores, details = line_search(previous, target, step) if search else (1.0, {}, {})
        decision = {
            "step": step,
            "chosen_alpha": alpha,
            "alpha_scores": scores,
            "alpha_details": details,
            "stop_after": stop,
        }
        if multi and primary:
            atomic_write_json(decision_path, decision)
    else:
        while not decision_path.is_file():
            time.sleep(1)
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        alpha = decision["chosen_alpha"]

    for key, value in space.center.items():
        value.copy_(previous[key] + alpha * (target[key] - previous[key]))
    space.restore()
    if search and alpha <= 0.05:
        for value in momentum.values():
            value.zero_()
    if primary:
        log_jsonl(args.output / ("sync.jsonl" if multi else "lookahead.jsonl"), {**decision, **state})
    return decision["stop_after"]


def validate_schedule(parser, args):
    if args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.cosine_min_scale is not None and not 0 <= args.cosine_min_scale <= 1:
        parser.error("--cosine-min-scale must be between 0 and 1")
    if min(args.prompts_per_step, args.n_panels, args.directions, args.rollout_batch_size, args.reward_batch_size) <= 0:
        parser.error("Prompt count, panels, directions and batch sizes must be positive")
    try:
        args.ls_alphas = [float(value) for value in args.ls_alphas.split(",") if value.strip()]
    except ValueError:
        parser.error("--ls-alphas must be a comma-separated list of numbers")
    if not args.ls_alphas or not all(math.isfinite(value) for value in args.ls_alphas):
        parser.error("--ls-alphas must contain finite values")
    if args.ls_prompts <= 0:
        parser.error("--ls-prompts must be positive")
    if not 0 <= args.sync_rank < args.sync_world:
        parser.error("--sync-rank must be in [0, --sync-world)")
    if args.sync_world > 1 and (args.sync_dir is None or args.sync_every <= 0):
        parser.error("Multiple workers require --sync-dir and a positive --sync-every")
    if args.svf_rank <= 0 or not args.svf_targets.strip():
        parser.error("Specify a positive --svf-rank and nonempty --svf-targets")
    return args
