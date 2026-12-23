"""FlowDice training for multi-step SD3.5-Medium."""
from __future__ import annotations

import argparse
from collections import deque
import math
import os

_local_rank = os.environ.get("LOCAL_RANK", "0")
os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/flowdice_ms_triton_r{_local_rank}")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/tmp/flowdice_ms_inductor_r{_local_rank}")

from pathlib import Path
import random
import sys

import torch
import torch.distributed as dist

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flowdice.training import (
    atomic_write_json,
    barrier_if_dist,
    build_step_columns,
    clone_state,
    is_dist_active,
    jacobian_scales,
    log_jsonl,
    optimizer_step,
    pixel_tv,
    tv_penalty_scalar,
    tv_penalty_tensor,
    plan_rank_work,
    update_schedule,
    latent_hf_std,
    hf_ratio_penalty_tensor,
    hf_ratio_penalty_scalar,
    mse_penalty_tensor,
    read_prompts,
    save_center_checkpoint,
    setup_distributed,
    stop_requested,
    synchronize,
    validate_schedule,
)
from flowdice.es_engines import (
    sample_directions,
    ParameterSpace,
    apply_population_directions,
    seed_for,
)
from flowdice.backend import SD3Backend
from flowdice.fast_reward import FastReward
from flowdice.line_search import run_line_search
from flowdice.rollout_engine import (
    LATENT_SHAPE,
    BatchedForwardDriftProbe,
    initial_latent,
    rollout_latents_to_01,
    rollout_with_prefix_sharing,
)
from flowdice.steering_modules import SD3Steering, bin_cutoffs


def compute_prefix_cutoff(
    space: ParameterSpace,
    *,
    time_bins: int,
    time_cutoff: float,
    enable_prefix_sharing: bool,
) -> float | None:
    """Return cutoff sigma if EVERY active parameter is partitioned across time bins and active_bin > 0."""
    if not enable_prefix_sharing or space.active_bin is None or space.active_bin <= 0:
        return None
    for name, _ in space.active_params:
        if not space.is_binned_param(name):
            return None
    return bin_cutoffs(time_bins, time_cutoff)[space.active_bin]


def build_cycle_schedule(
    space: ParameterSpace,
    steering: SD3Steering,
    *,
    block_cycle: int,
    time_bin_split: bool,
    stream_split: bool,
    n_blocks: int,
    active_bins: list[int] | None = None,
    block_start: int = 0,
    slice_weights: list[int] | None = None,
) -> list[tuple[int | None, list[str]]]:
    """Build ordered list of `(active_bin, active_param_names)` slices across training steps."""
    all_names = [n for n, _ in space.params]
    if block_cycle > 0:
        groups: list[list[str]] = []
        for start in range(max(0, int(block_start)), n_blocks, block_cycle):
            end = min(start + block_cycle, n_blocks)
            prefixes = tuple(f"transformer_blocks.{b}." for b in range(start, end))
            names = [n for n in all_names if n.startswith(prefixes)]
            if names:
                groups.append(names)
        global_names = [n for n in all_names if not n.startswith("transformer_blocks.")]
        if global_names:
            groups.append(global_names)
        if slice_weights:
            if len(slice_weights) != len(groups):
                raise ValueError(f"slice_weights len {len(slice_weights)} != n_groups {len(groups)}")
            max_w = max(int(w) for w in slice_weights)
            weighted_groups: list[list[str]] = []
            for pass_i in range(max_w):
                for g, w in zip(groups, slice_weights):
                    if int(w) > pass_i:
                        weighted_groups.append(g)
            groups = weighted_groups
    else:
        groups = [all_names]

    if time_bin_split:
        if active_bins:
            if any(b < 0 or b >= steering.time_bins for b in active_bins):
                raise ValueError(f"Invalid active_bins={active_bins} for time_bins={steering.time_bins}")
            bins: list[int | None] = list(active_bins)
        else:
            bins = list(range(steering.time_bins))
    else:
        bins = [None]

    def _split_streams(names: list[str]) -> list[list[str]]:
        if not stream_split:
            return [names]
        text_side = []
        img_side = []
        for n in names:
            if "add_q_proj" in n or "add_k_proj" in n or "add_v_proj" in n or "to_add_out" in n or ".ff_context." in n:
                text_side.append(n)
            else:
                img_side.append(n)
        out = [x for x in (img_side, text_side) if x]
        return out or [names]

    schedule: list[tuple[int | None, list[str]]] = []
    split_groups = [sg for g in groups for sg in _split_streams(g)]
    for sg in split_groups:
        for b in bins:
            schedule.append((b, sg))
    return schedule


@torch.no_grad()
def measure_jacobian_scales(
    backend,
    steering: SD3Steering,
    space_params: list[tuple[str, torch.nn.Parameter]],
    prompts: list[str],
    rank: int,
    device: torch.device,
    *,
    seed: int,
    rollout_steps: int = 10,
) -> dict[str, float]:
    """Pure-forward function-space Jacobian preconditioning across all parameter tensors."""
    sample = random.Random(seed_for(seed, "sd3-jac-prompts")).sample(prompts, min(8, len(prompts)))
    pr = sample[rank % len(sample)]
    if rollout_steps >= 8:
        probe_idx = (0, rollout_steps // 4, rollout_steps // 2, (3 * rollout_steps) // 4, rollout_steps - 1)
    else:
        probe_idx = (0, rollout_steps // 2, rollout_steps - 1)

    for m in steering._modules:
        m.population_weight = None
    steering.set_cand_idx(None)
    steering.guided = backend.cfg["guidance_scale"] > 1.0

    probe = BatchedForwardDriftProbe(backend, indices=probe_idx)
    with probe.capture():
        generator = torch.Generator(device="cpu").manual_seed(seed_for(seed, "sd3-jac-lat", rank))
        latent = torch.randn((1, *LATENT_SHAPE), generator=generator, dtype=backend.dtype)
        rollout_latents_to_01(
            backend, [pr], rollout_steps, backend.cfg["guidance_scale"], latent.to(device),
            steering=steering, cand_idx=None, decode=False,
        )
    probe.anchor()

    return jacobian_scales(space_params, probe, seed, "sd3-jac-dir")


def select_probe_indices(backend, cur_steps: int, space: ParameterSpace, time_bins: int, time_cutoff: float) -> tuple[int, ...]:
    if space.active_bin is None:
        return tuple(sorted({0, cur_steps // 2, max(0, cur_steps - 1)}))
    pipe = backend.pipe
    pipe.scheduler.set_timesteps(cur_steps, device=backend.device)
    sigmas = pipe.scheduler.sigmas.float()
    cutoffs = bin_cutoffs(time_bins, time_cutoff)
    b = space.active_bin
    hi = cutoffs[b]
    lo = cutoffs[b + 1] if (b + 1) < len(cutoffs) else -1.0
    matched = []
    for idx in range(len(sigmas) - 1):
        s_val = float(sigmas[idx].item())
        if lo <= s_val < hi:
            matched.append(idx)
    if not matched:
        return tuple(sorted({0, cur_steps // 2, max(0, cur_steps - 1)}))
    picks = sorted({matched[0], matched[len(matched) // 2], matched[-1]})
    return tuple(picks)


@torch.no_grad()
def warmup_compiled_transformer(
    compiled_tr,
    backend,
    steering: SD3Steering,
    space: ParameterSpace,
    *,
    n_dirs: int,
    cand_indices: list[int],
    batch_sizes: list[int],
    guided: bool,
    device: torch.device,
) -> None:
    """Warm up torch.compile graph once on synthetic zero perturbations before Step 1."""
    fake_dirs = {
        name: torch.zeros((n_dirs, *space._slice_view(space.center[name], name).shape), device=device, dtype=torch.float32)
        for name, _ in space.active_params
    }
    steering.guided = guided
    sample_emb = backend.embeds([backend.prompts[0]])
    pe_1 = sample_emb[0]
    ppe_1 = sample_emb[2]
    cand_t = torch.tensor(cand_indices, device=device, dtype=torch.long)
    with apply_population_directions(backend.pipe.transformer, space, fake_dirs, 0.0, cand_indices=None):
        for b in sorted(set(batch_sizes)):
            b = max(1, b)
            c_idx = cand_t[torch.arange(b, device=device, dtype=torch.long) % len(cand_indices)]
            steering.set_cand_idx(c_idx)
            mult = 2 if guided else 1
            z_in = torch.zeros((b * mult, *LATENT_SHAPE), device=device, dtype=backend.dtype)
            ts = torch.full((b * mult,), 500.0, device=device, dtype=torch.long)
            pe_b = pe_1.repeat(b * mult, 1, 1).contiguous()
            ppe_b = ppe_1.repeat(b * mult, 1).contiguous()
            with torch.autocast(device.type, dtype=backend.dtype, enabled=backend.dtype != torch.float32):
                _ = compiled_tr(
                    hidden_states=z_in,
                    timestep=ts,
                    encoder_hidden_states=pe_b,
                    pooled_projections=ppe_b,
                    return_dict=False,
                )[0]
    steering.set_cand_idx(None)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FlowDice Trainer for Multi-Step SD3.5-Medium")
    p.add_argument("--model", required=True)
    p.add_argument("--text-cache", required=True)
    p.add_argument("--reward-ckpts", required=True)
    p.add_argument("--train-prompts", required=True)
    p.add_argument("--output", type=Path, required=True)

    # Architecture
    p.add_argument("--time-bins", type=int, default=1, choices=[1, 2, 4])
    p.add_argument("--time-cutoff", type=float, default=0.75)
    p.add_argument("--clean-tail-taper", default="", help="Optional smooth cosine taper t_lo,t_hi zeroing steering below t_lo")
    p.add_argument("--svf-rank", type=int, default=256)
    p.add_argument("--svf-targets", required=True)
    p.add_argument("--svf-mix-rank", type=int, default=0)
    p.add_argument("--svf-blk-size", type=int, default=0)
    p.add_argument("--svf-cond-only", action="store_true")
    p.add_argument("--svf-uncond-scale", type=float, default=1.0)
    p.add_argument("--model-dtype", default="float16", choices=["float16", "bfloat16"])
    p.add_argument("--init-center", type=Path, default=None)
    p.add_argument("--scale-factor", type=float, default=1.0)

    # Parameter groups and rollout batches
    p.add_argument("--block-cycle", type=int, default=0, help="Number of transformer blocks updated per step (0 selects all blocks)")
    p.add_argument("--time-bin-split", action="store_true")
    p.add_argument("--active-bins", default="")
    p.add_argument("--stream-split", action="store_true")
    p.add_argument("--compile-transformer", action="store_true")
    p.add_argument("--no-prefix-sharing", action="store_true")
    p.add_argument("--no-auto-scale-k", action="store_true", help="Disable automatic sqrt(2/K) velocity scaling across K active parameter tensors")
    p.add_argument("--rollout-batch-size", type=int, default=32)
    p.add_argument("--reward-batch-size", type=int, default=32)

    # ES Optimizer
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--directions", type=int, default=16)
    p.add_argument("--prompts-per-step", type=int, default=4)
    p.add_argument("--n-panels", type=int, default=2)
    p.add_argument("--sigma", type=float, default=0.10)
    p.add_argument("--min-sigma", type=float, default=0.05)
    p.add_argument("--update-rms", type=float, default=0.025)
    p.add_argument("--min-update-rms", type=float, default=0.008)
    p.add_argument("--max-update-growth", type=float, default=1.5)
    p.add_argument("--velocity-mean-budget", type=float, default=0.005)
    p.add_argument("--velocity-max-budget", type=float, default=0.020)
    p.add_argument("--min-drift-budget", type=float, default=0.002)
    p.add_argument("--cosine-min-scale", type=float, help="Final cosine multiplier at --max-steps")
    p.add_argument("--ref-kl-beta", type=float, default=0.0)
    p.add_argument("--ref-mse-ceil", type=float, default=0.0)
    p.add_argument("--ref-hf-beta", type=float, default=0.0)
    p.add_argument("--ref-hf-floor", type=float, default=0.0)
    p.add_argument("--ref-hf-ceil", type=float, default=0.0)
    p.add_argument("--ref-hf-warmup-steps", type=int, default=0,
                   help="Delay the high-frequency lower bound for this many updates.")
    p.add_argument("--ref-hf-step-floor", type=float, default=-1.0,
                   help="Optional step-rollout (phase one) HF floor override (<0 uses --ref-hf-floor). Phase two blends halfway to --ref-hf-floor.")
    p.add_argument("--ref-hf-step-ceil", type=float, default=-1.0,
                   help="Optional step-rollout (phase one) HF ceil override (<0 uses --ref-hf-ceil). Phase two blends halfway to --ref-hf-ceil.")
    p.add_argument("--ref-hf-batch-mean", action="store_true")
    p.add_argument("--ref-pix-tv-beta", type=float, default=0.0, help="Direct RGB 1-pixel TV ceiling penalty beta on Sync Line Search")
    p.add_argument("--ref-pix-tv-step-beta", type=float, default=-1.0, help="Step-level pixel TV penalty beta (<0 falls back to --ref-pix-tv-beta)")
    p.add_argument("--ref-pix-tv-ceil", type=float, default=0.0, help="Pixel TV ratio ceiling relative to the reference during line search")
    p.add_argument("--ref-pix-tv-step-ceil", type=float, default=-1.0, help="Pixel TV ceiling for phase one, averaged with --ref-pix-tv-ceil in the longer phase")
    p.add_argument("--block-start", type=int, default=0, help="First transformer block index included in slice schedule (freezes 0..block_start-1 at Cold)")
    p.add_argument("--block-slice-weights", default="", help="Optional comma-separated integer repeat weights for block slices")
    p.add_argument("--phase2-block-start", type=int, default=-1, help="At step >= rollout_switch_step, switch slice schedule to uniform blocks [phase2_block_start..n_blocks-1]")
    p.add_argument("--momentum-beta", type=float, default=0.5)
    p.add_argument("--hps-weight", type=float, default=1.0)
    p.add_argument("--pick-weight", type=float, default=1.0)
    p.add_argument("--clip-weight", type=float, default=1.0)
    p.add_argument("--reward-floor", type=float, default=0.01)
    p.add_argument("--comp-floor", type=float, default=0.002)
    p.add_argument("--snr-step-gate", action="store_true")
    p.add_argument("--clip-pcgrad", action="store_true")
    p.add_argument("--eb-min-weight", type=float, default=0.0)
    p.add_argument("--eb-ema-beta", type=float, default=0.90)
    p.add_argument("--bin-sigma-scales", default="")
    p.add_argument("--bin-budget-scales", default="")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--snr-skip-threshold", type=float, help="Skip updates below this split-half cosine")

    # Euler rollout schedule
    p.add_argument("--rollout-steps", type=int, default=10)
    p.add_argument("--rollout-switch-step", type=int, default=0)
    p.add_argument("--rollout-steps-phase2", type=int, default=12)
    p.add_argument("--train-cfg", type=float, default=4.5)
    p.add_argument("--ls-cfg", type=float, default=4.5)
    p.add_argument("--jac-steps", type=int, default=10)

    # Line search and synchronization
    p.add_argument("--lookahead-every", type=int, default=0)
    p.add_argument("--ls-steps", type=int, default=20)
    p.add_argument("--ls-prompts", type=int, default=24)
    p.add_argument("--ls-alphas", default="0.0,0.25,0.5,0.75,1.0,1.35,1.8")
    p.add_argument("--ls-rule", default="lcb05", choices=["mean", "lcb025", "lcb05", "lcb10"])
    p.add_argument("--ls-unweighted", action="store_true", help="Always score lookahead/sync line search on unweighted 1:1:1 hps+pick+clip regardless of ES advantage weights")
    p.add_argument("--ls-clip-floor", type=float, default=-1.0)
    p.add_argument("--sync-dir", type=Path, default=None)
    p.add_argument("--sync-rank", type=int, default=0)
    p.add_argument("--sync-world", type=int, default=1)
    p.add_argument("--sync-every", type=int, default=0)
    p.add_argument("--sync-line-search", action="store_true")
    p.add_argument("--swa-window", type=int, default=0)

    p.add_argument("--max-steps", type=int, required=True)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--stop-file", type=Path, default=None)
    return validate_schedule(p, p.parse_args(argv))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rank, world, _, device = setup_distributed()
    primary = (rank == 0)

    try:
        train_prompts = read_prompts(args.train_prompts)

        backend_cfg = {
            "model": args.model,
            "dtype": args.model_dtype,
            "guidance_scale": args.train_cfg,
            "ls_cfg": args.ls_cfg,
            "embedding_cache_dir": args.text_cache,
            "offline": True,
            "max_sequence_length": 128,
        }
        backend = SD3Backend(backend_cfg, device, train_prompts)
        fast_reward = FastReward(args.reward_ckpts, device)
        if primary:
            atomic_write_json(args.output / "config.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})

        barrier_if_dist()
        clean_tail_taper = None
        if args.clean_tail_taper.strip():
            parts_t = [float(x) for x in args.clean_tail_taper.split(",") if x.strip()]
            if len(parts_t) != 2 or parts_t[0] >= parts_t[1]:
                raise ValueError(f"Invalid --clean-tail-taper={args.clean_tail_taper!r}")
            clean_tail_taper = (parts_t[0], parts_t[1])

        svf_targets = tuple(x.strip() for x in args.svf_targets.split(",") if x.strip())
        steering = SD3Steering(
            backend,
            device,
            time_cutoff=args.time_cutoff,
            time_bins=args.time_bins,
            svf_rank=args.svf_rank,
            svf_targets=svf_targets,
            svf_mix_rank=args.svf_mix_rank,
            svf_blk_size=args.svf_blk_size,
            svf_cond_only=args.svf_cond_only,
            svf_uncond_scale=args.svf_uncond_scale,
            clean_tail_taper=clean_tail_taper,
            init_center_path=args.init_center,
        )

        space_params = steering.parameters
        jac_scales = measure_jacobian_scales(
            backend, steering, space_params, train_prompts, rank, device,
            seed=args.seed, rollout_steps=args.jac_steps,
        )
        if args.scale_factor != 1.0:
            jac_scales = {k: v * args.scale_factor for k, v in jac_scales.items()}
        space = ParameterSpace(space_params, scale_overrides=jac_scales)

        is_multi_sync = args.sync_world > 1
        active_bins = [int(x) for x in args.active_bins.split(",") if x.strip()]
        slice_weights_list = [int(x.strip()) for x in args.block_slice_weights.split(",") if x.strip()] if args.block_slice_weights.strip() else None
        schedule = build_cycle_schedule(
            space, steering,
            block_cycle=args.block_cycle,
            time_bin_split=args.time_bin_split,
            stream_split=args.stream_split,
            n_blocks=len(backend.pipe.transformer.transformer_blocks),
            active_bins=active_bins or None,
            block_start=args.block_start,
            slice_weights=slice_weights_list,
        )
        schedule_phase2 = (
            build_cycle_schedule(
                space, steering,
                block_cycle=args.block_cycle,
                time_bin_split=args.time_bin_split,
                stream_split=args.stream_split,
                n_blocks=len(backend.pipe.transformer.transformer_blocks),
                active_bins=active_bins or None,
                block_start=args.phase2_block_start,
                slice_weights=None,
            )
            if (args.phase2_block_start >= 0 and args.rollout_switch_step > 0)
            else None
        )

        compiled_tr = None
        if args.compile_transformer:
            compiled_tr = torch.compile(backend.pipe.transformer, mode="default", dynamic=True)
            n_cands = 2 * args.directions
            n_cols_nom = args.prompts_per_step * args.n_panels
            # Determine nominal local cand count & batch sizes for warmup
            _, warm_cands, _ = plan_rank_work(
                n_cols=n_cols_nom, n_cands=n_cands, rank=rank, world=world,
                prefix_cutoff=1.0 if (args.time_bin_split and not args.no_prefix_sharing) else None,
            )
            warm_bs = [min(args.rollout_batch_size, max(1, len(warm_cands)))]
            if args.time_bin_split and not args.no_prefix_sharing:
                p_stage1 = max(1, n_cols_nom // world) if n_cols_nom >= world else 1
                warm_bs.append(p_stage1)
            init_bin, init_names = schedule[0]
            space.set_active_parameters(init_names, active_bin=init_bin)
            warmup_compiled_transformer(
                compiled_tr, backend, steering, space,
                n_dirs=args.directions, cand_indices=warm_cands, batch_sizes=warm_bs,
                guided=(args.train_cfg > 1.0), device=device,
            )

        state = {
            "sigma": float(args.sigma),
            "update_rms": float(args.update_rms),
            "velocity_mean_budget": float(args.velocity_mean_budget),
            "velocity_max_budget": float(args.velocity_max_budget),
        }
        mom_buf = {n: torch.zeros_like(space.center[n]) for n, _ in space.params}
        eb_ema_cos = {b: [0.15, 0.15, 0.15] for b in (None, *range(args.time_bins))}
        previous = clone_state(space.center)
        swa_buf = deque(maxlen=max(0, args.swa_window))
        bin_sigma_scales = [float(x) for x in args.bin_sigma_scales.split(",") if x.strip()]
        if bin_sigma_scales and (len(bin_sigma_scales) != args.time_bins or any(v <= 0.0 for v in bin_sigma_scales)):
            raise ValueError(f"Invalid --bin-sigma-scales={args.bin_sigma_scales!r} for --time-bins={args.time_bins}")
        bin_budget_scales = [float(x) for x in args.bin_budget_scales.split(",") if x.strip()]
        if bin_budget_scales and (len(bin_budget_scales) != args.time_bins or any(v <= 0.0 for v in bin_budget_scales)):
            raise ValueError(f"Invalid --bin-budget-scales={args.bin_budget_scales!r} for --time-bins={args.time_bins}")

        def search_rollout(prompts, latents, *, decode):
            return rollout_latents_to_01(
                backend, prompts, args.ls_steps, args.ls_cfg, latents,
                steering=steering, cand_idx=None, return_latents=True, decode=decode,
            )

        def line_search(base, target, step):
            return run_line_search(
                args, space, fast_reward, train_prompts, search_rollout, base, target,
                step=step, rank=rank, world=world, device=device, seed_prefix="v2", latent_dtype=backend.dtype,
                tv_beta=args.ref_pix_tv_beta, tv_ceil=args.ref_pix_tv_ceil,
            )

        completed = 0
        for step in range(1, args.max_steps + 1):
            stop_now = stop_requested(args, device, primary)
            if not is_multi_sync and stop_now:
                break

            _active_sched = schedule_phase2 if (schedule_phase2 is not None and step >= args.rollout_switch_step) else schedule
            active_bin, active_names = _active_sched[(step - 1) % len(_active_sched)]
            space.set_active_parameters(active_names, active_bin=active_bin)

            cur_steps = args.rollout_steps_phase2 if (args.rollout_switch_step > 0 and step >= args.rollout_switch_step) else args.rollout_steps

            prefix_cutoff = compute_prefix_cutoff(
                space,
                time_bins=args.time_bins,
                time_cutoff=args.time_cutoff,
                enable_prefix_sharing=(not args.no_prefix_sharing and args.time_bin_split),
            )

            n_dirs = args.directions
            n_cands = 2 * n_dirs
            dirs_gpu = sample_directions(space, args.seed, step, n_dirs, device)

            cols = build_step_columns(
                train_prompts, seed=args.seed, step=step,
                prompts_per_step=args.prompts_per_step, n_panels=args.n_panels,
            )
            n_cols = len(cols)
            col_latents_cpu = [
                initial_latent(lat_s)
                for _, lat_s in cols
            ]

            my_tasks, unique_cands, can_share = plan_rank_work(
                n_cols=n_cols, n_cands=n_cands, rank=rank, world=world, prefix_cutoff=prefix_cutoff,
            )

            # Capture eager ForwardDriftProbe BEFORE entering compiled population rollout
            probe_idx = select_probe_indices(backend, cur_steps, space, args.time_bins, args.time_cutoff)
            probe = BatchedForwardDriftProbe(backend, indices=probe_idx)
            for m in steering._modules:
                m.population_weight = None
            steering.set_cand_idx(None)
            steering.guided = args.train_cfg > 1.0
            probe_col = rank % n_cols
            with probe.capture():
                rollout_latents_to_01(
                    backend, [cols[probe_col][0]], cur_steps, args.train_cfg,
                    col_latents_cpu[probe_col].unsqueeze(0).to(device),
                    steering=steering, cand_idx=None, decode=False,
                )
            probe.anchor()

            # Score the paired rollouts.
            comp_mats = {
                k: torch.zeros((n_cands, n_cols), device=device, dtype=torch.float32)
                for k in ("hpsv2", "pickscore", "clipscore")
            }
            obs = torch.zeros((n_cands, n_cols), device=device, dtype=torch.float32)
            hf_ratio_mat = torch.zeros((n_cands, n_cols), device=device, dtype=torch.float32)
            mse_mat = torch.zeros((n_cands, n_cols), device=device, dtype=torch.float32)
            tv_ratio_mat = torch.zeros((n_cands, n_cols), device=device, dtype=torch.float32)

            tr_eval = compiled_tr if compiled_tr is not None else backend.pipe.transformer
            k_scale = 1.0 if args.no_auto_scale_k else math.sqrt(2.0 / max(len(space.active_params), 1))
            bin_sig_mult = bin_sigma_scales[active_bin] if (bin_sigma_scales and active_bin is not None) else 1.0
            step_sigma = state["sigma"] * k_scale * bin_sig_mult

            ref_x0_cols = None
            ref_hf_cols = None
            ref_tv_cols = None
            _step_tv_beta = args.ref_pix_tv_step_beta if args.ref_pix_tv_step_beta >= 0.0 else args.ref_pix_tv_beta
            need_step_pix_tv = (_step_tv_beta > 0.0 and args.ref_pix_tv_ceil > 0.0) or (args.ref_pix_tv_beta > 0.0 and args.ref_pix_tv_ceil > 0.0)
            use_ref_reg = (args.ref_kl_beta > 0.0 or args.ref_hf_beta > 0.0 or need_step_pix_tv)
            if use_ref_reg and n_cols > 0:
                saved_cur_p = {n: p.detach().clone() for n, p in steering.parameters}
                for _, p in steering.parameters:
                    p.zero_()
                steering.set_cand_idx(None)
                for m in steering._modules:
                    m.population_weight = None
                my_ref_cols = list(range(rank, n_cols, world))
                ref_lat_all = torch.zeros((n_cols, *LATENT_SHAPE), device=device, dtype=torch.float32)
                ref_tv_all = torch.zeros((n_cols,), device=device, dtype=torch.float32)
                with torch.inference_mode():
                    for rs in range(0, len(my_ref_cols), args.rollout_batch_size):
                        r_chunk = my_ref_cols[rs : rs + args.rollout_batch_size]
                        r_prompts = [cols[ci][0] for ci in r_chunk]
                        r_lats = torch.stack([col_latents_cpu[ci] for ci in r_chunk], dim=0).to(
                            device=device, dtype=backend.dtype
                        )
                        r_imgs, r_lat = rollout_latents_to_01(
                            backend, r_prompts, cur_steps, args.train_cfg, r_lats,
                            steering=steering, cand_idx=None, transformer_override=None,
                            return_latents=True, decode=need_step_pix_tv,
                        )
                        r_tv_v = pixel_tv(r_imgs) if (need_step_pix_tv and r_imgs is not None) else None
                        for rbi, ci in enumerate(r_chunk):
                            ref_lat_all[ci] = r_lat[rbi].float()
                            if r_tv_v is not None:
                                ref_tv_all[ci] = r_tv_v[rbi].float()
                if is_dist_active():
                    dist.all_reduce(ref_lat_all)
                    if need_step_pix_tv:
                        dist.all_reduce(ref_tv_all)
                r_hf_all = latent_hf_std(ref_lat_all)
                ref_x0_cols = {ci: ref_lat_all[ci].to(dtype=backend.dtype) for ci in range(n_cols)}
                ref_hf_cols = {ci: float(r_hf_all[ci].item()) for ci in range(n_cols)}
                if need_step_pix_tv:
                    ref_tv_cols = {ci: float(ref_tv_all[ci].item()) for ci in range(n_cols)}
                for n, p in steering.parameters:
                    p.copy_(saved_cur_p[n])

            ref_mse_sum = 0.0
            ref_hf_ratio_sum = 0.0
            ref_pix_tv_sum = 0.0
            ref_stat_n = 0
            if my_tasks:
                with apply_population_directions(backend.pipe.transformer, space, dirs_gpu, step_sigma, cand_indices=None):
                    if prefix_cutoff is not None and can_share and ref_x0_cols is None:
                        unique_col_ids = sorted({col for col, _ in my_tasks})
                        u_prompts = [cols[ci][0] for ci in unique_col_ids]
                        u_lats = torch.stack([col_latents_cpu[ci] for ci in unique_col_ids], dim=0).to(
                            device=device, dtype=backend.dtype
                        )
                        imgs_01 = rollout_with_prefix_sharing(
                            backend, steering, u_prompts, u_lats,
                            steps=cur_steps, guidance_scale=args.train_cfg,
                            prefix_cutoff=prefix_cutoff, batch_img=args.rollout_batch_size,
                            n_cands=len(unique_cands), cand_ids=unique_cands, transformer_override=tr_eval,
                        )
                        flat_prompts = [p for p in u_prompts for _ in unique_cands]
                        sc = fast_reward.score_tensor(imgs_01, flat_prompts, batch_size=args.reward_batch_size)
                        flat_tasks = [(ci, cid) for ci in unique_col_ids for cid in unique_cands]
                        for ti, (ci, cid) in enumerate(flat_tasks):
                            for k in comp_mats:
                                comp_mats[k][cid, ci] = sc[k][ti]
                            obs[cid, ci] = 1.0
                    else:
                        for s in range(0, len(my_tasks), args.rollout_batch_size):
                            chunk = my_tasks[s : s + args.rollout_batch_size]
                            c_prompts = [cols[ci][0] for ci, _ in chunk]
                            c_lats = torch.stack([col_latents_cpu[ci] for ci, _ in chunk], dim=0).to(
                                device=device, dtype=backend.dtype
                            )
                            c_idx = torch.tensor([cid for _, cid in chunk], device=device, dtype=torch.long)
                            if ref_x0_cols is not None:
                                imgs_01, cand_lats = rollout_latents_to_01(
                                    backend, c_prompts, cur_steps, args.train_cfg, c_lats,
                                    steering=steering, cand_idx=c_idx, transformer_override=tr_eval, return_latents=True,
                                )
                                cand_hf_stds = latent_hf_std(cand_lats) if args.ref_hf_beta > 0.0 else None
                                cand_tvs = pixel_tv(imgs_01) if need_step_pix_tv else None
                            else:
                                imgs_01 = rollout_latents_to_01(
                                    backend, c_prompts, cur_steps, args.train_cfg, c_lats,
                                    steering=steering, cand_idx=c_idx, transformer_override=tr_eval,
                                )
                                cand_lats = None
                                cand_hf_stds = None
                                cand_tvs = None
                            sc = fast_reward.score_tensor(imgs_01, c_prompts, batch_size=args.reward_batch_size)
                            for bi, (ci, cid) in enumerate(chunk):
                                kl_pen = 0.0
                                if cand_lats is not None and ref_x0_cols is not None:
                                    mse_val = float((cand_lats[bi].float() - ref_x0_cols[ci].float()).pow(2).mean().item())
                                    ref_mse_sum += mse_val
                                    mse_mat[cid, ci] = mse_val
                                    if args.ref_kl_beta > 0.0 and not args.ref_hf_batch_mean:
                                        kl_pen += float(args.ref_kl_beta) * mse_val
                                    if cand_hf_stds is not None and ref_hf_cols is not None:
                                        hf_ratio = float(cand_hf_stds[bi].item()) / max(ref_hf_cols[ci], 1e-6)
                                        ref_hf_ratio_sum += hf_ratio
                                        hf_ratio_mat[cid, ci] = hf_ratio
                                        if not args.ref_hf_batch_mean:
                                            kl_pen += hf_ratio_penalty_scalar(
                                                hf_ratio, args.ref_hf_beta, args.ref_hf_floor, args.ref_hf_ceil
                                            )
                                    if cand_tvs is not None and ref_tv_cols is not None:
                                        c_tv_raw = float(cand_tvs[bi].item())
                                        tv_ratio = c_tv_raw / max(ref_tv_cols[ci], 1e-6)
                                        ref_pix_tv_sum += c_tv_raw
                                        tv_ratio_mat[cid, ci] = c_tv_raw if args.ref_hf_batch_mean else tv_ratio
                                        if not args.ref_hf_batch_mean:
                                            kl_pen += tv_penalty_scalar(
                                                tv_ratio, _step_tv_beta, args.ref_pix_tv_ceil
                                            )
                                    ref_stat_n += 1
                                for k in comp_mats:
                                    if args.ref_hf_batch_mean:
                                        comp_mats[k][cid, ci] = sc[k][bi]
                                    else:
                                        comp_mats[k][cid, ci] = sc[k][bi] - kl_pen / 3.0
                                obs[cid, ci] = 1.0

            if is_dist_active():
                dist.all_reduce(obs)
                for k in comp_mats:
                    dist.all_reduce(comp_mats[k])
                if use_ref_reg and args.ref_hf_batch_mean:
                    dist.all_reduce(hf_ratio_mat)
                    dist.all_reduce(mse_mat)
                    if need_step_pix_tv:
                        dist.all_reduce(tv_ratio_mat)
            if not torch.all(obs == 1.0):
                raise RuntimeError(f"Missing candidate observation at step {step}")

            cand_pen_vec = None
            if use_ref_reg and args.ref_hf_batch_mean:
                cand_mean_mse = mse_mat.double().mean(dim=1)
                cand_mean_hf = hf_ratio_mat.double().mean(dim=1)
                _st_hf_lo = args.ref_hf_step_floor if args.ref_hf_step_floor >= 0.0 else args.ref_hf_floor
                _st_hf_hi = args.ref_hf_step_ceil if args.ref_hf_step_ceil >= 0.0 else args.ref_hf_ceil
                if cur_steps > args.rollout_steps and args.ref_hf_step_floor >= 0.0:
                    _st_hf_lo = 0.5 * (_st_hf_lo + args.ref_hf_floor)
                if cur_steps > args.rollout_steps and args.ref_hf_step_ceil >= 0.0:
                    _st_hf_hi = 0.5 * (_st_hf_hi + args.ref_hf_ceil)
                if args.ref_hf_warmup_steps > 0 and step <= args.ref_hf_warmup_steps:
                    _st_hf_lo = 0.0
                cand_pen_vec = mse_penalty_tensor(
                    cand_mean_mse, args.ref_kl_beta, args.ref_mse_ceil
                ) + hf_ratio_penalty_tensor(
                    cand_mean_hf, args.ref_hf_beta, _st_hf_lo, _st_hf_hi
                )
                _step_rom_tv_log = 1.0
                if need_step_pix_tv and ref_tv_cols is not None and len(ref_tv_cols) > 0:
                    _ref_tv_batch_mean = max(sum(ref_tv_cols.values()) / len(ref_tv_cols), 1e-6)
                    cand_mean_tv = tv_ratio_mat.double().mean(dim=1) / _ref_tv_batch_mean
                    _step_rom_tv_log = float(cand_mean_tv.mean().item())
                    if _step_tv_beta > 0.0:
                        _st_tv_ceil = args.ref_pix_tv_step_ceil if args.ref_pix_tv_step_ceil > 0.0 else args.ref_pix_tv_ceil
                        if cur_steps > args.rollout_steps and args.ref_pix_tv_step_ceil > 0.0 and args.ref_pix_tv_ceil > 0.0:
                            _st_tv_ceil = 0.5 * (_st_tv_ceil + args.ref_pix_tv_ceil)
                        cand_pen_vec = cand_pen_vec + tv_penalty_tensor(
                            cand_mean_tv, _step_tv_beta, _st_tv_ceil
                        )

            acc_rms, drift_mean, drift_max, diag = optimizer_step(
                args, space, state, probe, dirs_gpu, comp_mats,
                sigma=step_sigma, penalty=cand_pen_vec, ema=eb_ema_cos[active_bin], momentum=mom_buf,
                update_scale=k_scale,
                budget_scale=bin_budget_scales[active_bin] if bin_budget_scales and active_bin is not None else 1.0,
            )

            completed = step
            if is_multi_sync:
                should_sync = step % args.sync_every == 0 or step == args.max_steps
            else:
                should_sync = args.lookahead_every > 0 and step % args.lookahead_every == 0
            stop_after = False
            if should_sync or (not is_multi_sync and args.lookahead_every <= 0):
                update_schedule(state, args, step)
            if should_sync:
                stop_after = synchronize(
                    args, step, space, previous, mom_buf, state, line_search, device, primary, stop_now
                )
                previous = clone_state(space.center)

            if primary:
                if args.swa_window > 1 and (should_sync or not is_multi_sync):
                    swa_buf.append(clone_state(space.center))
                rec = {
                    "step": step,
                    "active_bin": active_bin,
                    "active_params": len(active_names),
                    "prefix_cutoff": prefix_cutoff,
                    "rollout_steps": cur_steps,
                    "step_sigma": step_sigma,
                    "accepted_update": acc_rms > 0.0,
                    "update_rms": acc_rms,
                    "drift_mean": drift_mean,
                    "drift_max": drift_max,
                    "ref_mse_mean": (ref_mse_sum / ref_stat_n) if ref_stat_n > 0 else 0.0,
                    "ref_hf_std_ratio": (ref_hf_ratio_sum / ref_stat_n) if (ref_stat_n > 0 and args.ref_hf_beta > 0.0) else 1.0,
                    "ref_pix_tv_ratio": (_step_rom_tv_log if args.ref_hf_batch_mean else (ref_pix_tv_sum / ref_stat_n)) if (ref_stat_n > 0 and need_step_pix_tv) else 1.0,
                    **diag,
                }
                log_jsonl(args.output / "metrics.jsonl", rec)
                if step == 1 or step % 5 == 0:
                    rew_mean = diag["rollout_hps_mean"] + diag["rollout_pick_mean"] + diag["rollout_clip_mean"]
                    pc_info = " pcgrad=1" if diag.get("clip_pcgrad_applied", 0.0) > 0.5 else ""
                    print(
                        f"[Step {step:4d}] steps={cur_steps} bin={active_bin} prefix={prefix_cutoff} "
                        f"acc={acc_rms:.4f} drift={drift_mean:.4f}/{drift_max:.4f} "
                        f"rew={rew_mean:.4f}{pc_info}",
                        flush=True,
                    )

                if args.save_every > 0 and step % args.save_every == 0:
                    save_center_checkpoint(
                        args.output / f"center-step-{step:06d}.pt",
                        step=step, space=space, steering=steering,
                    )
            if stop_after:
                break

        if primary:
            save_center_checkpoint(
                args.output / "final-center.pt", step=completed, space=space, steering=steering,
            )
            if len(swa_buf) > 1:
                average = {k: sum(c[k] for c in swa_buf) / len(swa_buf) for k in space.center}
                save_center_checkpoint(
                    args.output / "final-swa.pt", step=completed, space=space, steering=steering,
                    center_override=average,
                )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
