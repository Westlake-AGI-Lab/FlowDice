"""FlowDice Trainer for 4-step CFG=1.0 Few-Step SD3.5-Medium (backpropagation-free)."""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import math
import os

_local_rank = os.environ.get("LOCAL_RANK", "0")
os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/flowdice_fs_triton_r{_local_rank}")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/tmp/flowdice_fs_inductor_r{_local_rank}")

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
    ParameterSpace,
    sample_directions,
    apply_population_directions,
    seed_for,
)
from flowdice.fast_reward import FastReward
from flowdice.line_search import run_line_search
from flowdice.rollout_engine import LATENT_SHAPE, initial_latent
from flowdice.fewstep_rollout import (
    FewStepDriftProbe,
    FewStepPromptEncoder,
    fewstep_rollout_to_01,
    fewstep_rollout_with_prefix_sharing,
    merge_cold_start_lora,
    select_fewstep_probe_indices,
)
from flowdice.fewstep_steering import (
    FOUR_STEP_SIGMAS,
    SD3FewStepSteering,
    fewstep_bin_cutoffs,
)


def compute_prefix_cutoff(
    space: ParameterSpace,
    *,
    time_bins: int,
    enable_prefix_sharing: bool,
) -> float | None:
    """Return cutoff sigma if EVERY active param is time-binned and `active_bin > 0`."""
    if not enable_prefix_sharing or space.active_bin is None or space.active_bin <= 0:
        return None
    for name, _ in space.active_params:
        if not space.is_binned_param(name):
            return None
    return fewstep_bin_cutoffs(time_bins)[space.active_bin]


def build_cycle_schedule(
    space: ParameterSpace,
    *,
    block_cycle: int,
    time_bin_split: bool,
    n_blocks: int,
    active_bins: list[int] | None = None,
    stream_split: bool = False,
) -> list[tuple[int | None, list[str]]]:
    all_names = [n for n, _ in space.params]
    if block_cycle > 0:
        groups: list[list[str]] = []
        for start in range(0, n_blocks, block_cycle):
            end = min(start + block_cycle, n_blocks)
            prefixes = tuple(f"transformer_blocks.{b}." for b in range(start, end))
            names = [n for n in all_names if n.startswith(prefixes)]
            if names:
                groups.append(names)
        global_names = [n for n in all_names if not n.startswith("transformer_blocks.")]
        if global_names:
            groups.append(global_names)
    else:
        groups = [all_names]

    def _split_streams(names: list[str]) -> list[list[str]]:
        if not stream_split:
            return [names]
        txt_side, img_side = [], []
        for n in names:
            if (
                "add_q_proj" in n
                or "add_k_proj" in n
                or "add_v_proj" in n
                or "to_add_out" in n
                or ".ff_context." in n
                or "norm1_context" in n
                or "context_embedder" in n
                or "text_embedder" in n
            ):
                txt_side.append(n)
            else:
                img_side.append(n)
        out = [x for x in (img_side, txt_side) if x]
        return out or [names]

    if time_bin_split:
        if active_bins:
            if any(b < 0 or b >= space.time_bins for b in active_bins):
                raise ValueError(f"Invalid active_bins={active_bins} for time_bins={space.time_bins}")
            bins: list[int | None] = list(active_bins)
        else:
            bins = list(range(space.time_bins))
    else:
        bins = [None]

    schedule: list[tuple[int | None, list[str]]] = []
    for g in groups:
        for sg in _split_streams(g):
            for b in bins:
                schedule.append((b, sg))
    return schedule


@torch.no_grad()
def measure_fewstep_jacobian_scales(
    transformer,
    encoder: FewStepPromptEncoder,
    steering: SD3FewStepSteering,
    space_params: list[tuple[str, torch.nn.Parameter]],
    prompts: list[str],
    rank: int,
    *,
    seed: int,
    autocast_dtype: torch.dtype,
    probe_indices: tuple[int, ...] | None = None,
) -> dict[str, float]:
    sample = random.Random(seed_for(seed, "fs-jac-prompts")).sample(prompts, min(8, len(prompts)))
    pr = sample[rank % len(sample)]
    latent = initial_latent(seed_for(seed, "fs-jac-lat", rank))

    steering.clear_population_weights()
    p_idx = tuple(probe_indices) if probe_indices is not None else tuple(range(len(FOUR_STEP_SIGMAS) - 1))
    probe = FewStepDriftProbe(
        transformer,
        encoder,
        probe_indices=p_idx,
        autocast_dtype=autocast_dtype,
    )
    probe.capture_and_anchor(pr, latent)

    return jacobian_scales(space_params, probe, seed, "fs-jac-dir")


@torch.no_grad()
def warmup_compiled_transformer(
    compiled_tr,
    encoder: FewStepPromptEncoder,
    steering: SD3FewStepSteering,
    space: ParameterSpace,
    *,
    n_dirs: int,
    cand_indices: list[int],
    batch_sizes: list[int],
    device: torch.device,
    autocast_dtype: torch.dtype,
) -> None:
    fake_dirs = {
        name: torch.zeros((n_dirs, *space._slice_view(space.center[name], name).shape), device=device, dtype=torch.float32)
        for name, _ in space.active_params
    }
    pe_1, ppe_1 = encoder.encode(["a photo"])
    cand_t = torch.tensor(cand_indices, device=device, dtype=torch.long)
    with apply_population_directions(steering.transformer, space, fake_dirs, 0.0, cand_indices=None):
        for b in sorted(set(batch_sizes)):
            b = max(1, b)
            c_idx = cand_t[torch.arange(b, device=device, dtype=torch.long) % len(cand_indices)]
            steering.set_cand_idx(c_idx)
            z_in = torch.zeros((b, *LATENT_SHAPE), device=device, dtype=torch.float32)
            ts = torch.full((b,), 750.0, device=device, dtype=torch.float32)
            pe_b = pe_1.repeat(b, 1, 1).contiguous()
            ppe_b = ppe_1.repeat(b, 1).contiguous()
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=(device.type == "cuda" and autocast_dtype != torch.float32)):
                _ = compiled_tr(
                    hidden_states=z_in,
                    timestep=ts,
                    encoder_hidden_states=pe_b,
                    pooled_projections=ppe_b,
                    return_dict=False,
                )[0]
    steering.set_cand_idx(None)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FlowDice Trainer for 4-Step SD3.5-Medium")
    p.add_argument("--model", required=True)
    p.add_argument("--cold-start-lora", required=True)
    p.add_argument("--expected-cold-sha256", default=None)
    p.add_argument("--reward-ckpts", required=True)
    p.add_argument("--train-prompts", required=True)
    p.add_argument("--expected-prompts-sha256", default="")
    p.add_argument("--output", type=Path, required=True)

    # Architecture
    p.add_argument("--time-bins", type=int, default=1, choices=[1, 2, 4])
    p.add_argument("--clean-tail-taper", default="", help="Optional smooth cosine gate 't_lo,t_hi' evaluated at ODE step midpoints")
    p.add_argument("--svf-rank", type=int, default=256)
    p.add_argument("--svf-targets", required=True)
    p.add_argument("--svf-mix-rank", type=int, default=0)
    p.add_argument("--svf-blk-size", type=int, default=0)
    p.add_argument("--init-center", type=Path, default=None)
    p.add_argument("--scale-factor", type=float, default=1.0)

    # Parameter groups and rollout batches
    p.add_argument("--block-cycle", type=int, default=1)
    p.add_argument("--time-bin-split", action="store_true")
    p.add_argument("--stream-split", action="store_true")
    p.add_argument("--active-bins", default="")
    p.add_argument("--compile-transformer", action="store_true")
    p.add_argument("--no-prefix-sharing", action="store_true")
    p.add_argument("--no-auto-scale-k", action="store_true")
    p.add_argument("--decouple-update-k-scale", action="store_true")
    p.add_argument("--rollout-batch-size", type=int, default=64)
    p.add_argument("--reward-batch-size", type=int, default=64)

    # ES Optimizer
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--directions", type=int, default=16)
    p.add_argument("--prompts-per-step", type=int, default=32)
    p.add_argument("--n-panels", type=int, default=1)
    p.add_argument("--sigma", type=float, default=0.08)
    p.add_argument("--min-sigma", type=float, default=0.025)
    p.add_argument("--update-rms", type=float, default=0.020)
    p.add_argument("--min-update-rms", type=float, default=0.004)
    p.add_argument("--max-update-growth", type=float, default=1.4)
    p.add_argument("--velocity-mean-budget", type=float, default=0.004)
    p.add_argument("--velocity-max-budget", type=float, default=0.016)
    p.add_argument("--min-drift-budget", type=float, default=0.0005)
    p.add_argument("--momentum-beta", type=float, default=0.35)
    p.add_argument("--hps-weight", type=float, default=1.0)
    p.add_argument("--pick-weight", type=float, default=1.0)
    p.add_argument("--clip-weight", type=float, default=1.0)
    p.add_argument("--reward-floor", type=float, default=0.01)
    p.add_argument("--comp-floor", type=float, default=0.002)
    p.add_argument("--snr-step-gate", action="store_true")
    p.add_argument("--clip-pcgrad", action="store_true")
    p.add_argument("--eb-min-weight", type=float, default=0.25)
    p.add_argument("--eb-ema-beta", type=float, default=0.90)
    p.add_argument("--bin-sigma-scales", default="")
    p.add_argument("--bin-budget-scales", default="")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--ref-kl-beta", type=float, default=0.0, help="Pure-forward reference latent-KL penalty beta * ||x0(theta) - x0(ref)||^2")
    p.add_argument("--ref-hf-beta", type=float, default=0.0, help="Pure-forward high-frequency spectrum conservation weight")
    p.add_argument("--ref-hf-floor", type=float, default=0.0, help="Dead-zone lower floor for HF_std ratio; 0 = symmetric around 1.0")
    p.add_argument("--ref-hf-ceil", type=float, default=0.0, help="Dead-zone upper ceiling for HF_std ratio; 0 = no upper penalty when floor>0")
    p.add_argument("--ref-mse-ceil", type=float, default=0.0, help="Dead-zone upper ceiling for batch-mean latent MSE vs Cold Start; 0 = linear beta*mse")
    p.add_argument("--ref-hf-batch-mean", action="store_true", help="Apply HF/KL penalty cleanly at candidate batch-mean level in ES fitness & LS without touching per-channel reward matrices")
    p.add_argument("--snr-skip-threshold", type=float, help="Skip updates below this split-half cosine")

    # Line search and synchronization
    p.add_argument("--lookahead-every", type=int, default=0)
    p.add_argument("--ls-prompts", type=int, default=128)
    p.add_argument("--ls-alphas", default="0.0,0.25,0.5,0.75,1.0,1.35,1.75")
    p.add_argument("--ls-rule", default="lcb025", choices=["mean", "lcb025", "lcb05", "lcb10"])
    p.add_argument("--ls-unweighted", action="store_true")
    p.add_argument("--ls-clip-floor", type=float, default=-1.0)
    p.add_argument("--cosine-min-scale", type=float, help="Final cosine multiplier at --max-steps")
    p.add_argument("--sync-dir", type=Path, default=None)
    p.add_argument("--sync-rank", type=int, default=0)
    p.add_argument("--sync-world", type=int, default=1)
    p.add_argument("--sync-every", type=int, default=0)
    p.add_argument("--sync-line-search", action="store_true")
    p.add_argument("--swa-window", type=int, default=0)

    p.add_argument("--max-steps", type=int, required=True)
    p.add_argument("--save-every", type=int, default=48)
    p.add_argument("--stop-file", type=Path, default=None)
    return validate_schedule(p, p.parse_args(argv))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rank, world, _, device = setup_distributed()
    primary = (rank == 0)

    try:
        if args.expected_prompts_sha256:
            got_psha = hashlib.sha256(Path(args.train_prompts).read_bytes()).hexdigest()
            if got_psha != args.expected_prompts_sha256:
                raise ValueError(f"Training prompts SHA mismatch: {got_psha} != {args.expected_prompts_sha256}")

        train_prompts = read_prompts(args.train_prompts)

        from diffusers import StableDiffusion3Pipeline

        autocast_dtype = torch.bfloat16
        pipe = StableDiffusion3Pipeline.from_pretrained(
            args.model,
            torch_dtype=autocast_dtype,
            local_files_only=True,
        )
        pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        for mod in (pipe.transformer, pipe.vae, pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3):
            if mod is not None:
                mod.eval().requires_grad_(False)

        merge_info = merge_cold_start_lora(pipe.transformer, args.cold_start_lora, expected_sha256=args.expected_cold_sha256)
        if primary:
            print(f"[FlowDice FewStep] Merged cold-start LoRA: {merge_info}", flush=True)

        fast_reward = FastReward(args.reward_ckpts, device)
        encoder = FewStepPromptEncoder(
            [pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3],
            [pipe.tokenizer, pipe.tokenizer_2, pipe.tokenizer_3],
            device,
            max_t5_length=128,
            max_lru_cache=4096,
        )

        if primary:
            atomic_write_json(args.output / "config.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})

        barrier_if_dist()
        svf_targets = tuple(t.strip() for t in args.svf_targets.split(",") if t.strip())
        clean_tail_taper = None
        if args.clean_tail_taper.strip():
            parts = [float(x) for x in args.clean_tail_taper.split(",") if x.strip()]
            if len(parts) != 2 or parts[0] >= parts[1]:
                raise ValueError(f"--clean-tail-taper must be 't_lo,t_hi' with t_lo < t_hi, got {args.clean_tail_taper!r}")
            clean_tail_taper = (parts[0], parts[1])
        steering = SD3FewStepSteering(
            pipe.transformer,
            device,
            time_bins=args.time_bins,
            svf_rank=args.svf_rank,
            svf_targets=svf_targets,
            svf_mix_rank=args.svf_mix_rank,
            svf_blk_size=args.svf_blk_size,
            autocast_dtype=autocast_dtype,
            init_center_path=args.init_center,
            clean_tail_taper=clean_tail_taper,
        )
        space_params = steering.parameters
        active_bins = [int(x) for x in args.active_bins.split(",") if x.strip()]
        jac_probe_indices: tuple[int, ...] | None = None
        if active_bins and args.time_bin_split:
            idx_set: set[int] = set()
            for ab in active_bins:
                idx_set.update(select_fewstep_probe_indices(FOUR_STEP_SIGMAS, args.time_bins, ab))
            if idx_set:
                jac_probe_indices = tuple(sorted(idx_set))

        jac_scales = measure_fewstep_jacobian_scales(
            pipe.transformer, encoder, steering, space_params, train_prompts,
            rank, seed=args.seed, autocast_dtype=autocast_dtype,
            probe_indices=jac_probe_indices,
        )
        if args.scale_factor != 1.0:
            jac_scales = {k: v * args.scale_factor for k, v in jac_scales.items()}
        space = ParameterSpace(space_params, scale_overrides=jac_scales)

        is_multi_sync = args.sync_world > 1
        schedule = build_cycle_schedule(
            space,
            block_cycle=args.block_cycle,
            time_bin_split=args.time_bin_split,
            n_blocks=len(pipe.transformer.transformer_blocks),
            active_bins=active_bins or None,
            stream_split=args.stream_split,
        )

        compiled_tr = None
        if args.compile_transformer:
            compiled_tr = torch.compile(pipe.transformer, mode="default", dynamic=True)
            n_cands = 2 * args.directions
            n_cols_nom = args.prompts_per_step * args.n_panels
            _, warm_cands, _ = plan_rank_work(
                n_cols=n_cols_nom,
                n_cands=n_cands,
                rank=rank,
                world=world,
                prefix_cutoff=1.0 if (args.time_bin_split and not args.no_prefix_sharing) else None,
            )
            warm_bs = [args.rollout_batch_size, min(args.rollout_batch_size, max(1, len(warm_cands)))]
            if args.time_bin_split and not args.no_prefix_sharing:
                warm_bs.append(max(1, n_cols_nom // world) if n_cols_nom >= world else 1)
            init_bin, init_names = schedule[0]
            space.set_active_parameters(init_names, active_bin=init_bin)
            warmup_compiled_transformer(
                compiled_tr, encoder, steering, space,
                n_dirs=args.directions, cand_indices=warm_cands, batch_sizes=warm_bs,
                device=device, autocast_dtype=autocast_dtype,
            )

        state = {
            "sigma": float(args.sigma),
            "update_rms": float(args.update_rms),
            "velocity_mean_budget": float(args.velocity_mean_budget),
            "velocity_max_budget": float(args.velocity_max_budget),
        }
        mom_buf = {n: torch.zeros_like(space.center[n]) for n, _ in space.params}
        previous = clone_state(space.center)
        swa_buf = deque(maxlen=max(0, args.swa_window))
        bin_sigma_scales = [float(x) for x in args.bin_sigma_scales.split(",") if x.strip()]
        if bin_sigma_scales and (len(bin_sigma_scales) != args.time_bins or any(v <= 0.0 for v in bin_sigma_scales)):
            raise ValueError(f"Invalid --bin-sigma-scales={args.bin_sigma_scales!r}")
        bin_budget_scales = [float(x) for x in args.bin_budget_scales.split(",") if x.strip()]
        if bin_budget_scales and (len(bin_budget_scales) != args.time_bins or any(v <= 0.0 for v in bin_budget_scales)):
            raise ValueError(f"Invalid --bin-budget-scales={args.bin_budget_scales!r}")

        eb_ema_cos = {b: [0.15, 0.08, 0.02] for b in (None, *range(args.time_bins))}

        def search_rollout(prompts, latents, *, decode):
            return fewstep_rollout_to_01(
                pipe.transformer, pipe.vae, encoder, prompts, latents, steering=steering,
                cand_idx=None, autocast_dtype=autocast_dtype, return_latents=True, decode=decode,
            )

        def line_search(base, target, step):
            return run_line_search(
                args, space, fast_reward, train_prompts, search_rollout, base, target,
                step=step, rank=rank, world=world, device=device, seed_prefix="fs", latent_dtype=torch.float32,
            )

        completed = 0
        for step in range(1, args.max_steps + 1):
            stop_now = stop_requested(args, device, primary)
            if not is_multi_sync and stop_now:
                break

            active_bin, active_names = schedule[(step - 1) % len(schedule)]
            space.set_active_parameters(active_names, active_bin=active_bin)
            prefix_cutoff = compute_prefix_cutoff(
                space,
                time_bins=args.time_bins,
                enable_prefix_sharing=(not args.no_prefix_sharing and args.time_bin_split),
            )

            n_dirs = args.directions
            n_cands = 2 * n_dirs
            dirs_gpu = sample_directions(space, args.seed, step, n_dirs, device)
            cols = build_step_columns(
                train_prompts, seed=args.seed, step=step,
                prompts_per_step=args.prompts_per_step, n_panels=args.n_panels, seed_prefix="fs-",
            )
            n_cols = len(cols)
            col_latents_cpu = [initial_latent(lat_s) for _, lat_s in cols]
            my_tasks, unique_cands, can_share = plan_rank_work(
                n_cols=n_cols, n_cands=n_cands, rank=rank, world=world, prefix_cutoff=prefix_cutoff,
            )

            probe_idx = select_fewstep_probe_indices(FOUR_STEP_SIGMAS, args.time_bins, active_bin)
            probe = FewStepDriftProbe(
                pipe.transformer, encoder, probe_indices=probe_idx, autocast_dtype=autocast_dtype,
            )
            steering.clear_population_weights()
            probe_col = rank % n_cols
            probe.capture_and_anchor(cols[probe_col][0], col_latents_cpu[probe_col])

            comp_mats = {
                k: torch.zeros((n_cands, n_cols), device=device, dtype=torch.float32)
                for k in ("hpsv2", "pickscore", "clipscore")
            }
            obs = torch.zeros((n_cands, n_cols), device=device, dtype=torch.float32)
            hf_ratio_mat = torch.zeros((n_cands, n_cols), device=device, dtype=torch.float32)
            mse_mat = torch.zeros((n_cands, n_cols), device=device, dtype=torch.float32)

            tr_eval = compiled_tr if compiled_tr is not None else pipe.transformer
            k_scale = 1.0 if args.no_auto_scale_k else math.sqrt(2.0 / max(len(space.active_params), 1))
            bin_sig_mult = bin_sigma_scales[active_bin] if (bin_sigma_scales and active_bin is not None) else 1.0
            step_sigma = state["sigma"] * k_scale * bin_sig_mult

            ref_x0_cols = None
            ref_hf_cols = None
            use_ref_reg = (args.ref_kl_beta > 0.0 or args.ref_hf_beta > 0.0)
            if use_ref_reg and my_tasks:
                # Reuse each reference latent across all candidate directions.
                saved_cur_p = {n: p.detach().clone() for n, p in steering.parameters}
                for _, p in steering.parameters:
                    p.zero_()
                steering.clear_population_weights()
                u_col_all = sorted({col for col, _ in my_tasks})
                ref_x0_cols = {}
                ref_hf_cols = {}
                with torch.inference_mode():
                    for rs in range(0, len(u_col_all), args.rollout_batch_size):
                        r_chunk = u_col_all[rs : rs + args.rollout_batch_size]
                        r_prompts = [cols[ci][0] for ci in r_chunk]
                        r_latents = torch.stack([col_latents_cpu[ci] for ci in r_chunk])
                        _, r_lat = fewstep_rollout_to_01(
                            pipe.transformer, pipe.vae, encoder, r_prompts, r_latents,
                            steering=steering, cand_idx=None, autocast_dtype=autocast_dtype,
                            return_latents=True, decode=False,
                        )
                        r_hf = latent_hf_std(r_lat)
                        for rbi, ci in enumerate(r_chunk):
                            ref_x0_cols[ci] = r_lat[rbi]
                            ref_hf_cols[ci] = float(r_hf[rbi].item())
                for n, p in steering.parameters:
                    p.copy_(saved_cur_p[n])

            ref_mse_sum = 0.0
            ref_hf_ratio_sum = 0.0
            ref_stat_n = 0
            if my_tasks:
                with apply_population_directions(pipe.transformer, space, dirs_gpu, step_sigma, cand_indices=None):
                    if prefix_cutoff is not None and can_share and ref_x0_cols is None:
                        unique_col_ids = sorted({col for col, _ in my_tasks})
                        u_prompts = [cols[ci][0] for ci in unique_col_ids]
                        u_latents = torch.stack([col_latents_cpu[ci] for ci in unique_col_ids])
                        imgs_01 = fewstep_rollout_with_prefix_sharing(
                            pipe.transformer, pipe.vae, encoder, u_prompts, u_latents,
                            steering=steering, prefix_cutoff=prefix_cutoff, batch_img=args.rollout_batch_size,
                            cand_ids=unique_cands, autocast_dtype=autocast_dtype, transformer_override=tr_eval,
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
                            c_latents = torch.stack([col_latents_cpu[ci] for ci, _ in chunk])
                            c_idx = torch.tensor([cid for _, cid in chunk], device=device, dtype=torch.long)
                            if ref_x0_cols is not None:
                                imgs_01, cand_lats = fewstep_rollout_to_01(
                                    pipe.transformer, pipe.vae, encoder, c_prompts, c_latents,
                                    steering=steering, cand_idx=c_idx, autocast_dtype=autocast_dtype,
                                    transformer_override=tr_eval, return_latents=True,
                                )
                                cand_hf_stds = latent_hf_std(cand_lats) if args.ref_hf_beta > 0.0 else None
                            else:
                                imgs_01 = fewstep_rollout_to_01(
                                    pipe.transformer, pipe.vae, encoder, c_prompts, c_latents,
                                    steering=steering, cand_idx=c_idx, autocast_dtype=autocast_dtype,
                                    transformer_override=tr_eval,
                                )
                                cand_lats = None
                                cand_hf_stds = None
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
            if not torch.all(obs == 1.0):
                raise RuntimeError(f"Missing candidate observation at step {step}")

            cand_pen_vec = None
            if use_ref_reg and args.ref_hf_batch_mean:
                cand_mean_mse = mse_mat.double().mean(dim=1)
                cand_mean_hf = hf_ratio_mat.double().mean(dim=1)
                cand_pen_vec = mse_penalty_tensor(
                    cand_mean_mse, args.ref_kl_beta, args.ref_mse_ceil
                ) + hf_ratio_penalty_tensor(
                    cand_mean_hf, args.ref_hf_beta, args.ref_hf_floor, args.ref_hf_ceil
                )

            acc_rms, drift_mean, drift_max, diag = optimizer_step(
                args, space, state, probe, dirs_gpu, comp_mats,
                sigma=step_sigma, penalty=cand_pen_vec, ema=eb_ema_cos[active_bin], momentum=mom_buf,
                update_scale=1.0 if args.decouple_update_k_scale else k_scale,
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
                if args.swa_window > 1 and (should_sync or (not is_multi_sync and args.lookahead_every <= 0)):
                    swa_buf.append(clone_state(space.center))
                rec = {
                    "step": step, "active_bin": active_bin, "active_params": len(active_names),
                    "prefix_cutoff": prefix_cutoff, "step_sigma": step_sigma,
                    "accepted_update": acc_rms > 0.0, "update_rms": acc_rms,
                    "drift_mean": drift_mean, "drift_max": drift_max,
                    "ref_mse_mean": (ref_mse_sum / ref_stat_n) if ref_stat_n > 0 else 0.0,
                    "ref_hf_std_ratio": (ref_hf_ratio_sum / ref_stat_n) if (ref_stat_n > 0 and args.ref_hf_beta > 0.0) else 1.0,
                    **diag,
                }
                log_jsonl(args.output / "metrics.jsonl", rec)
                if step == 1 or step % 5 == 0:
                    rew_mean = diag["rollout_hps_mean"] + diag["rollout_pick_mean"] + diag["rollout_clip_mean"]
                    print(
                        f"[Step {step:4d}] bin={active_bin} prefix={prefix_cutoff} "
                        f"acc={acc_rms:.4f} drift={drift_mean:.4f}/{drift_max:.4f} "
                        f"rew={rew_mean:.4f}",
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
