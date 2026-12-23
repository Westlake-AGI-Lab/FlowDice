"""Select a step length on fresh training prompts with paired noise."""
from __future__ import annotations

import math
import random

import torch
import torch.distributed as dist

from flowdice.es_engines import seed_for
from flowdice.rollout_engine import initial_latent
from flowdice.training import (
    apply_center_dict,
    hf_ratio_penalty_scalar,
    hf_ratio_penalty_tensor,
    is_dist_active,
    latent_hf_std,
    mse_penalty_scalar,
    mse_penalty_tensor,
    pixel_tv,
    tv_penalty_scalar,
    tv_penalty_tensor,
)


@torch.inference_mode()
def run_line_search(
    args, space, rewards, train_prompts, rollout, base, target, *,
    step, rank, world, device, seed_prefix, latent_dtype, tv_beta=0.0, tv_ceil=0.0,
):
    """Compare candidate adapters on the same prompt and latent pairs across all ranks."""
    rng = random.Random(seed_for(args.seed, f"{seed_prefix}-la-p", step))
    prompts = rng.sample(train_prompts, min(args.ls_prompts, len(train_prompts)))
    indices = list(range(rank, len(prompts), world))
    batch_size = args.rollout_batch_size
    use_tv = tv_beta > 0 and tv_ceil > 0
    use_reference = args.ref_kl_beta > 0 or args.ref_hf_beta > 0 or use_tv
    batches = []
    if use_reference:
        for _, parameter in space.params:
            parameter.zero_()
    for start in range(0, len(indices), batch_size):
        rows = indices[start : start + batch_size]
        batch = [prompts[i] for i in rows]
        latents = torch.stack([
            initial_latent(seed_for(args.seed, f"{seed_prefix}-la-z", step, i)) for i in rows
        ]).to(device=device, dtype=latent_dtype)
        reference = None
        if use_reference:
            images, clean = rollout(batch, latents, decode=use_tv)
            reference = (clean, latent_hf_std(clean), pixel_tv(images) if use_tv else None)
        batches.append((rows, batch, latents, reference))

    delta = {name: target[name] - value for name, value in base.items()}

    def evaluate(alpha):
        apply_center_dict(space, {name: base[name] + alpha * d for name, d in delta.items()})
        metrics = torch.zeros((len(prompts), 8), device=device, dtype=torch.float64)
        for rows, batch, latents, reference in batches:
            images, clean = rollout(batch, latents, decode=True)
            scores = rewards.score_tensor(images, batch, batch_size=batch_size)
            hps, pick, clip = (scores[key].double() for key in ("hpsv2", "pickscore", "clipscore"))
            mse = torch.zeros_like(hps)
            hf_ratio = tv = ref_tv = torch.ones_like(hps)
            penalty = torch.zeros_like(hps)
            if reference is not None:
                ref_clean, ref_hf, ref_pixels = reference
                mse = (clean.float() - ref_clean.float()).square().flatten(1).mean(1).double()
                hf_ratio = latent_hf_std(clean).double() / ref_hf.double().clamp_min(1e-6)
                if use_tv:
                    tv = pixel_tv(images).double()
                    ref_tv = ref_pixels.double().clamp_min(1e-6)
                if not args.ref_hf_batch_mean:
                    penalty = (
                        mse_penalty_tensor(mse, args.ref_kl_beta, args.ref_mse_ceil)
                        + hf_ratio_penalty_tensor(hf_ratio, args.ref_hf_beta, args.ref_hf_floor, args.ref_hf_ceil)
                        + tv_penalty_tensor(tv / ref_tv, tv_beta, tv_ceil)
                    )
            metrics[rows] = torch.stack((hps, pick, clip, mse, hf_ratio, tv, ref_tv, penalty), dim=1)
        if is_dist_active():
            dist.all_reduce(metrics)
        return metrics.unbind(dim=1)

    def summarize(metrics):
        hps, pick, clip, mse, hf_ratio, tv, ref_tv, penalty = metrics
        combined = hps + pick + clip
        weighted = combined if args.ls_unweighted else (
            args.hps_weight * hps + args.pick_weight * pick + args.clip_weight * clip
        )
        mse_mean = mse.mean().item()
        hf_mean = hf_ratio.mean().item()
        tv_ratio = tv.sum().item() / max(ref_tv.sum().item(), 1e-6)
        batch_penalty = 0.0
        if use_reference and args.ref_hf_batch_mean:
            batch_penalty = (
                mse_penalty_scalar(mse_mean, args.ref_kl_beta, args.ref_mse_ceil)
                + hf_ratio_penalty_scalar(hf_mean, args.ref_hf_beta, args.ref_hf_floor, args.ref_hf_ceil)
                + tv_penalty_scalar(tv_ratio, tv_beta, tv_ceil)
            )
        details = {
            "comb": round(combined.mean().item(), 6),
            "hps": round(hps.mean().item(), 6),
            "pick": round(pick.mean().item(), 6),
            "clip": round(clip.mean().item(), 6),
            "ref_mse": round(mse_mean, 6),
            "ref_hf_ratio": round(hf_mean, 6),
            "ref_pen": round(penalty.mean().item() + batch_penalty, 6),
        }
        if use_tv:
            details["ref_pix_tv"] = round(tv_ratio, 4)
        return weighted - penalty, clip.mean().item(), batch_penalty, details

    # Compare paired differences with the previous adapter before rounding any scores.
    previous = summarize(evaluate(0.0))
    base_scores, base_clip, base_penalty, _ = previous
    confidence = {"lcb025": 0.25, "lcb05": 0.5, "lcb10": 1.0}
    best_alpha, best_objective = 0.0, -math.inf
    means, decisions = {}, {}
    for alpha in args.ls_alphas:
        scores, clip, penalty, details = previous if alpha == 0 else summarize(evaluate(alpha))
        mean = scores.mean().item() - penalty
        objective = mean
        if args.ls_rule != "mean":
            diff = scores - base_scores
            se = diff.std().item() / math.sqrt(len(prompts)) if len(prompts) > 1 else 0.0
            objective = diff.mean().item() - confidence[args.ls_rule] * se - (penalty - base_penalty)
        clip_delta = clip - base_clip
        reject = alpha != 0 and args.ls_clip_floor > -0.5 and clip_delta < args.ls_clip_floor
        means[f"{alpha:g}"] = round(mean, 6)
        decisions[f"{alpha:g}"] = {
            **details,
            "dclip": round(clip_delta, 6),
            "clip_rejected": reject,
            "obj": round(objective, 6),
        }
        if not reject and objective > best_objective:
            best_objective, best_alpha = objective, alpha
    return best_alpha, means, decisions
