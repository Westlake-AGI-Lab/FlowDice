"""Generate and score DrawBench images for a trained FlowDice adapter."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image
import torch
import torch.distributed as dist

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flowdice.rewards import RewardModels
from flowdice.rollout_engine import initial_latent, rollout_latents_to_01
from flowdice.steering_modules import load_adapter
from flowdice.training import atomic_write_json, barrier_if_dist, setup_distributed

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_drawbench_txt_dedup(path: Path, n_prompts: int) -> list[str]:
    seen, out = set(), []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out[:n_prompts]


def load_drawbench_csv(path: Path, n_prompts: int) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [row["Prompts"] for row in csv.DictReader(f)][:n_prompts]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a FlowDice adapter on DrawBench.")
    p.add_argument("--track", choices=["fewstep", "multistep"], required=True)
    p.add_argument("--ckpt", type=Path, required=True, help="Trained FlowDice checkpoint")
    p.add_argument("--model", type=str, default="stabilityai/stable-diffusion-3.5-medium")
    p.add_argument("--cold-start-lora", type=Path, default=None, help="AC-DMD cold-start LoRA (required for fewstep).")
    p.add_argument("--reward-ckpts", type=Path, required=True, help="Directory holding HPSv2.1, PickScore, and CLIP weights.")
    p.add_argument("--text-cache", type=Path, default=None, help="Shared text embedding cache directory (multistep).")
    p.add_argument("--drawbench-txt", type=Path, default=REPO_ROOT / "dataset" / "drawbench" / "test.txt")
    p.add_argument("--drawbench-csv", type=Path, default=REPO_ROOT / "dataset" / "drawbench" / "test.csv")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n-prompts", type=int, default=200)
    p.add_argument("--seeds", required=True, help="Comma-separated generation seeds")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--steps", type=int, default=40, help="Euler evaluation steps for multistep track (default: 40).")
    p.add_argument("--guidance-scale", type=float, default=4.5, help="CFG scale for multistep track (default: 4.5).")
    p.add_argument("--offline", action="store_true", help="Set local_files_only=True when loading pretrained models.")
    args = p.parse_args(argv)
    if args.track == "fewstep" and args.cold_start_lora is None:
        p.error("--cold-start-lora is required for the four-step model")
    if min(args.batch_size, args.n_prompts, args.steps) < 1:
        p.error("Batch size, prompt count and step count must be positive")
    try:
        args.seeds = [int(value) for value in args.seeds.split(",")]
    except ValueError:
        p.error("--seeds must contain comma-separated integers")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("--seeds must be unique")
    return args


def build_sampler(args, device, prompts):
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    meta = checkpoint["meta"]
    adapter = {
        "time_bins": meta.get("time_bins", 1),
        "svf_rank": meta["svf_rank"],
        "svf_targets": tuple(meta["svf_targets"]),
        "svf_mix_rank": meta.get("svf_mix_rank", 0),
        "svf_blk_size": meta.get("svf_blk_size", 0),
        "clean_tail_taper": meta.get("clean_tail_taper"),
    }
    if args.track == "fewstep":
        from diffusers import StableDiffusion3Pipeline
        from flowdice.fewstep_rollout import FewStepPromptEncoder, fewstep_rollout_to_01, merge_cold_start_lora
        from flowdice.fewstep_steering import SD3FewStepSteering

        pipe = StableDiffusion3Pipeline.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, local_files_only=args.offline
        ).to(device)
        for mod in (pipe.transformer, pipe.vae, pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3):
            if mod is not None:
                mod.eval().requires_grad_(False)
        merge_cold_start_lora(pipe.transformer, args.cold_start_lora)
        encoder = FewStepPromptEncoder(
            [pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3],
            [pipe.tokenizer, pipe.tokenizer_2, pipe.tokenizer_3],
            device,
        )
        steering = SD3FewStepSteering(pipe.transformer, device, **adapter)

        def sample(batch, latents):
            return fewstep_rollout_to_01(
                pipe.transformer, pipe.vae, encoder, batch, latents, steering=steering, cand_idx=None,
            )

    else:
        from flowdice.backend import SD3Backend
        from flowdice.steering_modules import SD3Steering

        config = {
            "model": args.model,
            "dtype": meta.get("model_dtype", "bfloat16"),
            "guidance_scale": args.guidance_scale,
            "embedding_cache_dir": str(args.text_cache or args.output / "text_cache"),
            "offline": args.offline,
            "max_sequence_length": 128,
        }
        backend = SD3Backend(config, device, prompts)
        steering = SD3Steering(
            backend, device, **adapter,
            time_cutoff=meta.get("time_cutoff", 0.75),
            svf_cond_only=meta.get("svf_cond_only", False),
            svf_uncond_scale=meta.get("svf_uncond_scale", 1.0),
        )

        def sample(batch, latents):
            return rollout_latents_to_01(
                backend, batch, args.steps, args.guidance_scale, latents.to(device),
                steering=steering, cand_idx=None,
            )

    load_adapter(steering, checkpoint["center"])
    return sample


def generation_seed(track, prompt, seed):
    if track == "fewstep":
        offset = int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:4], "big")
        return (offset + seed) % (2**31)
    return seed


@torch.inference_mode()
def main(argv=None):
    args = parse_args(argv)
    if args.track == "fewstep":
        prompts = load_drawbench_txt_dedup(args.drawbench_txt, args.n_prompts)
    else:
        prompts = load_drawbench_csv(args.drawbench_csv, args.n_prompts)
    if not prompts:
        raise ValueError("Empty evaluation prompt set")

    rank, world, _, device = setup_distributed()
    try:
        sample = build_sampler(args, device, prompts)
        rewards = RewardModels(args.reward_ckpts, device)
        img_dir = args.output / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        records = []
        items = [(i, seed) for i in range(rank, len(prompts), world) for seed in args.seeds]
        for start in range(0, len(items), args.batch_size):
            chunk = items[start : start + args.batch_size]
            batch = [prompts[i] for i, _ in chunk]
            latents = torch.stack([
                initial_latent(generation_seed(args.track, prompts[i], seed)) for i, seed in chunk
            ])
            images = sample(batch, latents)
            pixels = (images.float() * 255).round().clamp(0, 255).to(torch.uint8).cpu()
            scores = rewards.score_components(pixels, batch)
            for row, (i, seed) in enumerate(chunk):
                filename = f"prompt{i:03d}-seed{seed}.png" if args.track == "fewstep" else f"{i:03d}_s{seed}.png"
                Image.fromarray(pixels[row].permute(1, 2, 0).numpy()).save(img_dir / filename)
                values = {key: float(score[row]) for key, score in scores.items()}
                records.append({"pi": i, "seed": seed, **values, "pickscore_raw": values["pickscore"] * 26})

        score_dir = args.output / "scores"
        atomic_write_json(score_dir / f"rank{rank:02d}.json", {"items": records})
        barrier_if_dist()
        if rank == 0:
            all_items = []
            for worker in range(world):
                result = json.loads((score_dir / f"rank{worker:02d}.json").read_text(encoding="utf-8"))
                all_items.extend(result["items"])
            keys = ("hpsv2", "pickscore", "pickscore_raw", "clipscore", "combined")
            summary = {
                "track": args.track,
                "ckpt": str(args.ckpt),
                "n_images": len(all_items),
                "means": {k: sum(item[k] for item in all_items) / len(all_items) for k in keys},
            }
            atomic_write_json(args.output / "summary.json", summary)
            print(json.dumps(summary, indent=2), flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
