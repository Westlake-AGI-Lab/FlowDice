"""Shared, bit-exact, disk-backed frozen text embeddings; never model weights."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def cache_identity(cfg, prompts):
    value = {
        k: cfg.get(k)
        for k in ("model", "dtype", "guidance_scale", "max_sequence_length")
    }
    value["prompts"] = sorted(set(prompts))
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def stored_identity(path):
    manifest = Path(path) / "manifest.json"
    return json.loads(manifest.read_text())["identity"] if manifest.is_file() else None


def cache_location(cfg, prompts):
    """The root holds the first cache; another model/prompt set gets its own subdirectory."""
    root = Path(cfg["embedding_cache_dir"])
    identity = cache_identity(cfg, prompts)
    if stored_identity(root) in (None, identity):
        return root, identity
    return root / identity[:16], identity


def cache_ready(cfg, prompts):
    path, identity = cache_location(cfg, prompts)
    return stored_identity(path) == identity


def pack(tensor):
    value = tensor.detach().contiguous().cpu()
    return (
        value.view(torch.int16).numpy() if value.element_size() == 2 else value.numpy()
    )


def unpack(value, dtype):
    tensor = torch.from_numpy(np.array(value, copy=True))
    return tensor.view(getattr(torch, dtype))


class SharedPromptCache:
    def __init__(self, path, prompts):
        self.path = Path(path)
        self.meta = json.loads((self.path / "manifest.json").read_text())
        self.index = {p: i for i, p in enumerate(sorted(set(prompts)))}
        self.arrays = [
            np.load(self.path / f"embed_{i}.npy", mmap_mode="r") if item else None
            for i, item in enumerate(self.meta["embeddings"])
        ]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, prompt):
        index = self.index[prompt]
        return tuple(
            unpack(
                array[index : index + 1] if i in (0, 2) else array[:1], item["dtype"]
            )
            if item
            else None
            for i, (array, item) in enumerate(zip(self.arrays, self.meta["embeddings"]))
        )


def build_shared_cache(pipe, cfg, device, prompts):
    unique = sorted(set(prompts))
    path, identity = cache_location(cfg, unique)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1

    def barrier():
        if world > 1:
            dist.barrier()

    if stored_identity(path) == identity:
        return SharedPromptCache(path, unique)
    if rank == 0:
        path.mkdir(parents=True, exist_ok=True)
    barrier()

    def encode(batch):
        return pipe.encode_prompt(
            prompt=batch,
            prompt_2=None,
            prompt_3=None,
            negative_prompt=[""] * len(batch),
            device=device,
            do_classifier_free_guidance=cfg["guidance_scale"] > 1,
            max_sequence_length=cfg.get("max_sequence_length", 256),
        )

    with torch.inference_mode():
        first = encode(unique[:1])
        metadata = {"identity": identity, "prompt_count": len(unique), "embeddings": []}
        for i, value in enumerate(first):
            item = (
                {"dtype": str(value.dtype).split(".")[-1]}
                if value is not None
                else None
            )
            metadata["embeddings"].append(item)
            if rank == 0 and item:
                encoded = pack(value)
                shape = (len(unique) if i in (0, 2) else 1, *encoded.shape[1:])
                mapped = np.lib.format.open_memmap(
                    path / f"embed_{i}.npy", mode="w+", dtype=encoded.dtype, shape=shape
                )
                if i in (1, 3):
                    mapped[:] = encoded
                mapped.flush()
                del mapped
        barrier()
        arrays = [
            np.load(path / f"embed_{i}.npy", mmap_mode="r+")
            if first[i] is not None
            else None
            for i in range(4)
        ]
        size = cfg.get("encode_batch_size", 8)
        processed = 0
        for start in range(rank * size, len(unique), world * size):
            batch = unique[start : start + size]
            values = encode(batch)
            for i in (0, 2):
                arrays[i][start : start + len(batch)] = pack(values[i])
            processed += len(batch)
            if rank == 0 and processed % (size * 32) == 0:
                print(
                    json.dumps(
                        {
                            "event": "embedding_cache_progress",
                            "approx_total_encoded": min(processed * world, len(unique)),
                            "total": len(unique),
                        }
                    ),
                    flush=True,
                )
        for array in arrays:
            if array is not None:
                array.flush()
        del arrays
        barrier()
        if rank == 0:
            tmp = path / "manifest.json.tmp"
            tmp.write_text(json.dumps(metadata, indent=2) + "\n")
            tmp.replace(path / "manifest.json")
        barrier()
    return SharedPromptCache(path, unique)
