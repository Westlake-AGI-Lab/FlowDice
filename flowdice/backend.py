from __future__ import annotations

import gc

import torch

from flowdice.prompt_cache import build_shared_cache, cache_ready


class SD3Backend:
    def __init__(self, cfg, device, prompts):
        from diffusers import StableDiffusion3Pipeline

        self.cfg, self.device = cfg, device
        self.dtype = getattr(torch, cfg["dtype"])

        self.prompts = prompts
        embedding_cfg = dict(cfg, guidance_scale=max(cfg["guidance_scale"], cfg.get("ls_cfg", 1.0)))
        cached = cache_ready(embedding_cfg, prompts)
        optional = (
            {
                "text_encoder": None, "text_encoder_2": None, "text_encoder_3": None,
                "tokenizer": None, "tokenizer_2": None, "tokenizer_3": None,
            }
            if cached
            else {}
        )
        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            cfg["model"],
            torch_dtype=torch.float32,
            local_files_only=cfg.get("offline", True),
            **optional,
        )
        for name in ("text_encoder", "text_encoder_2", "text_encoder_3", "transformer", "vae"):
            module = getattr(self.pipe, name)
            if module is not None:
                module.to(dtype=self.dtype).eval().requires_grad_(False)
        self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.cache = build_shared_cache(self.pipe, embedding_cfg, device, prompts)
        self.pipe.text_encoder = self.pipe.text_encoder_2 = self.pipe.text_encoder_3 = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def embeds(self, prompts):
        return [
            torch.cat([self.cache[p][i] for p in prompts]).to(self.device)
            if self.cache[prompts[0]][i] is not None
            else None
            for i in range(4)
        ]
