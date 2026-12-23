"""Batched GPU reward scoring with cached text features."""
from __future__ import annotations

import torch
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF


class FastReward:
    """Cache reward text features and preprocess rollout tensors on device."""

    def __init__(self, ckpt_dir, device: torch.device, *, amp_dtype: torch.dtype = torch.bfloat16):
        from flowdice.rewards import RewardModels

        models = RewardModels(ckpt_dir, device)
        self.device = device
        self.amp_dtype = amp_dtype
        self.pick_fn = models.pick
        self.clip_fn = models.clip
        self.hps = models.hps

        pick_ip = self.pick_fn.processor.image_processor
        self.pick_mean = torch.tensor(pick_ip.image_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.pick_std = torch.tensor(pick_ip.image_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.pick_size = pick_ip.size.get("shortest_edge", 224) if isinstance(pick_ip.size, dict) else int(pick_ip.size)

        clip_ip = self.clip_fn.processor.image_processor
        self.clip_mean = torch.tensor(clip_ip.image_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.clip_std = torch.tensor(clip_ip.image_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.clip_size = clip_ip.size["shortest_edge"]

        self._text_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._pick_logit_scale = self.pick_fn.model.logit_scale.exp().detach().float()
        self._clip_logit_scale = self.clip_fn.model.logit_scale.exp().detach().float()

    @torch.inference_mode()
    def _encode_prompts(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        missing = [p for p in dict.fromkeys(prompts) if p not in self._text_cache]
        for start in range(0, len(missing), 64):
            chunk = missing[start : start + 64]
            hps_tok = self.hps.processor(chunk).to(self.device)
            hps_emb = self.hps.model.encode_text(hps_tok, normalize=True).float()

            kw = dict(padding=True, truncation=True, max_length=77, return_tensors="pt")
            pick_tok = {k: v.to(self.device) for k, v in self.pick_fn.processor(text=chunk, **kw).items()}
            pick_emb = self.pick_fn.model.get_text_features(**pick_tok).float()
            pick_emb = pick_emb / pick_emb.norm(p=2, dim=-1, keepdim=True)

            clip_tok = self.clip_fn.processor(
                text=chunk, padding="max_length", truncation=True, return_tensors="pt"
            ).to(self.device)
            clip_emb = self.clip_fn.model.get_text_features(**clip_tok).float()
            clip_emb = clip_emb / clip_emb.norm(p=2, dim=-1, keepdim=True)

            for idx, prompt in enumerate(chunk):
                self._text_cache[prompt] = (hps_emb[idx], pick_emb[idx], clip_emb[idx])

        hps_t = torch.stack([self._text_cache[p][0] for p in prompts])
        pick_t = torch.stack([self._text_cache[p][1] for p in prompts])
        clip_t = torch.stack([self._text_cache[p][2] for p in prompts])
        return hps_t, pick_t, clip_t

    @torch.inference_mode()
    def score_tensor(
        self,
        images_01: torch.Tensor,
        prompts: list[str],
        *,
        batch_size: int = 32,
        quantize_uint8: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Score [N, 3, H, W] float tensor in [0, 1] directly on GPU."""
        if images_01.shape[0] != len(prompts):
            raise ValueError("Image and prompt counts must match")
        if quantize_uint8:
            x = (images_01 * 255.0).round().clamp(0, 255) / 255.0
        else:
            x = images_01.clamp(0.0, 1.0)
        hps_t, pick_t, clip_t = self._encode_prompts(prompts)

        hps_out, pick_out, clip_out = [], [], []
        n = x.shape[0]
        use_amp = self.amp_dtype != torch.float32 and self.device.type == "cuda"
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = x[start:end].float()
            with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=use_amp):
                x_hps = self.hps.preprocess(xb)
                hps_im = self.hps.model.encode_image(x_hps, normalize=True).float()
                hps_out.append((hps_im * hps_t[start:end]).sum(dim=-1))

                x_pick = TF.resize(
                    xb, [self.pick_size, self.pick_size], interpolation=InterpolationMode.BICUBIC, antialias=True
                )
                x_pick = (x_pick - self.pick_mean) / self.pick_std
                pick_im = self.pick_fn.model.get_image_features(pixel_values=x_pick).float()
                pick_im = pick_im / pick_im.norm(p=2, dim=-1, keepdim=True)
                pick_out.append((self._pick_logit_scale * (pick_im * pick_t[start:end]).sum(dim=-1)) / 26.0)

                x_clip = TF.resize(
                    xb, [self.clip_size, self.clip_size], interpolation=InterpolationMode.BILINEAR, antialias=True
                )
                x_clip = (x_clip - self.clip_mean) / self.clip_std
                clip_im = self.clip_fn.model.get_image_features(pixel_values=x_clip).float()
                clip_im = clip_im / clip_im.norm(p=2, dim=-1, keepdim=True)
                clip_out.append((self._clip_logit_scale * (clip_im * clip_t[start:end]).sum(dim=-1)) / 100.0)

        hps_s = torch.cat(hps_out)
        pick_s = torch.cat(pick_out)
        clip_s = torch.cat(clip_out)
        return {
            "hpsv2": hps_s,
            "pickscore": pick_s,
            "clipscore": clip_s,
            "combined": hps_s + pick_s + clip_s,
        }
