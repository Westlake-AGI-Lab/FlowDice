"""FlowDice reward components adapted from NVlabs/DiffusionNFT (cbb14f8)."""
import os

import torch
import torch.nn as nn
from PIL import Image


def _pil(images):
    return [Image.fromarray(im.permute(1, 2, 0).numpy()) for im in images]


class HPSv2Scorer(nn.Module):
    def __init__(self, ckpt_dir, device):
        super().__init__()
        from hpsv2.src.open_clip import create_model, get_tokenizer

        self.device = device
        model = create_model(
            "ViT-H-14",
            os.path.join(ckpt_dir, "open_clip_pytorch_model.bin"),
            precision="amp",
            device=device,
            jit=False,
            force_quick_gelu=False,
            force_custom_text=False,
            force_patch_dropout=False,
            force_image_size=None,
            pretrained_image=False,
            output_dict=True,
        )

        checkpoint = torch.load(os.path.join(ckpt_dir, "HPS_v2.1_compressed.pt"), map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
        self.model = model.to(device).eval()
        self.processor = get_tokenizer("ViT-H-14")
        size = model.visual.image_size
        self.image_size = size[0] if isinstance(size, tuple) else size
        mean = getattr(model.visual, "image_mean", None) or (0.48145466, 0.4578275, 0.40821073)
        std = getattr(model.visual, "image_std", None) or (0.26862954, 0.26130258, 0.27577711)
        self.mean = torch.tensor(mean, device=device, dtype=torch.float32).reshape(1, -1, 1, 1)
        self.std = torch.tensor(std, device=device, dtype=torch.float32).reshape(1, -1, 1, 1)

    def preprocess(self, images):
        from torchvision.transforms import InterpolationMode, functional as transforms

        size = [self.image_size, self.image_size]
        resized = transforms.resize(images, size, interpolation=InterpolationMode.BICUBIC, antialias=True)
        return (resized - self.mean) / self.std

    @torch.no_grad()
    def forward(self, images, prompts):
        image = self.preprocess(images.to(self.device, dtype=torch.float32))
        text = self.processor(prompts).to(self.device)
        output = self.model(image, text)
        return (output["image_features"] @ output["text_features"].T).diagonal().contiguous()


class PickScore(nn.Module):
    def __init__(self, ckpt_dir, device):
        super().__init__()
        from transformers import AutoModel, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(os.path.join(ckpt_dir, "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"))
        self.model = AutoModel.from_pretrained(os.path.join(ckpt_dir, "yuvalkirstain/PickScore_v1")).eval().to(device)

    @torch.no_grad()
    def forward(self, images, prompts):
        kw = dict(padding=True, truncation=True, max_length=77, return_tensors="pt")
        image_inputs = {k: v.to(self.device) for k, v in self.processor(images=_pil(images), **kw).items()}
        text_inputs = {k: v.to(self.device) for k, v in self.processor(text=prompts, **kw).items()}
        image_embs = self.model.get_image_features(**image_inputs)
        image_embs = image_embs / image_embs.norm(p=2, dim=-1, keepdim=True)
        text_embs = self.model.get_text_features(**text_inputs)
        text_embs = text_embs / text_embs.norm(p=2, dim=-1, keepdim=True)
        return (self.model.logit_scale.exp() * (text_embs @ image_embs.T)).diag() / 26


class ClipScore(nn.Module):
    def __init__(self, ckpt_dir, device):
        super().__init__()
        import torchvision.transforms as T
        from transformers import CLIPModel, CLIPProcessor

        path = os.path.join(ckpt_dir, "openai/clip-vit-large-patch14")
        self.device = device
        self.model = CLIPModel.from_pretrained(path).eval().to(device)
        self.processor = CLIPProcessor.from_pretrained(path)
        config = self.processor.image_processor.to_dict()
        size = config["size"]["shortest_edge"]
        crop = config["crop_size"]
        self.tform = T.Compose([
            T.Resize(size),
            T.CenterCrop((crop["height"], crop["width"])),
            T.Normalize(mean=self.processor.image_processor.image_mean, std=self.processor.image_processor.image_std),
        ])

    @torch.no_grad()
    def forward(self, images, prompts):
        texts = self.processor(text=prompts, padding="max_length", truncation=True, return_tensors="pt").to(self.device)
        pixels = self.tform(images.float() / 255.0).to(self.device)
        return self.model(pixel_values=pixels, **texts).logits_per_image.diagonal() / 100


class RewardModels:
    """Load the same three reward models for training and evaluation."""

    def __init__(self, ckpt_dir, device):
        self.hps = HPSv2Scorer(ckpt_dir, device)
        self.pick = PickScore(ckpt_dir, device)
        self.clip = ClipScore(ckpt_dir, device)

    @torch.inference_mode()
    def score_components(self, pixels: torch.Tensor, prompts: list[str]):
        """Score the uint8 NCHW batch saved by the evaluator."""
        if not prompts or pixels.shape[0] != len(prompts):
            raise ValueError("Invalid reward batch")
        pick = self.pick(pixels, prompts).float().cpu()
        hps = self.hps(pixels.float() / 255.0, prompts).float().cpu()
        clip = self.clip(pixels, prompts).float().cpu()
        scores = {"pickscore": pick, "hpsv2": hps, "clipscore": clip, "combined": pick + hps + clip}
        if not all(torch.isfinite(v).all() for v in scores.values()):
            raise ValueError("Nonfinite reward")
        return scores
