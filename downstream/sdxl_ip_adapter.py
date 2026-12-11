"""Cross-modal image generation via SDXL + IP-Adapter (ViT-H/14) with optional AudioCLIP MLP bridge.

Consumes 1024-d pooled embeddings directly from:
- ImageBind (vision or audio): native laion/CLIP-ViT-H-14 space, zero-shot compatible with
  ``h94/IP-Adapter`` (``sdxl_models/ip-adapter_sdxl_vit-h.safetensors``).
- AudioCLIP (vision or audio): projected into ViT-H/14 space via a frozen ``EmbeddingMLPProjector``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F

from downstream.projectors import EmbeddingMLPProjector, load_projector


def prepare_ip_adapter_embeds(
    emb_1024: Tensor,
    *,
    target_norm: float = 20.0,
    projector: Optional[EmbeddingMLPProjector] = None,
    do_classifier_free_guidance: bool = True,
) -> List[Tensor]:
    """Format pooled 1024-d embeddings for diffusers SDXL IP-Adapter (ViT-H/14).

    Args:
        emb_1024: Embedding tensor of shape ``[B, 1024]`` or ``[1024]``.
        target_norm: Expected unnormalized OpenCLIP ViT-H/14 vector norm (~20.0).
        projector: Optional trained ``EmbeddingMLPProjector`` (required for AudioCLIP).
        do_classifier_free_guidance: If True, prepends zero unconditional embeddings so the
            returned tensor has shape ``[2 * B, 1, 1024]`` for CFG.

    Returns:
        Single-element list matching diffusers ``ip_adapter_image_embeds`` convention.
    """
    if emb_1024.ndim == 1:
        emb_1024 = emb_1024.unsqueeze(0)
    if emb_1024.ndim != 2 or emb_1024.shape[-1] != 1024:
        raise ValueError(f"Expected [B, 1024] embeddings, got {tuple(emb_1024.shape)}")

    emb = emb_1024.float()
    if projector is not None:
        with torch.no_grad():
            emb = projector(emb)

    emb = F.normalize(emb, dim=-1) * float(target_norm)
    pos = emb.unsqueeze(1)  # [B, 1, 1024]
    if do_classifier_free_guidance:
        neg = torch.zeros_like(pos)
        return [torch.cat([neg, pos], dim=0)]  # [2*B, 1, 1024]
    return [pos]


class SDXLIPAdapterGenerator:
    """Wrapper around diffusers SDXL / SDXL-Turbo + IP-Adapter (ViT-H/14)."""

    def __init__(
        self,
        base_model: str = "stabilityai/stable-diffusion-xl-base-1.0",
        ip_adapter_repo: str = "h94/IP-Adapter",
        ip_adapter_subfolder: str = "sdxl_models",
        ip_adapter_weight: str = "ip-adapter_sdxl_vit-h.safetensors",
        ip_adapter_scale: float = 1.0,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        cpu_offload: bool = False,
        projector_ckpt: Optional[str | Path] = None,
    ) -> None:
        from diffusers import StableDiffusionXLPipeline

        self.device = device
        self.dtype = dtype
        load_kwargs = {"torch_dtype": dtype, "use_safetensors": True}
        if dtype == torch.float16:
            try:
                self.pipe = StableDiffusionXLPipeline.from_pretrained(
                    base_model, variant="fp16", **load_kwargs
                )
            except Exception:
                self.pipe = StableDiffusionXLPipeline.from_pretrained(base_model, **load_kwargs)
        else:
            self.pipe = StableDiffusionXLPipeline.from_pretrained(base_model, **load_kwargs)
        try:
            # Skip loading the 3.7 GB CLIP image_encoder since we pass precomputed ip_adapter_image_embeds
            self.pipe.load_ip_adapter(
                ip_adapter_repo,
                subfolder=ip_adapter_subfolder,
                weight_name=ip_adapter_weight,
                image_encoder_folder=None,
            )
        except TypeError:
            self.pipe.load_ip_adapter(
                ip_adapter_repo,
                subfolder=ip_adapter_subfolder,
                weight_name=ip_adapter_weight,
            )
        self.pipe.set_ip_adapter_scale(ip_adapter_scale)
        if hasattr(self.pipe, "enable_vae_tiling"):
            self.pipe.enable_vae_tiling()
        elif hasattr(self.pipe, "vae") and hasattr(self.pipe.vae, "enable_tiling"):
            self.pipe.vae.enable_tiling()
        if hasattr(self.pipe, "vae") and hasattr(self.pipe.vae, "enable_slicing"):
            self.pipe.vae.enable_slicing()
        if cpu_offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(device)

        self.projector = load_projector(projector_ckpt, device=device) if projector_ckpt else None

    @torch.no_grad()
    def generate(
        self,
        emb_1024: Tensor,
        *,
        prompt: str = "",
        negative_prompt: str = "blurry, low quality, distorted, watermark",
        num_inference_steps: int = 25,
        guidance_scale: float = 5.0,
        target_norm: float = 20.0,
        seed: int = 0,
    ):
        do_cfg = guidance_scale > 1.0
        ip_embeds = prepare_ip_adapter_embeds(
            emb_1024.to(self.device),
            target_norm=target_norm,
            projector=self.projector,
            do_classifier_free_guidance=do_cfg,
        )
        ip_embeds = [t.to(device=self.device, dtype=self.dtype) for t in ip_embeds]
        gen = torch.Generator(device=self.device).manual_seed(seed)
        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt if do_cfg else None,
            ip_adapter_image_embeds=ip_embeds,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=gen,
        )
        return result.images[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate images from 1024-d embeddings via SDXL + IP-Adapter ViT-H.")
    parser.add_argument("--embeddings", required=True, help="Path to .npy embeddings [N, 1024]")
    parser.add_argument("--out_dir", required=True, help="Directory to save generated PNGs and manifest.json")
    parser.add_argument("--base_model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--projector_ckpt", default=None, help="Optional AudioCLIP->ViT-H MLP checkpoint .pt")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--ip_scale", type=float, default=1.0)
    parser.add_argument("--target_norm", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cpu_offload", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    embs = torch.from_numpy(np.load(args.embeddings)).float()
    if args.limit is not None:
        embs = embs[: args.limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    generator = SDXLIPAdapterGenerator(
        base_model=args.base_model,
        ip_adapter_scale=args.ip_scale,
        device=device,
        dtype=dtype,
        cpu_offload=args.cpu_offload,
        projector_ckpt=args.projector_ckpt,
    )

    manifest = []
    for idx in range(embs.shape[0]):
        img_path = out_dir / f"gen_{idx:03d}.png"
        if not img_path.is_file():
            img = generator.generate(
                embs[idx],
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale,
                target_norm=args.target_norm,
                seed=args.seed + idx,
            )
            img.save(img_path)
            if device == "cuda":
                torch.cuda.empty_cache()
        manifest.append({"index": idx, "image_path": str(img_path)})

    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Generated {len(manifest)} images into {out_dir}")


if __name__ == "__main__":
    main()
