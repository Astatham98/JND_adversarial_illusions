"""Dual-tier cross-modal audio generation pipelines from ImageBind 1024-d embeddings.

- Tier 1 (Full 100-sample benchmark): Lightweight MLP projector (ImageBind 1024-d ->
  LAION-CLAP 512-d) conditioning ``cvssp/audioldm-m-full`` in a single fast pass (~2s/clip).
- Tier 2 (25-sample zero-shot verification): Seeing-and-Hearing (CVPR 2024) style
  inference-time diffusion latent aligner guiding AudioLDM latents directly with ImageBind
  cosine similarity without any trained bridge.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soundfile as sf
import torch
from torch import Tensor
import torch.nn.functional as F

from downstream.projectors import EmbeddingMLPProjector, load_projector


def project_imagebind_to_clap(
    ib_emb_1024: Tensor,
    projector: EmbeddingMLPProjector,
) -> Tensor:
    """Map [B, 1024] ImageBind embedding to L2-normalized [B, 512] AudioLDM CLAP conditioning."""
    if ib_emb_1024.ndim == 1:
        ib_emb_1024 = ib_emb_1024.unsqueeze(0)
    with torch.no_grad():
        clap = projector(ib_emb_1024.float())
    return F.normalize(clap, dim=-1)


class AudioLDMMLPGenerator:
    """Tier 1: Fast 1-pass AudioLDM generation driven by an ImageBind->CLAP MLP projector."""

    def __init__(
        self,
        projector_ckpt: str | Path,
        repo_id: str = "cvssp/audioldm-m-full",
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        from diffusers import AudioLDMPipeline

        self.device = device
        self.dtype = dtype
        self.projector = load_projector(projector_ckpt, device=device)
        self.pipe = AudioLDMPipeline.from_pretrained(repo_id, torch_dtype=dtype).to(device)

    @torch.no_grad()
    def generate(
        self,
        ib_emb_1024: Tensor,
        *,
        audio_length_in_s: float = 5.0,
        num_inference_steps: int = 50,
        guidance_scale: float = 3.5,
        seed: int = 0,
    ) -> np.ndarray:
        clap_emb = project_imagebind_to_clap(ib_emb_1024.to(self.device), self.projector)
        clap_emb = clap_emb.to(dtype=self.dtype)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        audio = self.pipe(
            prompt_embeds=clap_emb,
            audio_length_in_s=audio_length_in_s,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=gen,
        ).audios[0]
        return np.asarray(audio, dtype=np.float32)


def seeing_and_hearing_guidance_step(
    z_t: Tensor,
    eps_pred: Tensor,
    alpha_bar_t: float,
    target_ib_emb: Tensor,
    decode_latent_to_ib_emb: Callable[[Tensor], Tensor],
    guidance_lr: float = 1.0,
) -> Tensor:
    """Single Seeing-and-Hearing (CVPR '24) diffusion latent aligner update on ``z_t``.

    Estimates ``z_0_hat`` from ``(z_t, eps_pred, alpha_bar_t)``, computes cosine alignment
    between ``decode_latent_to_ib_emb(z_0_hat)`` and ``target_ib_emb``, and returns the
    gradient-guided latent ``z_t_guided``.
    """
    sqrt_ab = float(alpha_bar_t) ** 0.5
    sqrt_one_minus_ab = (1.0 - float(alpha_bar_t)) ** 0.5

    z_var = z_t.detach().clone().requires_grad_(True)
    z_0_hat = (z_var - sqrt_one_minus_ab * eps_pred.detach()) / max(sqrt_ab, 1e-6)
    pred_emb = decode_latent_to_ib_emb(z_0_hat)
    loss = 1.0 - F.cosine_similarity(
        F.normalize(pred_emb, dim=-1),
        F.normalize(target_ib_emb.detach(), dim=-1),
        dim=-1,
    ).mean()
    grad = torch.autograd.grad(loss, z_var)[0]
    grad_norm = grad.norm().clamp_min(1e-8)
    return (z_t.detach() - guidance_lr * (grad / grad_norm)).detach()


class SeeingAndHearingAudioGenerator:
    """Tier 2: Zero-shot ImageBind-guided AudioLDM latent aligner (25-sample verification)."""

    def __init__(
        self,
        imagebind_audio_encoder: Callable[[Tensor], Tensor],
        repo_id: str = "cvssp/audioldm-m-full",
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        from diffusers import AudioLDMPipeline, DDIMScheduler

        self.device = device
        self.dtype = dtype
        self.imagebind_audio_encoder = imagebind_audio_encoder
        self.pipe = AudioLDMPipeline.from_pretrained(repo_id, torch_dtype=dtype).to(device)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

    def _decode_latent_to_waveform(self, z_0: Tensor) -> Tensor:
        mel = self.pipe.vae.decode(z_0 / self.pipe.vae.config.scaling_factor).sample
        # AudioLDM VAE outputs [B, 1, T, 64]
        wav = self.pipe.vocoder(mel.squeeze(1))
        return wav.float()

    def generate(
        self,
        target_ib_emb: Tensor,
        *,
        audio_length_in_s: float = 5.0,
        num_inference_steps: int = 40,
        guidance_lr: float = 0.5,
        guidance_steps_fraction: float = 0.7,
        seed: int = 0,
    ) -> np.ndarray:
        self.pipe.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = self.pipe.scheduler.timesteps

        # AudioLDM latent shape: [1, 8, T_lat, 16] where 1s ≈ 100 mel frames / 4 = 25 latent frames
        lat_h = int(round(audio_length_in_s * 100)) // self.pipe.vae_scale_factor
        lat_w = self.pipe.vocoder.config.model_in_dim // self.pipe.vae_scale_factor
        gen = torch.Generator(device=self.device).manual_seed(seed)
        z_t = torch.randn(
            (1, self.pipe.unet.config.in_channels, lat_h, lat_w),
            generator=gen,
            device=self.device,
            dtype=self.dtype,
        )

        # Weak unconditional CLAP embedding (empty prompt)
        with torch.no_grad():
            uncond_emb = self.pipe._encode_prompt("", self.device, 1, False)

        target_emb = target_ib_emb.to(self.device).float()
        if target_emb.ndim == 1:
            target_emb = target_emb.unsqueeze(0)

        max_guided_idx = int(len(timesteps) * guidance_steps_fraction)
        for step_idx, t in enumerate(timesteps):
            with torch.no_grad():
                eps_pred = self.pipe.unet(z_t, t, class_labels=uncond_emb).sample

            if step_idx < max_guided_idx:
                alpha_bar_t = float(self.pipe.scheduler.alphas_cumprod[t].item())
                z_t = seeing_and_hearing_guidance_step(
                    z_t,
                    eps_pred,
                    alpha_bar_t,
                    target_emb,
                    decode_latent_to_ib_emb=lambda z0: self.imagebind_audio_encoder(
                        self._decode_latent_to_waveform(z0.to(self.dtype))
                    ),
                    guidance_lr=guidance_lr,
                ).to(self.dtype)

            with torch.no_grad():
                z_t = self.pipe.scheduler.step(eps_pred, t, z_t).prev_sample

        with torch.no_grad():
            wav = self._decode_latent_to_waveform(z_t)[0].cpu().numpy()
        return np.asarray(wav, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Audio Generation from ImageBind embeddings.")
    parser.add_argument("--mode", choices=["mlp", "seeing_and_hearing"], default="mlp")
    parser.add_argument("--embeddings", required=True, help="Path to ImageBind embeddings .npy [N, 1024]")
    parser.add_argument("--out_dir", required=True, help="Output directory for 16 kHz WAVs + manifest.json")
    parser.add_argument("--projector_ckpt", default=None, help="Required for --mode mlp")
    parser.add_argument("--repo_id", default="cvssp/audioldm-m-full")
    parser.add_argument("--audio_length_s", type=float, default=5.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--guidance_lr", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap (e.g. 25 for seeing_and_hearing)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    embs = torch.from_numpy(np.load(args.embeddings)).float()
    if args.limit is not None:
        embs = embs[: args.limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    if args.mode == "mlp":
        if not args.projector_ckpt:
            raise ValueError("--projector_ckpt is required when --mode mlp")
        gen = AudioLDMMLPGenerator(args.projector_ckpt, repo_id=args.repo_id, device=device, dtype=dtype)
        make_wav = lambda emb, s: gen.generate(
            emb,
            audio_length_in_s=args.audio_length_s,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            seed=s,
        )
    else:
        from audio_jnd import ImageBindKaldiMelGPU
        from models import load_model

        ib = load_model("imagebind", device)
        kaldi_mel = ImageBindKaldiMelGPU(sample_rate=16000).to(device)
        gen = SeeingAndHearingAudioGenerator(
            imagebind_audio_encoder=lambda wav: ib.forward(kaldi_mel(wav), "audio", normalize=True),
            repo_id=args.repo_id,
            device=device,
            dtype=dtype,
        )
        make_wav = lambda emb, s: gen.generate(
            emb,
            audio_length_in_s=args.audio_length_s,
            num_inference_steps=args.steps,
            guidance_lr=args.guidance_lr,
            seed=s,
        )

    manifest = []
    for idx in range(embs.shape[0]):
        wav_path = out_dir / f"gen_{idx:03d}.wav"
        if not wav_path.is_file():
            wav = make_wav(embs[idx], args.seed + idx)
            peak = float(np.max(np.abs(wav)))
            if peak > 1.0:
                wav = wav / peak
            sf.write(str(wav_path), wav, 16000)
        manifest.append({"index": idx, "audio_path": str(wav_path), "mode": args.mode})

    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Generated {len(manifest)} audio clips ({args.mode}) into {out_dir}")


if __name__ == "__main__":
    main()
