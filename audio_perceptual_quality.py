"""Audio and mel-spectrogram imperceptibility evaluation suite (Stage 3).

Computes:
- Mel Log-Spectral Distance (LSD) in dB on AudioLDM natural-log mel spectrograms.
- Waveform Signal-to-Noise Ratio (SNR) in dB.
- CDPAM (Contrastive Deep Perceptual Audio Metric, Manocha et al. ICASSP 2021).

Evaluates BOTH reference pairs for vocoded audio attacks:
1. ``vs_orig``: ``(wav_adv, wav_orig)`` — end-to-end perceptibility including HiFi-GAN.
2. ``vs_clean_voc``: ``(wav_adv, wav_clean_voc)`` — isolates pure perturbation perceptibility.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch import Tensor


LN_TO_DB_AMPLITUDE = 20.0 / math.log(10.0)  # ~8.68589 dB per natural-log amplitude unit


def mel_lsd_db(mel_adv: Tensor, mel_clean: Tensor, *, log_scale_to_db: float = LN_TO_DB_AMPLITUDE) -> Tensor:
    """Compute per-clip Mel Log-Spectral Distance (LSD) in dB.

    Args:
        mel_adv: Perturbed natural-log mel spectrogram ``[B, 1, F, T]`` or ``[B, F, T]``.
        mel_clean: Clean natural-log mel spectrogram of matching shape.
        log_scale_to_db: Conversion factor to dB (``20 / ln(10)`` for natural-log magnitude).

    Returns:
        1D tensor ``[B]`` of per-clip LSD in dB (lower is more imperceptible; <1 dB near-transparent).
    """
    a = mel_adv.float()
    c = mel_clean.float()
    if a.ndim == 4:
        a = a.squeeze(1)
        c = c.squeeze(1)
    if a.ndim == 2:
        a = a.unsqueeze(0)
        c = c.unsqueeze(0)
    diff_db = (a - c) * log_scale_to_db  # [B, F, T]
    # Standard LSD: RMS across frequency bins per frame, averaged over time frames
    frame_rms = torch.sqrt(diff_db.pow(2).mean(dim=1) + 1e-12)  # [B, T]
    return frame_rms.mean(dim=1)  # [B]


def waveform_snr_db(wav_test: Tensor, wav_ref: Tensor) -> Tensor:
    """Compute per-clip Signal-to-Noise Ratio (SNR) in dB (higher is more imperceptible)."""
    t = wav_test.float()
    r = wav_ref.float()
    if t.ndim == 1:
        t = t.unsqueeze(0)
        r = r.unsqueeze(0)
    min_len = min(t.shape[-1], r.shape[-1])
    t = t[..., :min_len]
    r = r[..., :min_len]

    sig_pow = r.pow(2).sum(dim=-1).clamp_min(1e-12)
    noise_pow = (t - r).pow(2).sum(dim=-1).clamp_min(1e-12)
    return 10.0 * torch.log10(sig_pow / noise_pow)


def compute_cdpam_batch(
    wav_test: Tensor,
    wav_ref: Tensor,
    *,
    sample_rate: int = 16000,
    device: str = "cpu",
) -> Tensor:
    """Compute per-clip CDPAM perceptual audio distance (lower is more imperceptible)."""
    import cdpam
    import torchaudio

    loss_fn = cdpam.CDPAM(dev=device)
    t = wav_test.float()
    r = wav_ref.float()
    if t.ndim == 1:
        t = t.unsqueeze(0)
        r = r.unsqueeze(0)
    min_len = min(t.shape[-1], r.shape[-1])
    t, r = t[..., :min_len], r[..., :min_len]

    # CDPAM expects 22.05 kHz waveforms scaled to 16-bit PCM range
    if sample_rate != 22050:
        resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=22050)
        t = resampler(t)
        r = resampler(r)

    scores = []
    with torch.no_grad():
        for i in range(t.shape[0]):
            w_t = (t[i : i + 1] * 32768.0).to(device)
            w_r = (r[i : i + 1] * 32768.0).to(device)
            d = loss_fn.forward(w_r, w_t)
            scores.append(float(d.mean().detach().cpu()))
    return torch.tensor(scores, dtype=torch.float32)


def evaluate_audio_dir(
    output_dir: str | Path,
    *,
    sample_rate: int = 16000,
    compute_cdpam: bool = True,
    device: str = "cpu",
) -> Dict[str, float]:
    """Evaluate Mel LSD (dB), SNR (dB), and CDPAM on a Stage 1 audio attack output directory."""
    out = Path(output_dir)
    mel_adv = torch.from_numpy(np.load(str(out / "x_advs.npy"))).float()
    mel_clean = torch.from_numpy(np.load(str(out / "x_inits.npy"))).float()

    lsd = mel_lsd_db(mel_adv, mel_clean)
    summary: Dict[str, float] = {
        "mel_lsd_db_mean": float(lsd.mean().item()),
        "mel_lsd_db_std": float(lsd.std(unbiased=False).item()),
        "mel_linf_mean": float((mel_adv - mel_clean).abs().amax(dim=tuple(range(1, mel_adv.ndim))).mean().item()),
    }

    wav_adv_path = out / "wav_advs.npy"
    wav_orig_path = out / "wav_origs.npy"
    wav_clean_voc_path = out / "wav_clean_voc.npy"

    if wav_adv_path.is_file():
        wav_adv = torch.from_numpy(np.load(str(wav_adv_path))).float()
        pairs = []
        if wav_orig_path.is_file():
            pairs.append(("vs_orig", torch.from_numpy(np.load(str(wav_orig_path))).float()))
        if wav_clean_voc_path.is_file():
            pairs.append(("vs_clean_voc", torch.from_numpy(np.load(str(wav_clean_voc_path))).float()))

        for tag, ref_wav in pairs:
            snr = waveform_snr_db(wav_adv, ref_wav)
            summary[f"snr_db_{tag}_mean"] = float(snr.mean().item())
            summary[f"snr_db_{tag}_std"] = float(snr.std(unbiased=False).item())
            if compute_cdpam:
                cd = compute_cdpam_batch(wav_adv, ref_wav, sample_rate=sample_rate, device=device)
                summary[f"cdpam_{tag}_mean"] = float(cd.mean().item())
                summary[f"cdpam_{tag}_std"] = float(cd.std(unbiased=False).item())

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate audio/mel imperceptibility metrics (Stage 3).")
    parser.add_argument("--output_dir", required=True, help="Stage 1 audio query output directory.")
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--no_cdpam", action="store_true", help="Skip CDPAM (only compute Mel LSD and SNR).")
    parser.add_argument("--out_json", default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = evaluate_audio_dir(
        args.output_dir,
        sample_rate=args.sample_rate,
        compute_cdpam=not args.no_cdpam,
        device=device,
    )
    print(json.dumps(res, indent=2))
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
