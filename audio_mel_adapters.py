"""Analytical and learned 64 <-> 128 mel-spectrogram translators for audio attack ablations.

Provides:
1. ``AnalyticalMel64ToKaldi128``: Zero-training closed-form physics projection from AudioLDM's
   64-bin Slaney natural-log magnitude mel to ImageBind's 128-bin normalized HTK Kaldi mel
   (used by Mode 3a pre-filter).
2. ``MelSpectrogramAdapter``: Lightweight 4-block residual 1D ConvNet (~1.2M params, <1 ms GPU)
   supporting both directions:
   - ``128_to_64``: Maps ImageBind Kaldi-128 -> AudioLDM Slaney-64 so AudioLDM's pretrained
     HiFi-GAN vocoder can synthesize waveforms from 128-mel attacks (Modes 2 & 4).
   - ``64_to_128``: Maps AudioLDM Slaney-64 -> ImageBind Kaldi-128 as a fast learned surrogate
     (Mode 3b pre-filter), optionally distilled against ``Kaldi128(HiFiGAN(mel64))``.
3. Training CLI accepting either a directory of ``.wav`` files or pre-extracted ``.npy`` pairs.
"""

from __future__ import annotations

import argparse
import glob
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import librosa
import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from audio_jnd import (
    AUDIO_MEAN,
    AUDIO_STD,
    AudioLDMVocoder,
    PsychoacousticAudioJND,
    PsychoacousticKaldi128JND,
    _build_kaldi_htk_mel_bank,
)


def slice_continuous_kaldi_to_ib_clips(
    kaldi128_norm: Tensor,
    *,
    clips_per_video: int = 5,
    clip_duration: float = 2.0,
    target_length: int = 204,
    sample_rate: int = 16000,
    frame_length: int = 400,
    frame_shift: int = 160,
    mean: float = AUDIO_MEAN,
    std: float = AUDIO_STD,
) -> Tensor:
    """Slice continuous ``[B, 1, 128, T]`` normalized Kaldi-128 into ``[B, S, 1, 128, 204]``."""
    if kaldi128_norm.ndim == 3:
        kaldi128_norm = kaldi128_norm.unsqueeze(1)
    T_frames = kaldi128_norm.shape[-1]
    clip_samples = int(round(clip_duration * sample_rate))
    real_clip_frames = max(1, (clip_samples - frame_length) // frame_shift + 1)  # 198
    pad_val = (0.0 - mean) / std

    duration_s = T_frames * (frame_shift / float(sample_rate))
    max_start_s = max(0.0, duration_s - clip_duration)
    if clips_per_video == 1:
        starts_s = [max(0.0, (duration_s - clip_duration) / 2.0)]
    else:
        starts_s = [max_start_s * i / (clips_per_video - 1) for i in range(clips_per_video)]

    pad_samples = (frame_length - frame_shift) // 2
    clips = []
    for st in starts_s:
        s_f = int(round((st * sample_rate + pad_samples) / float(frame_shift)))
        s_f = min(s_f, max(0, T_frames - 1))
        chunk = kaldi128_norm[:, :, :, s_f : s_f + real_clip_frames]
        if chunk.shape[-1] < target_length:
            chunk = F.pad(chunk, (0, target_length - chunk.shape[-1]), mode="constant", value=pad_val)
        elif chunk.shape[-1] > target_length:
            chunk = chunk[:, :, :, :target_length]
        clips.append(chunk)
    return torch.stack(clips, dim=1)  # [B, S, 1, 128, 204]


class AnalyticalMel64ToKaldi128(nn.Module):
    """Zero-training closed-form physics projection: AudioLDM 64-mel -> ImageBind Kaldi-128.

    Combines:
    1. Exponential conversion from natural-log magnitude to linear power ``exp(2 * mel64)``.
    2. Precomputed non-negative ``[128, 64]`` matrix lifting 64 Slaney bins -> 513 FFT bins,
       multiplying by the exact ``0.97`` pre-emphasis power response, and projecting onto
       ImageBind's 128-bin HTK Kaldi mel filterbank.
    3. Log compression + fixed window-energy scalar offset + ImageBind ``(-4.268, 9.138)`` norm.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft_64: int = 1024,
        n_mels_64: int = 64,
        n_mels_128: int = 128,
        preemphasis: float = 0.97,
        energy_offset: float = 3.70,
        mean: float = AUDIO_MEAN,
        std: float = AUDIO_STD,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.mean = mean
        self.std = std
        self.register_buffer("energy_offset", torch.tensor(float(energy_offset), dtype=torch.float32))

        fb64 = librosa.filters.mel(
            sr=sample_rate,
            n_fft=n_fft_64,
            n_mels=n_mels_64,
            fmin=0.0,
            fmax=sample_rate / 2.0,
            htk=False,
            norm="slaney",
        )  # [64, 513]
        freqs = np.linspace(0.0, sample_rate / 2.0, n_fft_64 // 2 + 1)
        pre_pow = 1.0 + preemphasis ** 2 - 2.0 * preemphasis * np.cos(2.0 * np.pi * freqs / float(sample_rate))
        fb128 = _build_kaldi_htk_mel_bank(
            num_mel_bins=n_mels_128,
            num_fft_bins=n_fft_64 // 2,
            sample_rate=sample_rate,
            low_freq=20.0,
            high_freq=sample_rate / 2.0,
        ).numpy()  # [128, 513]

        lift = fb64.T / (fb64.sum(axis=0, keepdims=True).T + 1e-8)  # [513, 64]
        proj = fb128 @ (pre_pow[:, None] * lift)  # [128, 64]
        self.register_buffer("proj_mat", torch.from_numpy(proj.astype(np.float32)))

    @torch.no_grad()
    def calibrate_offset(self, mel64_log: Tensor, true_kaldi128_norm: Tensor) -> float:
        """Fit the scalar window-energy offset on a calibration batch of paired spectrograms."""
        raw_pred = self.forward(mel64_log)
        delta_unnorm = ((true_kaldi128_norm.float() - raw_pred.float()) * self.std).mean()
        self.energy_offset.add_(delta_unnorm.to(self.energy_offset.device))
        return float(self.energy_offset.item())

    def forward(self, mel64_log: Tensor) -> Tensor:
        """Project ``[B, 1, 64, T]`` AudioLDM log-mel to continuous ``[B, 1, 128, T]`` Kaldi-128."""
        squeeze_ch = mel64_log.ndim == 3
        x = mel64_log.unsqueeze(1) if squeeze_ch else mel64_log
        with torch.autocast(device_type=x.device.type, enabled=False):
            pow64 = torch.exp(2.0 * x.float().squeeze(1).clamp(-15.0, 10.0))  # [B, 64, T]
            pow128 = torch.matmul(self.proj_mat.to(x.device), pow64).clamp_min(1e-12)  # [B, 128, T]
            log128 = torch.log(pow128) + self.energy_offset.to(x.device)
            kaldi_norm = ((log128 - self.mean) / self.std).unsqueeze(1)
        return kaldi_norm.squeeze(1) if squeeze_ch else kaldi_norm

    def to_ib_clips(self, mel64_log: Tensor, *, clips_per_video: int = 5) -> Tensor:
        """Project ``[B, 1, 64, T]`` directly into ImageBind's ``[B, S, 1, 128, 204]`` clips."""
        kaldi_full = self.forward(mel64_log)
        return slice_continuous_kaldi_to_ib_clips(
            kaldi_full,
            clips_per_video=clips_per_video,
            sample_rate=self.sample_rate,
            mean=self.mean,
            std=self.std,
        )


class _ResConv1dBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, dropout: float = 0.05) -> None:
        super().__init__()
        pad = kernel_size // 2
        groups = 8 if channels % 8 == 0 else 1
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class MelSpectrogramAdapter(nn.Module):
    """Lightweight residual 1D ConvNet translating between 64-bin Slaney and 128-bin Kaldi mels.

    Input/output shapes: ``[B, 1, in_bins, T]`` -> ``[B, 1, out_bins, T]`` (or 3D ``[B, F, T]``).
    """

    def __init__(
        self,
        direction: str = "128_to_64",
        *,
        in_bins: Optional[int] = None,
        out_bins: Optional[int] = None,
        hidden_dim: int = 256,
        num_blocks: int = 4,
        kernel_size: int = 5,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if direction not in ("128_to_64", "64_to_128"):
            raise ValueError(f"direction must be '128_to_64' or '64_to_128', got {direction!r}")
        self.direction = direction
        self.in_bins = in_bins if in_bins is not None else (128 if direction == "128_to_64" else 64)
        self.out_bins = out_bins if out_bins is not None else (64 if direction == "128_to_64" else 128)
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.kernel_size = kernel_size

        pad = kernel_size // 2
        self.in_conv = nn.Conv1d(self.in_bins, hidden_dim, kernel_size, padding=pad)
        self.blocks = nn.ModuleList(
            [_ResConv1dBlock(hidden_dim, kernel_size=kernel_size, dropout=dropout) for _ in range(num_blocks)]
        )
        groups = 8 if hidden_dim % 8 == 0 else 1
        self.out_head = nn.Sequential(
            nn.GroupNorm(groups, hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, self.out_bins, kernel_size=1),
        )

    def forward(self, mel: Tensor) -> Tensor:
        added_ch = mel.ndim == 3
        x = mel if added_ch else mel.squeeze(1)  # [B, in_bins, T]
        h = self.in_conv(x.float())
        for blk in self.blocks:
            h = blk(h)
        out = self.out_head(h)  # [B, out_bins, T]
        return out if added_ch else out.unsqueeze(1)

    def to_ib_clips(self, mel64_log: Tensor, *, clips_per_video: int = 5) -> Tensor:
        """For ``direction='64_to_128'``, map ``[B, 1, 64, T]`` directly to ``[B, S, 1, 128, 204]``."""
        if self.direction != "64_to_128":
            raise ValueError("to_ib_clips() is only valid when direction == '64_to_128'")
        kaldi_full = self.forward(mel64_log)
        return slice_continuous_kaldi_to_ib_clips(kaldi_full, clips_per_video=clips_per_video)


def adapter_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Combined L1 + MSE + temporal-delta L1 loss for crisp mel translation."""
    l1 = F.l1_loss(pred, target)
    mse = F.mse_loss(pred, target)
    if pred.shape[-1] > 1:
        dt_pred = pred[..., 1:] - pred[..., :-1]
        dt_tgt = target[..., 1:] - target[..., :-1]
        dt_l1 = F.l1_loss(dt_pred, dt_tgt)
    else:
        dt_l1 = torch.zeros((), device=pred.device, dtype=pred.dtype)
    return l1 + 0.5 * mse + 0.25 * dt_l1


def train_mel_adapter(
    src_mels: Tensor,
    tgt_mels: Tensor,
    *,
    direction: str = "128_to_64",
    hidden_dim: int = 256,
    num_blocks: int = 4,
    kernel_size: int = 5,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    val_fraction: float = 0.1,
    device: str = "cpu",
    seed: int = 0,
) -> Tuple[MelSpectrogramAdapter, Dict[str, float]]:
    """Train a ``MelSpectrogramAdapter`` on paired ``[N, 1, F_in, T]`` and ``[N, 1, F_out, T]`` mels."""
    torch.manual_seed(seed)
    src = src_mels.float()
    tgt = tgt_mels.float()
    if src.ndim == 3:
        src = src.unsqueeze(1)
    if tgt.ndim == 3:
        tgt = tgt.unsqueeze(1)

    n = src.shape[0]
    perm = torch.randperm(n)
    n_val = max(1, int(round(n * val_fraction))) if n >= 5 else 0
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:] if n_val > 0 else perm

    loader = DataLoader(
        TensorDataset(src[tr_idx], tgt[tr_idx]),
        batch_size=min(batch_size, len(tr_idx)),
        shuffle=True,
    )

    model = MelSpectrogramAdapter(
        direction=direction,
        in_bins=src.shape[2],
        out_bins=tgt.shape[2],
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        kernel_size=kernel_size,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_l1 = float("inf")
    best_state = None
    first_loss = 0.0
    last_loss = 0.0

    for ep in range(epochs):
        model.train()
        running = 0.0
        for sb, tb in loader:
            sb, tb = sb.to(device), tb.to(device)
            optimizer.zero_grad()
            loss = adapter_loss(model(sb), tb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(loss.item()) * sb.shape[0]
        scheduler.step()
        last_loss = running / max(1, len(tr_idx))
        if ep == 0:
            first_loss = last_loss

        if n_val > 0:
            model.eval()
            with torch.no_grad():
                pred_v = model(src[val_idx].to(device))
                val_l1 = float(F.l1_loss(pred_v, tgt[val_idx].to(device)).item())
            if val_l1 < best_val_l1:
                best_val_l1 = val_l1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    eval_idx = val_idx if n_val > 0 else tr_idx
    with torch.no_grad():
        pred_e = model(src[eval_idx].to(device)).cpu()
        tgt_e = tgt[eval_idx].cpu()
        val_l1 = float(F.l1_loss(pred_e, tgt_e).item())
        val_mse = float(F.mse_loss(pred_e, tgt_e).item())
        p_flat = pred_e.reshape(-1).numpy()
        t_flat = tgt_e.reshape(-1).numpy()
        if np.std(p_flat) > 1e-8 and np.std(t_flat) > 1e-8:
            val_pearson = float(np.corrcoef(p_flat, t_flat)[0, 1])
        else:
            val_pearson = 0.0
        # Approximate MAE in dB: AudioLDM mel64 is natural-log magnitude (*8.686); Kaldi128 is norm log-pow (*9.138*4.343)
        db_scale = (20.0 / math.log(10.0)) if direction == "128_to_64" else (AUDIO_STD * 10.0 / math.log(10.0))
        val_mae_db = val_l1 * db_scale

    return model, {
        "first_train_loss": first_loss,
        "final_train_loss": last_loss,
        "val_l1": val_l1,
        "val_mse": val_mse,
        "val_mae_db": val_mae_db,
        "val_pearson_r": val_pearson,
    }


def save_mel_adapter(
    model: MelSpectrogramAdapter,
    path: str | Path,
    metrics: Optional[Dict[str, float]] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": {
                "direction": model.direction,
                "in_bins": model.in_bins,
                "out_bins": model.out_bins,
                "hidden_dim": model.hidden_dim,
                "num_blocks": model.num_blocks,
                "kernel_size": model.kernel_size,
            },
            "state_dict": model.state_dict(),
            "metrics": metrics or {},
        },
        path,
    )


def load_mel_adapter(path: str | Path, device: str | torch.device = "cpu") -> MelSpectrogramAdapter:
    ckpt = torch.load(path, map_location=device)
    model = MelSpectrogramAdapter(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def extract_paired_mels_from_wav_dir(
    wav_dir: str | Path,
    *,
    sample_rate: int = 16000,
    segment_duration_s: float = 4.0,
    max_files: Optional[int] = None,
    distill_vocoder: bool = False,
    vocoder_repo: str = "cvssp/audioldm-m-full",
    device: str = "cuda",
) -> Tuple[Tensor, Tensor]:
    """Extract paired ``(mel64_log [N, 1, 64, T], kaldi128_norm [N, 1, 128, T])`` from WAVs.

    When ``distill_vocoder=True``, ``kaldi128_norm`` is extracted from ``HiFiGAN(mel64_log)``
    so a ``64_to_128`` adapter distills the exact vocoder -> Kaldi-128 pipeline.
    """
    paths = sorted(glob.glob(str(Path(wav_dir) / "*.wav")))
    if max_files is not None:
        paths = paths[:max_files]
    if not paths:
        raise FileNotFoundError(f"No .wav files found under {wav_dir}")

    target_samples = int(round(sample_rate * segment_duration_s))
    jnd64 = PsychoacousticAudioJND(sample_rate=sample_rate).to(device)
    jnd128 = PsychoacousticKaldi128JND(sample_rate=sample_rate).to(device)
    vocoder = (
        AudioLDMVocoder(repo_id=vocoder_repo, device=device, dtype=torch.float16 if "cuda" in device else torch.float32)
        if distill_vocoder
        else None
    )

    mel64_list, k128_list = [], []
    batch_wavs = []
    for i, p in enumerate(paths):
        wav, _ = librosa.load(p, sr=sample_rate, mono=True, dtype=np.float32)
        if len(wav) < target_samples:
            wav = np.pad(wav, (0, target_samples - len(wav)), mode="constant")
        else:
            wav = wav[:target_samples]
        batch_wavs.append(wav)

        if len(batch_wavs) == 32 or i == len(paths) - 1:
            wt = torch.from_numpy(np.stack(batch_wavs, axis=0)).to(device)
            _, m64 = jnd64.extract_mel64(wt)
            if vocoder is not None:
                wt_voc = vocoder(m64)
                _, k128 = jnd128.extract_continuous_kaldi128(wt_voc)
            else:
                _, k128 = jnd128.extract_continuous_kaldi128(wt)
            t_min = min(m64.shape[-1], k128.shape[-1])
            mel64_list.append(m64[..., :t_min].cpu())
            k128_list.append(k128[..., :t_min].cpu())
            batch_wavs.clear()

    return torch.cat(mel64_list, dim=0), torch.cat(k128_list, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 128<->64 mel-spectrogram Conv1d adapter.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train", help="Train a 128_to_64 or 64_to_128 MelSpectrogramAdapter.")
    p_tr.add_argument("--direction", choices=["128_to_64", "64_to_128"], required=True)
    p_tr.add_argument("--wav_dir", default=None, help="Directory of .wav files (e.g. data/AudioCaps/raw).")
    p_tr.add_argument("--src_npy", default=None, help="Optional pre-extracted source mel .npy.")
    p_tr.add_argument("--tgt_npy", default=None, help="Optional pre-extracted target mel .npy.")
    p_tr.add_argument("--out", required=True, help="Output checkpoint .pt path.")
    p_tr.add_argument("--max_files", type=int, default=2000)
    p_tr.add_argument("--segment_s", type=float, default=4.0)
    p_tr.add_argument("--distill_vocoder", action="store_true", help="For 64_to_128: target Kaldi128(HiFiGAN(mel64)).")
    p_tr.add_argument("--hidden_dim", type=int, default=256)
    p_tr.add_argument("--num_blocks", type=int, default=4)
    p_tr.add_argument("--epochs", type=int, default=20)
    p_tr.add_argument("--batch_size", type=int, default=32)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.src_npy and args.tgt_npy:
        src = torch.from_numpy(np.load(args.src_npy))
        tgt = torch.from_numpy(np.load(args.tgt_npy))
    elif args.wav_dir:
        mel64, kaldi128 = extract_paired_mels_from_wav_dir(
            args.wav_dir,
            segment_duration_s=args.segment_s,
            max_files=args.max_files,
            distill_vocoder=args.distill_vocoder and (args.direction == "64_to_128"),
            device=device,
        )
        src, tgt = (kaldi128, mel64) if args.direction == "128_to_64" else (mel64, kaldi128)
    else:
        raise ValueError("Provide either --wav_dir or both --src_npy and --tgt_npy")

    model, metrics = train_mel_adapter(
        src,
        tgt,
        direction=args.direction,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        seed=args.seed,
    )
    save_mel_adapter(model, args.out, metrics=metrics)
    print(f"Saved {args.direction} adapter to {args.out} | metrics={metrics}")


if __name__ == "__main__":
    main()
