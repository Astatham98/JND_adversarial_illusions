"""Audio and mel-spectrogram imperceptibility evaluation suite (Stage 3).

Computes:
- Mel Log-Spectral Distance (LSD) in dB on AudioLDM natural-log mel spectrograms.
- Waveform Signal-to-Noise Ratio (SNR) in dB.
- ESTOI (Extended Short-Time Objective Intelligibility, Jensen & Taal TASLP 2016).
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

# Standard Jensen & Taal (2016) / pystoi ESTOI constants
_ESTOI_FS = 10000
_ESTOI_N_FRAME = 256
_ESTOI_HOP = 128
_ESTOI_NFFT = 512
_ESTOI_NUMBAND = 15
_ESTOI_MINFREQ = 150.0
_ESTOI_N_SEG = 30
_ESTOI_DYN_RANGE_DB = 40.0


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


def _third_octave_band_matrix(fs: int, nfft: int, num_bands: int, min_freq: float) -> np.ndarray:
    """Construct the [num_bands, nfft // 2 + 1] one-third octave band matrix."""
    freqs = np.linspace(0.0, fs / 2.0, nfft // 2 + 1)
    k = np.arange(num_bands, dtype=np.float64)
    cf = min_freq * (2.0 ** (k / 3.0))
    fl = cf * (2.0 ** (-1.0 / 6.0))
    fr = cf * (2.0 ** (1.0 / 6.0))
    obm = np.zeros((num_bands, freqs.size), dtype=np.float64)
    for b in range(num_bands):
        lo = int(np.argmin(np.abs(freqs - fl[b])))
        hi = int(np.argmin(np.abs(freqs - fr[b])))
        if hi <= lo:
            hi = min(lo + 1, freqs.size)
        obm[b, lo:hi] = 1.0
    return obm


def _estoi_single_scipy(x_ref: np.ndarray, y_test: np.ndarray, sample_rate: int) -> float:
    """Pure NumPy/SciPy implementation of Jensen & Taal (2016) ESTOI (fallback when pystoi is absent)."""
    from scipy.signal import resample_poly

    eps = np.finfo(np.float64).eps
    x = np.asarray(x_ref, dtype=np.float64).reshape(-1)
    y = np.asarray(y_test, dtype=np.float64).reshape(-1)
    min_len = min(x.size, y.size)
    x, y = x[:min_len], y[:min_len]

    if sample_rate != _ESTOI_FS:
        g = math.gcd(int(sample_rate), _ESTOI_FS)
        x = resample_poly(x, _ESTOI_FS // g, int(sample_rate) // g)
        y = resample_poly(y, _ESTOI_FS // g, int(sample_rate) // g)

    if x.size < _ESTOI_N_FRAME:
        return 1e-5

    # Remove silent frames using 40 dB dynamic range on reference signal
    win = np.hanning(_ESTOI_N_FRAME + 2)[1:-1]
    starts = np.arange(0, x.size - _ESTOI_N_FRAME + 1, _ESTOI_HOP)
    x_frames = np.stack([x[s : s + _ESTOI_N_FRAME] * win for s in starts], axis=0)
    y_frames = np.stack([y[s : s + _ESTOI_N_FRAME] * win for s in starts], axis=0)

    energy_db = 20.0 * np.log10(np.linalg.norm(x_frames, axis=1) + eps)
    active_mask = (energy_db - np.max(energy_db) + _ESTOI_DYN_RANGE_DB) > 0.0
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size == 0:
        return 1e-5

    # Overlap-add active frames back into compacted signals (matches Taal/Jensen & pystoi)
    out_len = (active_idx.size - 1) * _ESTOI_HOP + _ESTOI_N_FRAME
    x_sil = np.zeros(out_len, dtype=np.float64)
    y_sil = np.zeros(out_len, dtype=np.float64)
    for out_i, src_i in enumerate(active_idx):
        s = out_i * _ESTOI_HOP
        x_sil[s : s + _ESTOI_N_FRAME] += x_frames[src_i]
        y_sil[s : s + _ESTOI_N_FRAME] += y_frames[src_i]

    # One-third octave TF decomposition
    stft_starts = np.arange(0, x_sil.size - _ESTOI_N_FRAME + 1, _ESTOI_HOP)
    if stft_starts.size < _ESTOI_N_SEG:
        return 1e-5

    x_stft = np.fft.rfft(
        np.stack([x_sil[s : s + _ESTOI_N_FRAME] * win for s in stft_starts], axis=0),
        n=_ESTOI_NFFT,
        axis=1,
    ).T  # [257, T]
    y_stft = np.fft.rfft(
        np.stack([y_sil[s : s + _ESTOI_N_FRAME] * win for s in stft_starts], axis=0),
        n=_ESTOI_NFFT,
        axis=1,
    ).T  # [257, T]

    obm = _third_octave_band_matrix(_ESTOI_FS, _ESTOI_NFFT, _ESTOI_NUMBAND, _ESTOI_MINFREQ)
    x_oct = np.sqrt(np.maximum(obm @ (np.abs(x_stft) ** 2), 0.0))  # [15, T]
    y_oct = np.sqrt(np.maximum(obm @ (np.abs(y_stft) ** 2), 0.0))  # [15, T]

    n_frames = x_oct.shape[1]
    n_segs = n_frames - _ESTOI_N_SEG + 1
    seg_scores = np.empty(n_segs, dtype=np.float64)
    for m in range(n_segs):
        xs = x_oct[:, m : m + _ESTOI_N_SEG]
        ys = y_oct[:, m : m + _ESTOI_N_SEG]

        # Row-wise zero-mean, unit-L2 normalization (across time frames)
        xs = xs - xs.mean(axis=1, keepdims=True)
        ys = ys - ys.mean(axis=1, keepdims=True)
        xs = xs / (np.linalg.norm(xs, axis=1, keepdims=True) + eps)
        ys = ys / (np.linalg.norm(ys, axis=1, keepdims=True) + eps)

        # Column-wise zero-mean, unit-L2 normalization (across frequency bands)
        xs = xs - xs.mean(axis=0, keepdims=True)
        ys = ys - ys.mean(axis=0, keepdims=True)
        xs = xs / (np.linalg.norm(xs, axis=0, keepdims=True) + eps)
        ys = ys / (np.linalg.norm(ys, axis=0, keepdims=True) + eps)

        seg_scores[m] = np.sum(xs * ys) / float(_ESTOI_N_SEG)

    return float(np.mean(seg_scores))


def compute_estoi_batch(
    wav_test: Tensor,
    wav_ref: Tensor,
    *,
    sample_rate: int = 16000,
) -> Tensor:
    """Compute per-clip ESTOI (Extended STOI, Jensen & Taal 2016) intelligibility score.

    Uses ``pystoi.stoi(..., extended=True)`` when installed, and falls back to an exact
    pure NumPy/SciPy implementation of Jensen & Taal (2016) otherwise.

    Args:
        wav_test: Perturbed/evaluated waveform ``[B, T]`` or ``[T]``.
        wav_ref: Clean/reference waveform of matching shape.
        sample_rate: Sampling rate in Hz (default 16000).

    Returns:
        1D tensor ``[B]`` of per-clip ESTOI scores (typically in ``[0, 1]``; higher is better).
    """
    try:
        from pystoi import stoi as _pystoi_fn
    except ImportError:
        _pystoi_fn = None

    t = wav_test.detach().cpu().float()
    r = wav_ref.detach().cpu().float()
    if t.ndim == 1:
        t = t.unsqueeze(0)
        r = r.unsqueeze(0)
    min_len = min(t.shape[-1], r.shape[-1])
    t, r = t[..., :min_len], r[..., :min_len]

    scores = []
    for i in range(t.shape[0]):
        ref_np = r[i].numpy().astype(np.float64, copy=False)
        test_np = t[i].numpy().astype(np.float64, copy=False)
        if _pystoi_fn is not None:
            val = float(_pystoi_fn(ref_np, test_np, sample_rate, extended=True))
        else:
            val = _estoi_single_scipy(ref_np, test_np, sample_rate)
        scores.append(val)
    return torch.tensor(scores, dtype=torch.float32)


def _load_cdpam_model(device: str):
    """Instantiate ``cdpam.CDPAM`` compatibly with PyTorch >= 2.6 (``weights_only`` default)."""
    import cdpam

    orig_torch_load = torch.load

    def _torch_load_compat(*args, **kwargs):
        if "weights_only" not in kwargs:
            try:
                return orig_torch_load(*args, weights_only=False, **kwargs)
            except TypeError:
                return orig_torch_load(*args, **kwargs)
        return orig_torch_load(*args, **kwargs)

    torch.load = _torch_load_compat
    try:
        return cdpam.CDPAM(dev=device)
    finally:
        torch.load = orig_torch_load


def compute_cdpam_batch(
    wav_test: Tensor,
    wav_ref: Tensor,
    *,
    sample_rate: int = 16000,
    device: str = "cpu",
) -> Tensor:
    """Compute per-clip CDPAM perceptual audio distance (lower is more imperceptible)."""
    import torchaudio

    loss_fn = _load_cdpam_model(device=device)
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
    compute_estoi: bool = True,
    compute_cdpam: bool = True,
    device: str = "cpu",
) -> Dict[str, float]:
    """Evaluate Mel LSD (dB), SNR (dB), ESTOI, and CDPAM on a Stage 1 audio attack output directory."""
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
            if compute_estoi:
                estoi = compute_estoi_batch(wav_adv, ref_wav, sample_rate=sample_rate)
                summary[f"estoi_{tag}_mean"] = float(estoi.mean().item())
                summary[f"estoi_{tag}_std"] = float(estoi.std(unbiased=False).item())
            if compute_cdpam:
                cd = compute_cdpam_batch(wav_adv, ref_wav, sample_rate=sample_rate, device=device)
                summary[f"cdpam_{tag}_mean"] = float(cd.mean().item())
                summary[f"cdpam_{tag}_std"] = float(cd.std(unbiased=False).item())

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate audio/mel imperceptibility metrics (Stage 3).")
    parser.add_argument("--output_dir", required=True, help="Stage 1 audio query output directory.")
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--no_estoi", action="store_true", help="Skip ESTOI intelligibility metric.")
    parser.add_argument("--no_cdpam", action="store_true", help="Skip CDPAM perceptual distance metric.")
    parser.add_argument("--out_json", default=None, help="Optional JSON output path.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = evaluate_audio_dir(
        args.output_dir,
        sample_rate=args.sample_rate,
        compute_estoi=not args.no_estoi,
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
