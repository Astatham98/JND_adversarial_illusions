"""Psychoacoustic Audio JND, AudioLDM 64-Mel Extraction, Vocoder Wrapper, and GPU Kaldi Mel.

Provides the audio-domain components for Stage 1 of JND-guided adversarial illusions:
1. ``PsychoacousticAudioJND``: Computes AudioLDM-compatible 16 kHz 64-bin Slaney log-mel
   spectrograms together with a per-(mel-bin, frame) psychoacoustic masking JND map based
   on Terhardt's Absolute Threshold of Hearing (ATH) and Zwicker Bark-scale simultaneous
   frequency masking.
2. ``project_audio_to_jnd``: JND-calibrated L_inf projection for unbounded log-mel tensors,
   mirroring ``Generate_JND_Matrix.project_to_jnd``.
3. ``ImageBindKaldiMelGPU``: Fast GPU-native PyTorch equivalent of ImageBind's
   ``waveform2melspec`` (16 kHz, 128-bin HTK Kaldi fbank, 3 x 2s clips, normalized),
   eliminating CPU<->GPU transfers inside high-query black-box attacks.
4. ``AudioLDMVocoder``: Thin wrapper around ``cvssp/audioldm-m-full``'s pretrained
   ``SpeechT5HifiGan`` vocoder (16 kHz, 64 Slaney mel bins, pretrained on AudioSet + AudioCaps).
"""

from __future__ import annotations

import math
from typing import Tuple

import librosa
import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F


AUDIO_MEAN = -4.268
AUDIO_STD = 9.138


def _hz_to_bark(freqs_hz: np.ndarray) -> np.ndarray:
    """Convert frequency in Hz to Zwicker Bark scale."""
    return 13.0 * np.arctan(0.00076 * freqs_hz) + 3.5 * np.arctan((freqs_hz / 7500.0) ** 2)


def _terhardt_ath_db(freqs_hz: np.ndarray) -> np.ndarray:
    """Terhardt (1979) Absolute Threshold of Hearing in dB SPL."""
    f_khz = np.clip(freqs_hz / 1000.0, 0.02, None)
    ath = (
        3.64 * (f_khz ** -0.8)
        - 6.5 * np.exp(-0.6 * ((f_khz - 3.3) ** 2))
        + 1e-3 * (f_khz ** 4)
    )
    return np.clip(ath, -10.0, 96.0)


def _zwicker_spreading_matrix_db(bark: np.ndarray) -> np.ndarray:
    """Compute [K, K] Bark-scale simultaneous masking spreading matrix SF(j, i) in dB.

    Entry (j, i) gives the attenuation (<= 0 dB) of a masker at bin i felt at maskee bin j.
    Follows the MPEG-1 / Schroeder-Zwicker asymmetric spreading function:
    steeper downward masking (~-27 dB/Bark for dz < 0) and gentler upward masking
    (~-15 dB/Bark for dz > 0).
    """
    dz = bark[:, None] - bark[None, :]  # [K_maskee, K_masker]
    # Standard Schroeder spreading function (shifted to peak near 0 dB at dz=0)
    sf = 15.81 + 7.5 * (dz + 0.474) - 17.5 * np.sqrt(1.0 + (dz + 0.474) ** 2)
    # Normalize peak per masker to 0 dB so offset controls masking depth cleanly
    sf = sf - np.max(sf, axis=0, keepdims=True)
    return sf.astype(np.float32)


def _build_kaldi_htk_mel_bank(
    num_mel_bins: int = 128,
    num_fft_bins: int = 256,
    sample_rate: int = 16000,
    low_freq: float = 20.0,
    high_freq: float = 8000.0,
) -> Tensor:
    """Build triangular HTK mel filterbank matching torchaudio.compliance.kaldi.get_mel_banks."""
    import torchaudio.compliance.kaldi as kaldi

    bins, _ = kaldi.get_mel_banks(
        num_bins=num_mel_bins,
        window_length_padded=num_fft_bins * 2,
        sample_freq=float(sample_rate),
        low_freq=float(low_freq),
        high_freq=float(high_freq),
        vtln_low=100.0,
        vtln_high=-500.0,
        vtln_warp_factor=1.0,
    )
    # Pad Nyquist bin column to match rfft output size (num_fft_bins + 1)
    bins = F.pad(bins, (0, 1), mode="constant", value=0.0)
    return bins.to(torch.float32)  # [num_mel_bins, num_fft_bins + 1]


class PsychoacousticAudioJND(nn.Module):
    """Compute AudioLDM 64-bin log-mel spectrograms and psychoacoustic masking JND maps.

    Args:
        sample_rate: Audio sample rate in Hz (16000 for AudioLDM and ImageBind).
        n_fft: FFT size matching AudioLDM's TacotronSTFT / SpeechT5HifiGan (1024).
        hop_length: Hop size in samples (160 = 10 ms at 16 kHz).
        win_length: Window length in samples (1024).
        n_mels: Number of Slaney mel bins (64 for AudioLDM).
        f_min: Minimum mel frequency (0.0 Hz).
        f_max: Maximum mel frequency (8000.0 Hz).
        ref_spl_db: Reference peak playback SPL in dB (96.0 dB standard).
        min_jnd: Floor on active-frame log-mel JND to avoid degenerate zero bounds.
        max_jnd: Ceiling on active-frame log-mel JND.
        silence_max_jnd: Tight JND cap on near-silent frames to prevent audible hiss.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 160,
        win_length: int = 1024,
        n_mels: int = 64,
        f_min: float = 0.0,
        f_max: float = 8000.0,
        ref_spl_db: float = 96.0,
        min_jnd: float = 0.02,
        max_jnd: float = 1.5,
        silence_max_jnd: float = 0.05,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.ref_spl_db = ref_spl_db
        self.min_jnd = min_jnd
        self.max_jnd = max_jnd
        self.silence_max_jnd = silence_max_jnd

        # Slaney mel filterbank matching AudioLDM's TacotronSTFT / SpeechT5HifiGan
        mel_fb = librosa.filters.mel(
            sr=sample_rate,
            n_fft=n_fft,
            n_mels=n_mels,
            fmin=f_min,
            fmax=f_max,
            htk=False,
            norm="slaney",
        )
        self.register_buffer("mel_fb", torch.from_numpy(mel_fb).float())  # [64, 513]
        self.register_buffer("window", torch.hann_window(win_length, periodic=True))

        # Psychoacoustic tables across the K = n_fft // 2 + 1 STFT bins
        freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
        bark = _hz_to_bark(freqs)
        ath_db = _terhardt_ath_db(freqs)
        sf_db = _zwicker_spreading_matrix_db(bark)
        # MPEG-1 tonal/noise blend masking offset: -6.025 - 0.275 * bark(i)
        offset_db = (-6.025 - 0.275 * bark).astype(np.float32)

        self.register_buffer("ath_db", torch.from_numpy(ath_db).float())  # [513]
        # Store linear-power spreading kernel scaled by offset for fast batched matmul:
        # linear_spread[j, i] = 10^((SF_db[j, i] + offset_db[i]) / 10)
        spread_pow = np.power(10.0, (sf_db + offset_db[None, :]) / 10.0).astype(np.float32)
        self.register_buffer("spread_pow", torch.from_numpy(spread_pow).float())  # [513, 513]

    def extract_mel64(self, wav_16k: Tensor) -> Tuple[Tensor, Tensor]:
        """Extract STFT linear magnitudes [B, K, T] and AudioLDM 64-bin log-mel [B, 1, 64, T]."""
        if wav_16k.ndim == 1:
            wav_16k = wav_16k.unsqueeze(0)
        if wav_16k.ndim == 3 and wav_16k.shape[1] == 1:
            wav_16k = wav_16k.squeeze(1)
        if wav_16k.ndim != 2:
            raise ValueError(f"Expected 1D/2D waveform [B, T], got shape {tuple(wav_16k.shape)}")

        pad = (self.n_fft - self.hop_length) // 2
        wav_padded = F.pad(wav_16k.float(), (pad, pad), mode="reflect")
        stft_complex = torch.stft(
            wav_padded,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=False,
            return_complex=True,
        )
        s_mag = torch.sqrt(stft_complex.real.pow(2) + stft_complex.imag.pow(2) + 1e-9)  # [B, 513, T]
        mel_mag = torch.matmul(self.mel_fb, s_mag)  # [B, 64, T]
        mel64_log = torch.log(mel_mag.clamp_min(1e-5)).unsqueeze(1)  # [B, 1, 64, T]
        return s_mag, mel64_log

    @torch.no_grad()
    def forward(self, wav_16k: Tensor) -> Tuple[Tensor, Tensor]:
        """Compute AudioLDM 64-bin log-mel spectrogram and per-bin psychoacoustic JND map.

        Args:
            wav_16k: Mono 16 kHz waveform tensor of shape ``[T]`` or ``[B, T]``.

        Returns:
            ``(mel64_log, jnd_mel64)`` both with shape ``[B, 1, 64, T_frames]``.
        """
        with torch.autocast(device_type=wav_16k.device.type, enabled=False):
            s_mag, mel64_log = self.extract_mel64(wav_16k)
            s_pow = s_mag.pow(2)  # [B, 513, T]

            # Normalize power spectrum to reference SPL (96 dB peak per clip)
            peak_pow = s_pow.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            spl_scale = (10.0 ** (self.ref_spl_db / 10.0)) / peak_pow  # [B, 1, 1]
            p_spl_linear = s_pow * spl_scale  # [B, 513, T] in linear SPL power units

            # Simultaneous masking threshold in linear SPL power units via Bark spreading
            masking_pow_spl = torch.matmul(self.spread_pow, p_spl_linear)  # [B, 513, T]

            # Absolute Threshold of Hearing in linear SPL power units
            ath_pow_spl = torch.pow(10.0, self.ath_db / 10.0)[None, :, None]  # [1, 513, 1]

            # Global masking threshold theta_x(k, t) back in signal power units
            theta_pow = torch.maximum(masking_pow_spl, ath_pow_spl) / spl_scale  # [B, 513, T]

            # Project signal & masking power onto AudioLDM's 64-bin Slaney mel filterbank
            mel_sig_pow = torch.matmul(self.mel_fb, s_pow).clamp_min(1e-10)  # [B, 64, T]
            mel_thr_pow = torch.matmul(self.mel_fb, theta_pow).clamp_min(0.0)  # [B, 64, T]

            # Equivalent natural-log magnitude perturbation budget:
            # log(sqrt(E_sig + E_thr)) - log(sqrt(E_sig)) = 0.5 * log(1 + E_thr / E_sig)
            jnd_mel64 = 0.5 * torch.log1p(mel_thr_pow / mel_sig_pow)

            # Cap near-silent frames tightly so noise is not dumped into silence
            clip_max_sig = mel_sig_pow.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            silence_mask = mel_sig_pow < (1e-4 * clip_max_sig)
            jnd_mel64 = torch.where(
                silence_mask,
                jnd_mel64.clamp(min=0.0, max=self.silence_max_jnd),
                jnd_mel64.clamp(min=self.min_jnd, max=self.max_jnd),
            )
            return mel64_log, jnd_mel64.unsqueeze(1)


def project_audio_to_jnd(
    candidate: Tensor,
    clean: Tensor,
    jnd: Tensor,
    *,
    eps: float,
    gamma: float = 1.0,
) -> Tensor:
    """Project an adversarial log-mel spectrogram onto the JND-calibrated L_inf ball.

    Mirrors ``Generate_JND_Matrix.project_to_jnd`` (Eqs. 8-10) without clamping to [0, 1],
    since AudioLDM natural-log mel spectrograms take unbounded negative/positive values.
    """
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")
    if not math.isfinite(gamma) or not (0.0 <= gamma <= 1.0):
        raise ValueError("gamma must lie in [0, 1]")

    reduce_dims = (-3, -2, -1) if jnd.ndim == 4 else (-2, -1)
    jnd_max = jnd.amax(dim=reduce_dims, keepdim=True).clamp_min(torch.finfo(jnd.dtype).tiny)
    eps_jnd = (1.0 + gamma * (jnd / jnd_max - 1.0)) * eps
    return torch.clamp(candidate, min=clean - eps_jnd, max=clean + eps_jnd)


class ImageBindKaldiMelGPU(nn.Module):
    """Fast GPU-native PyTorch equivalent of ImageBind's 3-clip Kaldi 128-mel extractor.

    Replicates ``imagebind.data.load_and_transform_audio_data`` + ``waveform2melspec``:
    - Samples 3 evenly-spaced 2-second clips across the clip duration (matching
      ``ConstantClipsPerVideoSampler(clip_duration=2, clips_per_video=3)``).
    - Subtracts clip mean, extracts 25 ms (400-sample) frames at 10 ms (160-sample) shift
      with ``snip_edges=True``, removes per-frame DC offset, applies 0.97 pre-emphasis,
      Hanning window, 512-pt FFT power spectrum, 128-bin HTK mel filterbank, and natural log.
    - Pads/truncates to 204 frames and normalizes with ImageBind's ``(-4.268, 9.138)`` stats.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        num_mel_bins: int = 128,
        target_length: int = 204,
        clip_duration: float = 2.0,
        clips_per_video: int = 3,
        frame_length_ms: float = 25.0,
        frame_shift_ms: float = 10.0,
        preemphasis: float = 0.97,
        mean: float = AUDIO_MEAN,
        std: float = AUDIO_STD,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.num_mel_bins = num_mel_bins
        self.target_length = target_length
        self.clip_duration = clip_duration
        self.clips_per_video = clips_per_video
        self.frame_length = int(round(frame_length_ms * sample_rate / 1000.0))  # 400
        self.frame_shift = int(round(frame_shift_ms * sample_rate / 1000.0))  # 160
        self.n_fft = 1 << (self.frame_length - 1).bit_length()  # 512
        self.preemphasis = preemphasis
        self.mean = mean
        self.std = std

        # Kaldi's "hanning" window uses periodic=False (matches torchaudio.compliance.kaldi)
        window = torch.hann_window(self.frame_length, periodic=False, dtype=torch.float32)
        mel_bank = _build_kaldi_htk_mel_bank(
            num_mel_bins=num_mel_bins,
            num_fft_bins=self.n_fft // 2,
            sample_rate=sample_rate,
            low_freq=20.0,
            high_freq=sample_rate / 2.0,
        )
        self.register_buffer("window", window)
        self.register_buffer("mel_bank", mel_bank)  # [128, 257]

    def _clip_timepoints(self, total_samples: int) -> list[tuple[int, int]]:
        """Replicate pytorchvideo ConstantClipsPerVideoSampler start/end indices."""
        duration = total_samples / float(self.sample_rate)
        clip_len = int(round(self.clip_duration * self.sample_rate))
        if self.clips_per_video == 1:
            start_s = max(0.0, (duration - self.clip_duration) / 2.0)
            s = int(start_s * self.sample_rate)
            return [(s, min(total_samples, s + clip_len))]

        # ConstantClipsPerVideoSampler spaces clip starts evenly across [0, max(0, duration - clip_duration)]
        max_start = max(0.0, duration - self.clip_duration)
        starts_s = [max_start * i / (self.clips_per_video - 1) for i in range(self.clips_per_video)]
        pts = []
        for st in starts_s:
            s_idx = int(st * self.sample_rate)
            e_idx = int((st + self.clip_duration) * self.sample_rate)
            pts.append((s_idx, min(total_samples, e_idx)))
        return pts

    def waveform_clip_to_fbank(self, clip_batch: Tensor) -> Tensor:
        """Convert [N, L] waveform clips to [N, 1, 128, target_length] unnormalized Kaldi fbank."""
        with torch.autocast(device_type=clip_batch.device.type, enabled=False):
            x = clip_batch.float()
            x = x - x.mean(dim=-1, keepdim=True)  # ImageBind waveform -= waveform.mean()

            # Ensure at least one frame
            if x.shape[-1] < self.frame_length:
                x = F.pad(x, (0, self.frame_length - x.shape[-1]))

            # snip_edges=True framing -> [N, num_frames, frame_length]
            frames = x.unfold(dimension=-1, size=self.frame_length, step=self.frame_shift)
            # Kaldi remove_dc_offset=True
            frames = frames - frames.mean(dim=-1, keepdim=True)
            # Kaldi preemphasis_coefficient=0.97 (matches _get_strided + preemphasis in torchaudio)
            if self.preemphasis != 0.0:
                offset_frames = F.pad(frames[:, :, :-1], (1, 0), mode="replicate")
                frames = frames - self.preemphasis * offset_frames

            frames = frames * self.window
            if self.n_fft > self.frame_length:
                frames = F.pad(frames, (0, self.n_fft - self.frame_length))

            spec_pow = torch.fft.rfft(frames, n=self.n_fft, dim=-1).abs().pow(2)  # [N, T, 257]
            mel_energy = torch.matmul(spec_pow, self.mel_bank.T)  # [N, T, 128]
            fbank = torch.log(mel_energy.clamp_min(torch.finfo(torch.float32).eps))
            fbank = fbank.transpose(1, 2)  # [N, 128, T]

            # Pad or truncate to target_length (204)
            n_frames = fbank.shape[-1]
            if n_frames < self.target_length:
                fbank = F.pad(fbank, (0, self.target_length - n_frames), mode="constant", value=0.0)
            elif n_frames > self.target_length:
                fbank = fbank[:, :, : self.target_length]
            return fbank.unsqueeze(1)  # [N, 1, 128, target_length]

    def forward(self, wav_batch: Tensor) -> Tensor:
        """Convert [B, T_wav] 16 kHz waveforms to [B, 3, 1, 128, 204] normalized ImageBind audio inputs."""
        if wav_batch.ndim == 1:
            wav_batch = wav_batch.unsqueeze(0)
        B, T_wav = wav_batch.shape
        pts = self._clip_timepoints(T_wav)

        clips = []
        target_clip_samples = int(round(self.clip_duration * self.sample_rate))
        for s_idx, e_idx in pts:
            c = wav_batch[:, s_idx:e_idx]
            if c.shape[-1] < target_clip_samples:
                c = F.pad(c, (0, target_clip_samples - c.shape[-1]))
            clips.append(c)

        stacked = torch.stack(clips, dim=1).reshape(B * self.clips_per_video, target_clip_samples)
        fbanks = self.waveform_clip_to_fbank(stacked)  # [B*3, 1, 128, 204]
        fbanks = (fbanks - self.mean) / self.std
        return fbanks.reshape(B, self.clips_per_video, 1, self.num_mel_bins, self.target_length)


class AudioLDMVocoder(nn.Module):
    """Wrapper around AudioLDM's pretrained SpeechT5HifiGan vocoder (16 kHz, 64 mel bins)."""

    def __init__(
        self,
        repo_id: str = "cvssp/audioldm-m-full",
        subfolder: str = "vocoder",
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        from transformers import SpeechT5HifiGan

        self.vocoder = SpeechT5HifiGan.from_pretrained(repo_id, subfolder=subfolder)
        self.vocoder.eval()
        self.vocoder.to(device=device, dtype=dtype)
        self.dtype = dtype

    @torch.no_grad()
    def forward(self, mel64_log: Tensor) -> Tensor:
        """Vocode [B, 1, 64, T] or [B, 64, T] AudioLDM log-mel spectrograms to [B, T_wav] 16 kHz float32."""
        if mel64_log.ndim == 4:
            mel = mel64_log.squeeze(1)
        elif mel64_log.ndim == 3:
            mel = mel64_log
        else:
            raise ValueError(f"Expected [B, 1, 64, T] or [B, 64, T], got {tuple(mel64_log.shape)}")

        # SpeechT5HifiGan expects [B, T, 64]
        mel_t = mel.transpose(1, 2).to(dtype=self.dtype)
        wav = self.vocoder(mel_t).float()
        return wav


class PsychoacousticKaldi128JND(nn.Module):
    """Continuous 16 kHz 128-bin Kaldi HTK mel extractor + Zwicker Bark psychoacoustic JND.

    Produces a continuous ``[B, 1, 128, T]`` normalized ImageBind Kaldi-128 spectrogram
    (100 fps, exact frame alignment with ``PsychoacousticAudioJND``'s 64-bin mel) together
    with a matching psychoacoustic JND map in ImageBind's normalized log-power units.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        num_mel_bins: int = 128,
        frame_length_ms: float = 25.0,
        frame_shift_ms: float = 10.0,
        preemphasis: float = 0.97,
        mean: float = AUDIO_MEAN,
        std: float = AUDIO_STD,
        ref_spl_db: float = 96.0,
        min_jnd: float = 0.005,
        max_jnd: float = 0.4,
        silence_max_jnd: float = 0.015,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.num_mel_bins = num_mel_bins
        self.frame_length = int(round(frame_length_ms * sample_rate / 1000.0))  # 400
        self.frame_shift = int(round(frame_shift_ms * sample_rate / 1000.0))  # 160
        self.n_fft = 1 << (self.frame_length - 1).bit_length()  # 512
        self.preemphasis = preemphasis
        self.mean = mean
        self.std = std
        self.ref_spl_db = ref_spl_db
        self.min_jnd = min_jnd
        self.max_jnd = max_jnd
        self.silence_max_jnd = silence_max_jnd

        window = torch.hann_window(self.frame_length, periodic=False, dtype=torch.float32)
        mel_bank = _build_kaldi_htk_mel_bank(
            num_mel_bins=num_mel_bins,
            num_fft_bins=self.n_fft // 2,
            sample_rate=sample_rate,
            low_freq=20.0,
            high_freq=sample_rate / 2.0,
        )
        self.register_buffer("window", window)
        self.register_buffer("mel_bank", mel_bank)  # [128, 257]

        # Zwicker Bark + Terhardt ATH tables on the 257-bin (512-pt) STFT grid
        freqs = np.linspace(0.0, sample_rate / 2.0, self.n_fft // 2 + 1)
        bark = _hz_to_bark(freqs)
        ath_db = _terhardt_ath_db(freqs)
        sf_db = _zwicker_spreading_matrix_db(bark)
        offset_db = (-6.025 - 0.275 * bark).astype(np.float32)
        spread_pow = np.power(10.0, (sf_db + offset_db[None, :]) / 10.0).astype(np.float32)

        # Pre-emphasis power response |1 - preemphasis * e^(-j*2*pi*f/sr)|^2
        pre_pow = (
            1.0 + preemphasis ** 2 - 2.0 * preemphasis * np.cos(2.0 * np.pi * freqs / float(sample_rate))
        ).astype(np.float32)

        self.register_buffer("ath_db", torch.from_numpy(ath_db).float())  # [257]
        self.register_buffer("spread_pow", torch.from_numpy(spread_pow).float())  # [257, 257]
        self.register_buffer("pre_pow", torch.from_numpy(pre_pow).float())  # [257]

    def extract_continuous_kaldi128(self, wav_16k: Tensor) -> Tuple[Tensor, Tensor]:
        """Return ``(raw_spec_pow [B, 257, T], kaldi128_norm [B, 1, 128, T])`` at 100 fps."""
        if wav_16k.ndim == 1:
            wav_16k = wav_16k.unsqueeze(0)
        if wav_16k.ndim == 3 and wav_16k.shape[1] == 1:
            wav_16k = wav_16k.squeeze(1)
        if wav_16k.ndim != 2:
            raise ValueError(f"Expected 1D/2D waveform [B, T], got shape {tuple(wav_16k.shape)}")

        with torch.autocast(device_type=wav_16k.device.type, enabled=False):
            x = wav_16k.float()
            x = x - x.mean(dim=-1, keepdim=True)
            pad = (self.frame_length - self.frame_shift) // 2  # 120 -> exact T = T_wav // 160
            x_pad = F.pad(x, (pad, pad), mode="reflect")
            if x_pad.shape[-1] < self.frame_length:
                x_pad = F.pad(x_pad, (0, self.frame_length - x_pad.shape[-1]))

            frames_raw = x_pad.unfold(dimension=-1, size=self.frame_length, step=self.frame_shift)
            frames_dc = frames_raw - frames_raw.mean(dim=-1, keepdim=True)

            # Raw (un-preemphasized) STFT power for physical SPL / Bark masking
            f_raw_win = F.pad(frames_dc * self.window, (0, self.n_fft - self.frame_length))
            raw_spec_pow = torch.fft.rfft(f_raw_win, n=self.n_fft, dim=-1).abs().pow(2).transpose(1, 2)  # [B, 257, T]

            # Pre-emphasized STFT power matching ImageBind / Kaldi fbank
            if self.preemphasis != 0.0:
                offset = F.pad(frames_dc[:, :, :-1], (1, 0), mode="replicate")
                frames_pre = frames_dc - self.preemphasis * offset
            else:
                frames_pre = frames_dc
            f_pre_win = F.pad(frames_pre * self.window, (0, self.n_fft - self.frame_length))
            pre_spec_pow = torch.fft.rfft(f_pre_win, n=self.n_fft, dim=-1).abs().pow(2)  # [B, T, 257]

            mel_energy = torch.matmul(pre_spec_pow, self.mel_bank.T)  # [B, T, 128]
            fbank = torch.log(mel_energy.clamp_min(torch.finfo(torch.float32).eps)).transpose(1, 2)
            kaldi_norm = ((fbank - self.mean) / self.std).unsqueeze(1)  # [B, 1, 128, T]
            return raw_spec_pow, kaldi_norm

    @torch.no_grad()
    def forward(self, wav_16k: Tensor) -> Tuple[Tensor, Tensor]:
        """Compute continuous normalized Kaldi-128 spectrogram and matching psychoacoustic JND map.

        Returns:
            ``(kaldi128_norm, jnd_kaldi128)`` both with shape ``[B, 1, 128, T_frames]``.
        """
        with torch.autocast(device_type=wav_16k.device.type, enabled=False):
            raw_pow, kaldi_norm = self.extract_continuous_kaldi128(wav_16k)

            # Physical SPL calibration & Bark simultaneous masking on un-preemphasized power
            peak_pow = raw_pow.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            spl_scale = (10.0 ** (self.ref_spl_db / 10.0)) / peak_pow
            p_spl_linear = raw_pow * spl_scale

            masking_pow_spl = torch.matmul(self.spread_pow, p_spl_linear)
            ath_pow_spl = torch.pow(10.0, self.ath_db / 10.0)[None, :, None]
            theta_pow = torch.maximum(masking_pow_spl, ath_pow_spl) / spl_scale  # [B, 257, T]

            # Apply identical pre-emphasis gain to both signal and threshold before Kaldi 128-mel
            pre_w = self.pre_pow[None, :, None]
            mel_sig_pow = torch.matmul(self.mel_bank, raw_pow * pre_w).clamp_min(1e-10)  # [B, 128, T]
            mel_thr_pow = torch.matmul(self.mel_bank, theta_pow * pre_w).clamp_min(0.0)  # [B, 128, T]

            # Kaldi fbank is natural-log POWER divided by AUDIO_STD -> log1p(E_thr/E_sig) / std
            jnd_kaldi = torch.log1p(mel_thr_pow / mel_sig_pow) / self.std

            clip_max_sig = mel_sig_pow.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            silence_mask = mel_sig_pow < (1e-4 * clip_max_sig)
            jnd_kaldi = torch.where(
                silence_mask,
                jnd_kaldi.clamp(min=0.0, max=self.silence_max_jnd),
                jnd_kaldi.clamp(min=self.min_jnd, max=self.max_jnd),
            )
            return kaldi_norm, jnd_kaldi.unsqueeze(1)

    def slice_to_ib_clips(
        self,
        kaldi128_norm: Tensor,
        *,
        clips_per_video: int = 5,
        clip_duration: float = 2.0,
        target_length: int = 204,
    ) -> Tensor:
        """Slice continuous ``[B, 1, 128, T]`` Kaldi-128 into ImageBind's ``[B, S, 1, 128, 204]``."""
        if kaldi128_norm.ndim == 3:
            kaldi128_norm = kaldi128_norm.unsqueeze(1)
        B, C, F_bins, T_frames = kaldi128_norm.shape
        clip_samples = int(round(clip_duration * self.sample_rate))
        # Exact frame count produced by snip_edges=True on a 2s clip (198 frames at 16 kHz)
        real_clip_frames = max(1, (clip_samples - self.frame_length) // self.frame_shift + 1)
        pad_val = (0.0 - self.mean) / self.std

        duration_s = T_frames * (self.frame_shift / float(self.sample_rate))
        max_start_s = max(0.0, duration_s - clip_duration)
        if clips_per_video == 1:
            starts_s = [max(0.0, (duration_s - clip_duration) / 2.0)]
        else:
            starts_s = [max_start_s * i / (clips_per_video - 1) for i in range(clips_per_video)]

        pad_samples = (self.frame_length - self.frame_shift) // 2
        clips = []
        for st in starts_s:
            # Align centered continuous framing (pad=120) to Kaldi snip_edges=True framing
            s_f = int(round((st * self.sample_rate + pad_samples) / float(self.frame_shift)))
            s_f = min(s_f, max(0, T_frames - 1))
            chunk = kaldi128_norm[:, :, :, s_f : s_f + real_clip_frames]
            if chunk.shape[-1] < target_length:
                chunk = F.pad(chunk, (0, target_length - chunk.shape[-1]), mode="constant", value=pad_val)
            elif chunk.shape[-1] > target_length:
                chunk = chunk[:, :, :, :target_length]
            clips.append(chunk)
        return torch.stack(clips, dim=1)  # [B, S, 1, 128, 204]


class BigVGANVocoder(nn.Module):
    """Wrapper around NVIDIA BigVGAN-v2 (44.1 kHz, 128-band Slaney) for Mode 1 testing.

    Maps ImageBind's 16 kHz normalized HTK Kaldi-128 spectrograms to BigVGAN-v2's native
    44.1 kHz 128-band Slaney log-magnitude format (and resamples output waveforms back to
    16 kHz), or optionally feeds raw unmapped log-magnitude spectrograms (``raw_bigvgan=True``).
    """

    def __init__(
        self,
        repo_id: str = "nvidia/bigvgan_v2_44khz_128band_512x",
        *,
        device: str | torch.device = "cuda",
        use_cuda_kernel: bool = False,
        raw_bigvgan: bool = False,
        kaldi_sr: int = 16000,
        bigvgan_sr: int = 44100,
        bigvgan_n_fft: int = 2048,
        bigvgan_hop: int = 512,
        bigvgan_n_mels: int = 128,
        vocoder_model: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.repo_id = repo_id
        self.raw_bigvgan = raw_bigvgan
        self.kaldi_sr = kaldi_sr
        self.bigvgan_sr = bigvgan_sr
        self.bigvgan_hop = bigvgan_hop
        self.device_str = str(device)

        if vocoder_model is not None:
            self.model = vocoder_model
        else:
            import bigvgan

            self.model = bigvgan.BigVGAN.from_pretrained(repo_id, use_cuda_kernel=use_cuda_kernel)
            self.model.remove_weight_norm()
        self.model.eval().to(device)

        # Build deterministic [128_bigvgan, 128_kaldi] power-domain mapping matrix (0..8 kHz -> 0..22.05 kHz)
        kaldi_fb = _build_kaldi_htk_mel_bank(128, 256, kaldi_sr, 20.0, kaldi_sr / 2.0).numpy()  # [128, 257]
        freqs_16k = np.linspace(0.0, kaldi_sr / 2.0, 257)
        inv_pre_pow = 1.0 / (
            1.0 + 0.97 ** 2 - 2.0 * 0.97 * np.cos(2.0 * np.pi * freqs_16k / float(kaldi_sr))
        )
        # Non-negative lift from 128 Kaldi bins -> 257 16k FFT bins
        lift = kaldi_fb.T / (kaldi_fb.sum(axis=0, keepdims=True).T + 1e-8)  # [257, 128]

        # Evaluate BigVGAN's 44.1 kHz Slaney mel filterbank at the 257 frequencies in [0, 8000] Hz
        bv_fb_full = librosa.filters.mel(
            sr=bigvgan_sr,
            n_fft=bigvgan_n_fft,
            n_mels=bigvgan_n_mels,
            fmin=0.0,
            fmax=bigvgan_sr / 2.0,
            htk=False,
            norm="slaney",
        )  # [128, 1025]
        freqs_44k = np.linspace(0.0, bigvgan_sr / 2.0, bigvgan_n_fft // 2 + 1)
        bv_fb_at_16k = np.stack(
            [np.interp(freqs_16k, freqs_44k, bv_fb_full[b]) for b in range(bigvgan_n_mels)],
            axis=0,
        )  # [128, 257]
        mat = bv_fb_at_16k @ (inv_pre_pow[:, None] * lift)  # [128, 128]
        # Scale normalization so typical Kaldi-128 energies land in BigVGAN's log-mag dynamic range
        mat = mat / max(float(mat.max()), 1e-8)
        self.register_buffer("kaldi_to_bigvgan_mat", torch.from_numpy(mat.astype(np.float32)))

        import torchaudio

        self.resampler = torchaudio.transforms.Resample(orig_freq=bigvgan_sr, new_freq=kaldi_sr).to(device)

    def kaldi128_to_bigvgan_mel(self, kaldi128_norm: Tensor) -> Tensor:
        """Convert normalized Kaldi-128 ``[B, 1, 128, T]`` to BigVGAN-v2 ``[B, 128, T_bv]``."""
        x = kaldi128_norm.squeeze(1) if kaldi128_norm.ndim == 4 else kaldi128_norm
        x = x.float()
        log_pow = x * AUDIO_STD + AUDIO_MEAN

        if self.raw_bigvgan:
            return (0.5 * log_pow).clamp(-11.5129, 2.0)

        pow128 = torch.exp(log_pow.clamp(-30.0, 20.0))  # [B, 128, T]
        mat = self.kaldi_to_bigvgan_mat.to(device=x.device, dtype=x.dtype)
        bv_pow = torch.matmul(mat, pow128).clamp_min(1e-10)
        bv_log_mag = 0.5 * torch.log(bv_pow)  # natural-log magnitude

        # Resample time axis from 100 fps (16 kHz / 160) -> 86.13 fps (44.1 kHz / 512)
        T_in = bv_log_mag.shape[-1]
        duration_s = T_in * 160.0 / float(self.kaldi_sr)
        T_bv = max(1, int(round(duration_s * self.bigvgan_sr / float(self.bigvgan_hop))))
        if T_bv != T_in:
            bv_log_mag = F.interpolate(bv_log_mag, size=T_bv, mode="linear", align_corners=False)
        return bv_log_mag.clamp(-11.5129, 2.0)

    @torch.no_grad()
    def forward(self, kaldi128_norm: Tensor) -> Tensor:
        """Synthesize 16 kHz float32 waveform ``[B, T_wav]`` from Kaldi-128 ``[B, 1, 128, T]``."""
        mel_bv = self.kaldi128_to_bigvgan_mel(kaldi128_norm)
        wav_44k = self.model(mel_bv).float()
        if wav_44k.ndim == 3:
            wav_44k = wav_44k.squeeze(1)
        wav_16k = self.resampler.to(wav_44k.device)(wav_44k)
        return wav_16k

