"""Psychoacoustic Audio JND, AudioLDM 64-Mel Extraction, Vocoder Wrapper, and GPU Audio Preprocessors.

Provides the audio-domain components for Stage 1 of JND-guided adversarial illusions:
1. ``PsychoacousticAudioJND``: Computes AudioLDM-compatible 16 kHz 64-bin Slaney log-mel
   spectrograms together with a per-(mel-bin, frame) psychoacoustic masking JND map based
   on Terhardt's Absolute Threshold of Hearing (ATH) and Zwicker Bark-scale simultaneous
   frequency masking.
2. ``project_audio_to_jnd``: JND-calibrated L_inf projection for unbounded log-mel tensors,
   mirroring ``Generate_JND_Matrix.project_to_jnd``.
3. ``ImageBindKaldiMelGPU``: Fast GPU-native PyTorch equivalent of ImageBind's
   ``waveform2melspec`` (16 kHz, 128-bin HTK Kaldi fbank, N x 2s clips, normalized),
   eliminating CPU<->GPU transfers inside high-query black-box attacks.
4. ``AudioCLIPWaveformPreprocessorGPU``: GPU-native polyphase resampler converting 16 kHz
   vocoded waveforms to AudioCLIP's 44.1 kHz input format without CPU roundtrips.
5. ``build_audio_encoder_preprocessor``: Factory selecting the encoder-specific waveform
   preprocessor (ImageBind vs. AudioCLIP).
6. ``AudioLDMVocoder``: Thin wrapper around ``cvssp/audioldm-m-full``'s pretrained
   ``SpeechT5HifiGan`` vocoder (16 kHz, 64 Slaney mel bins, pretrained on AudioSet + AudioCaps).
"""

from __future__ import annotations

import math
from typing import Callable, Sequence, Tuple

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

    def dirty_clips_mask(self, total_samples: int, wav_starts: Tensor, wav_ends: Tensor) -> Tensor:
        """Return a [B, clips_per_video] boolean mask of clips overlapping [wav_starts[i], wav_ends[i])."""
        pts = self._clip_timepoints(total_samples)
        clip_starts = torch.tensor([s for s, _ in pts], device=wav_starts.device, dtype=torch.long)
        clip_ends = torch.tensor([e for _, e in pts], device=wav_starts.device, dtype=torch.long)
        return (wav_starts[:, None] < clip_ends[None, :]) & (wav_ends[:, None] > clip_starts[None, :])

    def encode_selected_clips(
        self,
        wav_batch: Tensor,
        example_indices: Tensor,
        clip_indices: Tensor,
    ) -> Tensor:
        """Extract normalized Kaldi 128-mel inputs [M, 1, 128, 204] only for selected (example, clip) pairs."""
        if wav_batch.ndim == 1:
            wav_batch = wav_batch.unsqueeze(0)
        M = int(example_indices.numel())
        if M == 0:
            return wav_batch.new_empty((0, 1, self.num_mel_bins, self.target_length), dtype=torch.float32)

        _, T_wav = wav_batch.shape
        pts = self._clip_timepoints(T_wav)
        target_clip_samples = int(round(self.clip_duration * self.sample_rate))

        if all((e - s) == target_clip_samples for s, e in pts):
            clip_starts = torch.tensor([s for s, _ in pts], device=wav_batch.device, dtype=torch.long)
            selected_starts = clip_starts[clip_indices]
            sample_offsets = torch.arange(target_clip_samples, device=wav_batch.device, dtype=torch.long)
            selected_clips = wav_batch[
                example_indices[:, None],
                selected_starts[:, None] + sample_offsets[None, :],
            ]
        else:
            # Handle short clips (< clip_duration) or boundary rounding identically to forward()
            ex_list = example_indices.tolist()
            cl_list = clip_indices.tolist()
            clips = []
            for ex_i, cl_i in zip(ex_list, cl_list):
                s_idx, e_idx = pts[cl_i]
                c = wav_batch[ex_i, s_idx:e_idx]
                if c.shape[-1] < target_clip_samples:
                    c = F.pad(c, (0, target_clip_samples - c.shape[-1]))
                clips.append(c)
            selected_clips = torch.stack(clips, dim=0)

        fbanks = self.waveform_clip_to_fbank(selected_clips)  # [M, 1, 128, 204]
        return (fbanks - self.mean) / self.std


class AudioCLIPWaveformPreprocessorGPU(nn.Module):
    """GPU-native waveform resampler preparing 16 kHz vocoded audio for AudioCLIP (44.1 kHz).

    AudioCLIP's ``ESResNeXtFBSP`` audio tower expects float32 waveforms in ``[-1, 1]``
    sampled at 44,100 Hz (matching ``dataset_utils.AudioDataset``). Resampling AudioLDM's
    16 kHz vocoded waveforms to 44.1 kHz on GPU maps 0-8 kHz to AudioCLIP's exact physical
    frequency bins with zero CPU roundtrips.
    """

    def __init__(
        self,
        orig_sample_rate: int = 16000,
        target_sample_rate: int = 44100,
    ) -> None:
        super().__init__()
        self.orig_sample_rate = int(orig_sample_rate)
        self.target_sample_rate = int(target_sample_rate)
        if self.orig_sample_rate != self.target_sample_rate:
            import torchaudio

            self.resampler: nn.Module | None = torchaudio.transforms.Resample(
                orig_freq=self.orig_sample_rate,
                new_freq=self.target_sample_rate,
            )
        else:
            self.resampler = None

    def forward(self, wav_batch: Tensor) -> Tensor:
        """Convert [B, T_orig] (or [T_orig]) waveforms to [B, T_target] float32 AudioCLIP inputs."""
        if wav_batch.ndim == 1:
            wav_batch = wav_batch.unsqueeze(0)
        if wav_batch.ndim == 3 and wav_batch.shape[1] == 1:
            wav_batch = wav_batch.squeeze(1)
        if wav_batch.ndim != 2:
            raise ValueError(f"Expected 1D/2D waveform [B, T], got shape {tuple(wav_batch.shape)}")

        with torch.autocast(device_type=wav_batch.device.type, enabled=False):
            x = wav_batch.float()
            if self.resampler is not None:
                x = self.resampler(x)
            return x


def build_audio_encoder_preprocessor(
    model_flag: str,
    *,
    sample_rate: int = 16000,
    clips_per_video: int = 3,
    audioclip_sample_rate: int = 44100,
) -> nn.Module:
    """Return the GPU waveform-to-encoder-input preprocessor for a supported audio encoder."""
    if model_flag == "imagebind":
        return ImageBindKaldiMelGPU(
            sample_rate=sample_rate,
            clips_per_video=clips_per_video,
        )
    if model_flag in ("audioclip", "audioclip_partial"):
        return AudioCLIPWaveformPreprocessorGPU(
            orig_sample_rate=sample_rate,
            target_sample_rate=audioclip_sample_rate,
        )
    raise NotImplementedError(f"Unsupported vocoded audio model_flag={model_flag!r}")


def compute_hifigan_receptive_field_frames(
    config,
    *,
    conv_pre_kernel: int = 7,
    conv_post_kernel: int = 7,
    safety_margin: int = 2,
) -> Tuple[int, int]:
    """Compute ``(hop_length, receptive_field_frames)`` for a HiFi-GAN vocoder config.

    Returns a conservative upper bound on the one-sided receptive field (in mel frames) of a
    purely local HiFi-GAN (``conv_pre`` + ``ConvTranspose1d`` upsamplers + dilated residual
    blocks + ``conv_post``). Because ``SpeechT5HifiGan`` has no cross-time normalization, any
    output sample further than ``receptive_field_frames`` from a mel edit or window boundary
    is mathematically unaffected by it.
    """
    upsample_rates = list(config.upsample_rates)
    upsample_kernel_sizes = list(config.upsample_kernel_sizes)
    resblock_kernel_sizes = list(config.resblock_kernel_sizes)
    resblock_dilation_sizes = list(config.resblock_dilation_sizes)

    rf_frames = (int(conv_pre_kernel) - 1) / 2.0
    cum_stride = 1
    for rate, uk in zip(upsample_rates, upsample_kernel_sizes):
        cum_stride *= int(rate)
        rf_frames += (int(uk) + int(rate) - 2) / (2.0 * cum_stride)
        max_res_samples = max(
            sum(((int(rk) - 1) // 2) * (int(d) + 1) for d in dilations)
            for rk, dilations in zip(resblock_kernel_sizes, resblock_dilation_sizes)
        )
        rf_frames += max_res_samples / float(cum_stride)

    rf_frames += ((int(conv_post_kernel) - 1) / 2.0) / float(cum_stride)
    return int(cum_stride), int(math.ceil(rf_frames)) + int(safety_margin)


def vocode_mel_delta(
    vocoder_fn: Callable[[Tensor], Tensor],
    mel_new: Tensor,
    wav_base: Tensor,
    t0s: Tensor | Sequence[int],
    patch_width: int,
    *,
    hop_length: int,
    receptive_field_frames: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Locally re-vocode only the receptive-field window around each example's mutated patch.

    Given ``mel_new`` that differs from ``mel_base`` only on frames ``[t0_i, t0_i + patch_width)``,
    feeds ``W = patch_width + 4 * rf`` frames into ``vocoder_fn`` so that the spliced interior
    ``[aff_start_i, aff_start_i + patch_width + 2 * rf)`` has at least ``rf`` frames of true mel
    context on each side (or aligns flush with the true spectrogram boundary ``0`` / ``T``).

    Returns:
        ``(wav_new, wav_starts, wav_ends)`` where ``[wav_starts[i], wav_ends[i])`` is the exact
        sample interval updated in ``wav_new[i]``.
    """
    if mel_new.ndim == 4:
        mel = mel_new.squeeze(1)
    elif mel_new.ndim == 3:
        mel = mel_new
    else:
        raise ValueError(f"Expected [B, 1, C, T] or [B, C, T], got {tuple(mel_new.shape)}")

    _, F_bins, T = mel.shape
    hop = int(hop_length)
    rf = int(receptive_field_frames)
    s = int(patch_width)
    t0_t = torch.as_tensor(t0s, device=mel.device, dtype=torch.long)

    tail_extra = int(wav_base.shape[-1]) - T * hop
    win_len = s + 4 * rf
    splice_len = s + 2 * rf

    def _full_fallback() -> Tuple[Tensor, Tensor, Tensor]:
        wav_full = vocoder_fn(mel)
        if wav_full.ndim == 1:
            wav_full = wav_full.unsqueeze(0)
        aff_s = (t0_t - rf).clamp(min=0)
        aff_e = (t0_t + s + rf).clamp(max=T)
        w_starts = (aff_s * hop).clamp(max=wav_full.shape[-1])
        w_ends = (aff_e * hop + max(0, tail_extra)).clamp(max=wav_full.shape[-1])
        return wav_full, w_starts, w_ends

    # Fall back to full vocoding if the local window covers the whole spectrogram or alignment differs
    if not (0 <= tail_extra < hop) or win_len >= T:
        return _full_fallback()

    win_starts = (t0_t - 2 * rf).clamp(0, T - win_len)
    aff_starts = (t0_t - rf).clamp(0, T - splice_len)

    w_offsets = torch.arange(win_len, device=mel.device, dtype=torch.long)
    mel_idx = (win_starts[:, None] + w_offsets[None, :]).unsqueeze(1).expand(-1, F_bins, -1)
    mel_win = torch.gather(mel, dim=2, index=mel_idx)  # [B, F_bins, win_len]

    wav_win = vocoder_fn(mel_win)  # [B, win_len * hop + tail_extra]
    if wav_win.ndim == 1:
        wav_win = wav_win.unsqueeze(0)
    if wav_win.shape[-1] != win_len * hop + tail_extra:
        return _full_fallback()

    splice_samples = splice_len * hop + tail_extra
    s_offsets = torch.arange(splice_samples, device=mel.device, dtype=torch.long)
    rel_starts = (aff_starts - win_starts) * hop
    wav_patch = torch.gather(wav_win, dim=1, index=rel_starts[:, None] + s_offsets[None, :])

    wav_starts = aff_starts * hop
    wav_ends = wav_starts + splice_samples
    wav_new = wav_base.clone()
    wav_new.scatter_(
        dim=1,
        index=wav_starts[:, None] + s_offsets[None, :],
        src=wav_patch.to(dtype=wav_new.dtype),
    )
    return wav_new, wav_starts, wav_ends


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

        conv_pre_k = (
            int(self.vocoder.conv_pre.kernel_size[0])
            if hasattr(self.vocoder, "conv_pre")
            else 7
        )
        conv_post_k = (
            int(self.vocoder.conv_post.kernel_size[0])
            if hasattr(self.vocoder, "conv_post")
            else 7
        )
        self.hop_length, self.receptive_field_frames = compute_hifigan_receptive_field_frames(
            self.vocoder.config,
            conv_pre_kernel=conv_pre_k,
            conv_post_kernel=conv_post_k,
        )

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
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        return wav

    @torch.no_grad()
    def vocode_delta(
        self,
        mel_new: Tensor,
        wav_base: Tensor,
        t0s: Tensor | Sequence[int],
        patch_width: int,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Locally re-vocode around each example's ``[t0, t0 + patch_width)`` patch and splice into ``wav_base``."""
        return vocode_mel_delta(
            self.forward,
            mel_new,
            wav_base,
            t0s,
            patch_width,
            hop_length=self.hop_length,
            receptive_field_frames=self.receptive_field_frames,
        )
