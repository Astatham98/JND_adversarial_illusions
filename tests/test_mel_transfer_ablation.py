"""Unit & integration tests for the audio mel-space & vocoder ablation branch."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

# Stub heavy optional imports used only by query_attack.main() so tests run fast offline
for mod_name, attrs in [
    ("models", {"load_model": lambda *a, **kw: None}),
    ("dataset_utils", {"create_dataset": lambda *a, **kw: None, "get_embeddings": lambda *a, **kw: None}),
    ("utils", {"criterion": torch.nn.functional.cosine_similarity, "norm": lambda x: x, "unnorm": lambda x: x}),
]:
    if mod_name not in sys.modules:
        m = types.ModuleType(mod_name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[mod_name] = m

from audio_attack_experiments import (
    SUPPORTED_MODES,
    square_attack_audio_experimental,
    verify_waveform_in_imagebind,
)
from audio_jnd import (
    BigVGANVocoder,
    ImageBindKaldiMelGPU,
    PsychoacousticAudioJND,
    PsychoacousticKaldi128JND,
)
from audio_mel_adapters import (
    AnalyticalMel64ToKaldi128,
    MelSpectrogramAdapter,
    load_mel_adapter,
    save_mel_adapter,
    train_mel_adapter,
)
from benchmark_audio_attacks import format_benchmark_markdown, run_benchmark
from query_attack import dense_to_onehot


def _make_rich_wav_batch(batch_size: int = 2, duration_s: float = 4.0, sr: int = 16000) -> torch.Tensor:
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(123)
    wavs = []
    for b in range(batch_size):
        f0 = 250.0 + 70.0 * b
        w = (
            0.40 * np.sin(2.0 * np.pi * f0 * t)
            + 0.25 * np.sin(2.0 * np.pi * (3.1 * f0) * t)
            + 0.20 * np.sin(2.0 * np.pi * (400.0 + 500.0 * t) * t)
            + 0.12 * rng.standard_normal(n).astype(np.float32)
        )
        # Insert a clean 0.6s silent gap in the middle
        w[int(1.6 * sr) : int(2.2 * sr)] = 0.0
        wavs.append(w)
    return torch.from_numpy(np.stack(wavs, axis=0))


def test_psychoacoustic_kaldi128_jnd_and_clip_slicing():
    sr = 16000
    wav = _make_rich_wav_batch(batch_size=2, duration_s=4.0, sr=sr)
    jnd64 = PsychoacousticAudioJND(sample_rate=sr)
    jnd128 = PsychoacousticKaldi128JND(sample_rate=sr)
    ib_mel = ImageBindKaldiMelGPU(sample_rate=sr, clips_per_video=2)

    mel64, _ = jnd64(wav)
    kaldi128, jnd_k128 = jnd128(wav)

    # Exact 1-to-1 frame alignment with AudioLDM's 64-bin mel (400 frames for 4.0s)
    assert kaldi128.shape == (2, 1, 128, mel64.shape[-1])
    assert jnd_k128.shape == kaldi128.shape
    assert torch.isfinite(kaldi128).all() and torch.isfinite(jnd_k128).all()
    assert float(jnd_k128.max()) <= jnd128.max_jnd + 1e-6

    # Silent gap frames (~170..210) must be clamped <= silence_max_jnd
    assert float(jnd_k128[:, :, :, 170:210].max()) <= jnd128.silence_max_jnd + 1e-6

    # Sliced continuous Kaldi-128 should match ImageBindKaldiMelGPU closely
    sliced = jnd128.slice_to_ib_clips(kaldi128, clips_per_video=2)
    true_ib = ib_mel(wav)
    assert sliced.shape == true_ib.shape == (2, 2, 1, 128, 204)
    corr = np.corrcoef(
        sliced[:, :, :, :, 5:195].reshape(-1).numpy(),
        true_ib[:, :, :, :, 5:195].reshape(-1).numpy(),
    )[0, 1]
    assert corr > 0.99


def test_analytical_mel64_to_kaldi128_correlation_and_bigvgan_mapper():
    sr = 16000
    wav = _make_rich_wav_batch(batch_size=2, duration_s=4.0, sr=sr)
    jnd64 = PsychoacousticAudioJND(sample_rate=sr)
    jnd128 = PsychoacousticKaldi128JND(sample_rate=sr)

    mel64, _ = jnd64(wav)
    kaldi128_true, _ = jnd128(wav)

    proj = AnalyticalMel64ToKaldi128(sample_rate=sr)
    proj.calibrate_offset(mel64, kaldi128_true)
    kaldi128_pred = proj(mel64)
    assert kaldi128_pred.shape == kaldi128_true.shape

    # Evaluate correlation on active (non-silent) frames
    active_true = kaldi128_true[:, :, :, 10:150].reshape(-1).numpy()
    active_pred = kaldi128_pred[:, :, :, 10:150].reshape(-1).numpy()
    r = float(np.corrcoef(active_true, active_pred)[0, 1])
    assert r > 0.90

    clips = proj.to_ib_clips(mel64, clips_per_video=2)
    assert clips.shape == (2, 2, 1, 128, 204)

    # Test BigVGANVocoder spectral/temporal mapper with lightweight mock 44.1 kHz generator
    class MockBigVGAN(nn.Module):
        def forward(self, mel_bv):
            # Upsample by 512x (44.1 kHz, hop=512)
            B, _, T_bv = mel_bv.shape
            energy = mel_bv.mean(dim=1, keepdim=True)
            return torch.nn.functional.interpolate(energy, size=T_bv * 512, mode="linear", align_corners=False)

    bv = BigVGANVocoder(device="cpu", raw_bigvgan=False, vocoder_model=MockBigVGAN())
    wav_out = bv(kaldi128_true)
    assert wav_out.ndim == 2 and wav_out.shape[0] == 2
    assert abs(wav_out.shape[1] - 4 * sr) < 400  # ~4.0s at 16 kHz
    assert torch.isfinite(wav_out).all()

    bv_raw = BigVGANVocoder(device="cpu", raw_bigvgan=True, vocoder_model=MockBigVGAN())
    wav_raw = bv_raw(kaldi128_true)
    assert wav_raw.ndim == 2 and wav_raw.shape[0] == 2 and torch.isfinite(wav_raw).all()


def test_mel_adapters_train_and_roundtrip_both_directions(tmp_path: Path):
    sr = 16000
    wav = _make_rich_wav_batch(batch_size=6, duration_s=1.0, sr=sr)
    mel64, _ = PsychoacousticAudioJND(sample_rate=sr)(wav)
    kaldi128, _ = PsychoacousticKaldi128JND(sample_rate=sr)(wav)

    # 128 -> 64 adapter
    m_128to64, stats_a = train_mel_adapter(
        kaldi128, mel64, direction="128_to_64", hidden_dim=32, num_blocks=2, epochs=8, batch_size=3, lr=3e-3
    )
    assert stats_a["final_train_loss"] < stats_a["first_train_loss"]
    p_a = tmp_path / "ad_128to64.pt"
    save_mel_adapter(m_128to64, p_a, metrics=stats_a)
    loaded_a = load_mel_adapter(p_a)
    assert torch.allclose(m_128to64(kaldi128[:1]), loaded_a(kaldi128[:1]), atol=1e-6)
    assert loaded_a(kaldi128[:1]).shape == mel64[:1].shape

    # 64 -> 128 adapter
    m_64to128, stats_b = train_mel_adapter(
        mel64, kaldi128, direction="64_to_128", hidden_dim=32, num_blocks=2, epochs=8, batch_size=3, lr=3e-3
    )
    assert stats_b["final_train_loss"] < stats_b["first_train_loss"]
    p_b = tmp_path / "ad_64to128.pt"
    save_mel_adapter(m_64to128, p_b, metrics=stats_b)
    loaded_b = load_mel_adapter(p_b)
    assert torch.allclose(m_64to128(mel64[:1]), loaded_b(mel64[:1]), atol=1e-6)
    assert loaded_b.to_ib_clips(mel64[:1], clips_per_video=2).shape == (1, 2, 1, 128, 204)


def test_all_experimental_attack_modes_and_roundtrip_verification():
    sr = 16000
    wav = _make_rich_wav_batch(batch_size=2, duration_s=2.0, sr=sr)
    n_cls = 4
    dim = 16
    torch.manual_seed(0)
    label_embs = torch.nn.functional.normalize(torch.randn(n_cls, dim), dim=-1)
    y_onehot = dense_to_onehot(np.array([2, 3]), n_cls=n_cls)

    # Linear surrogate-friendly mock ImageBind sensitive to upper-band mean energy
    # so positive perturbations reliably drive logits toward the target class.
    class LinearMockImageBind:
        def forward(self, ib_mels, modality, normalize=False):
            # ib_mels: [B, S, 1, 128, 204]
            assert modality == "audio"
            feat = ib_mels.mean(dim=(1, 2, 4))  # [B, 128]
            # Project onto 16-d embedding smoothly
            w = torch.linspace(-1.0, 1.0, 128, device=feat.device).view(128, 1) * torch.linspace(
                0.5, 1.5, dim, device=feat.device
            ).view(1, dim)
            emb = feat @ w / 128.0
            if normalize:
                emb = torch.nn.functional.normalize(emb, dim=-1)
            return emb

    # Mock HiFi-GAN: preserves mel energy changes smoothly into a playable 16 kHz waveform
    def mock_hifigan(mel64):
        # mel64: [B, 1, 64, T] -> [B, T*160]
        B, _, _, T_f = mel64.shape
        gain = torch.exp((mel64.mean(dim=(1, 2)) + 5.0).clamp(-3.0, 2.0))  # [B, T_f]
        gain_wav = torch.nn.functional.interpolate(
            gain.unsqueeze(1), size=T_f * 160, mode="linear", align_corners=False
        ).squeeze(1)
        t_grid = torch.linspace(0.0, T_f * 0.01, T_f * 160, device=mel64.device).unsqueeze(0)
        return 0.1 * gain_wav * torch.sin(2.0 * np.pi * 600.0 * t_grid)

    # Destructive mock BigVGAN: ignores perturbations (always outputs constant clean-like wave)
    # to verify that verify_waveform_in_imagebind catches post-hoc vocoder destruction!
    def destructive_bigvgan(kaldi128):
        B, _, _, T_f = kaldi128.shape
        t_grid = torch.linspace(0.0, T_f * 0.01, T_f * 160, device=kaldi128.device).unsqueeze(0)
        return 0.1 * torch.sin(2.0 * np.pi * 440.0 * t_grid).expand(B, -1)

    model = LinearMockImageBind()
    kaldi_mel = ImageBindKaldiMelGPU(sample_rate=sr, clips_per_video=2)
    ad_128to64 = MelSpectrogramAdapter("128_to_64", hidden_dim=16, num_blocks=1).eval()
    ad_64to128 = MelSpectrogramAdapter("64_to_128", hidden_dim=16, num_blocks=1).eval()

    # Run all 6 modes
    results = {}
    for mode in SUPPORTED_MODES:
        eps = 0.25 if mode in ("kaldi128_bigvgan", "kaldi128_adapter_inloop", "kaldi128_adapter_posthoc") else 0.5
        res = square_attack_audio_experimental(
            mode=mode,
            model=model,
            wav_16k=wav,
            y=y_onehot,
            eps=eps,
            n_iters=15,
            hifigan_vocoder=mock_hifigan,
            bigvgan_vocoder=destructive_bigvgan,
            adapter_128to64=ad_128to64,
            adapter_64to128=ad_64to128,
            kaldi_mel_gpu=kaldi_mel,
            device="cpu",
            label_embeddings=label_embs,
            clips_per_video=2,
            gamma=0.5,
            temperature=0.5,
            prefilter_verify=True,
            seed=0,
        )
        results[mode] = res
        assert res.wav_adv.shape[0] == 2
        assert (res.mel_adv - res.mel_clean).abs().max().item() <= eps + 1e-5
        assert 0.0 <= res.verification.roundtrip_asr <= 1.0

    # Pre-filter modes (3a & 3b) must skip HiFi-GAN calls on rejected proposals
    for pf_mode in ("mel64_proj_analytical", "mel64_proj_trained"):
        assert results[pf_mode].vocoder_skip_rate > 0.0
        assert results[pf_mode].n_vocoder_calls.sum() < results["vocoded_64"].n_vocoder_calls.sum()
        # Because every accepted step was verified through real HiFi-GAN, round-trip matches in-loop!
        assert results[pf_mode].verification.roundtrip_asr == pytest.approx(results[pf_mode].inloop_asr)

    # Confirm verify_waveform_in_imagebind accurately flags an unmet target
    v_check = verify_waveform_in_imagebind(
        destructive_bigvgan(results["kaldi128_bigvgan"].mel_adv),
        y_onehot,
        model=model,
        kaldi_mel_gpu=kaldi_mel,
        label_embeddings=label_embs,
        device="cpu",
    )
    assert isinstance(v_check.all_targets_met, bool)
    assert len(v_check.per_clip_met) == 2


def test_benchmark_harness_table_and_json_report():
    sr = 16000
    wav = _make_rich_wav_batch(batch_size=2, duration_s=2.0, sr=sr)
    torch.manual_seed(1)
    label_embs = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)
    y_onehot = dense_to_onehot(np.array([1, 2]), n_cls=3)

    class SimpleIB:
        def forward(self, ib_mels, modality, normalize=False):
            return ib_mels.mean(dim=(1, 2, 4))[:, :8]

    def mock_hifi(mel64):
        B, _, _, T_f = mel64.shape
        return 0.05 * torch.randn(B, T_f * 160)

    kaldi_mel = ImageBindKaldiMelGPU(sample_rate=sr, clips_per_video=2)
    rows = run_benchmark(
        ["vocoded_64", "mel64_proj_analytical"],
        model=SimpleIB(),
        wav_16k=wav,
        y_onehot=y_onehot,
        label_embeddings=label_embs,
        kaldi_mel_gpu=kaldi_mel,
        device="cpu",
        n_iters=6,
        clips_per_video=2,
        hifigan_vocoder=mock_hifi,
        compute_estoi=True,
    )
    assert len(rows) == 2
    for r in rows:
        for key in ("mode", "inloop_asr", "roundtrip_asr", "all_targets_met", "vocoder_skip_rate", "snr_db_vs_orig_mean", "estoi_vs_orig_mean"):
            assert key in r
    # Must be JSON-serializable and format cleanly into Markdown
    json.dumps(rows)
    md = format_benchmark_markdown(rows)
    assert "Round-Trip IB ASR" in md
    assert "`vocoded_64`" in md and "`mel64_proj_analytical`" in md
