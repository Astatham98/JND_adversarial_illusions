"""Unit tests for Stage 1: Audio JND, GPU Kaldi Mel, Vocoded Square Attack, and TOML configs."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torchaudio

from audio_jnd import (
    AUDIO_MEAN,
    AUDIO_STD,
    AudioCLIPWaveformPreprocessorGPU,
    ImageBindKaldiMelGPU,
    PsychoacousticAudioJND,
    build_audio_encoder_preprocessor,
    project_audio_to_jnd,
)


def test_psychoacoustic_audio_jnd_shapes_and_silence_capping():
    sr = 16000
    t = torch.linspace(0, 2.0, 2 * sr)
    # First second: 1 kHz loud sine wave; second second: silence
    wav = torch.zeros(2, 2 * sr)
    wav[0, :sr] = 0.5 * torch.sin(2 * np.pi * 1000.0 * t[:sr])
    wav[1] = 0.2 * torch.randn(2 * sr)

    jnd_mod = PsychoacousticAudioJND(sample_rate=sr)
    mel64, jnd = jnd_mod(wav)

    assert mel64.shape == jnd.shape
    assert mel64.ndim == 4 and mel64.shape[0] == 2 and mel64.shape[1] == 1 and mel64.shape[2] == 64
    assert torch.isfinite(mel64).all()
    assert torch.isfinite(jnd).all()
    assert (jnd >= 0).all()

    # Silent tail of clip 0 should be tightly capped (<= silence_max_jnd = 0.05)
    silent_tail = jnd[0, 0, :, -40:]
    assert float(silent_tail.max()) <= 0.05 + 1e-6


def test_project_audio_to_jnd_bounds_and_unbounded_log_mel():
    clean = torch.full((2, 1, 64, 50), -7.5)
    jnd = torch.linspace(0.1, 1.0, 64 * 50).reshape(1, 1, 64, 50).repeat(2, 1, 1, 1)
    candidate = clean + 10.0  # huge positive perturbation

    # gamma=0 -> uniform eps around clean (still negative, NOT clamped to [0, 1])
    proj_uniform = project_audio_to_jnd(candidate, clean, jnd, eps=0.5, gamma=0.0)
    assert torch.allclose(proj_uniform, clean + 0.5, atol=1e-6)

    # gamma=1 -> strictly proportional to jnd / jnd_max * eps
    proj_jnd = project_audio_to_jnd(candidate, clean, jnd, eps=0.5, gamma=1.0)
    expected = clean + 0.5 * (jnd / jnd.amax(dim=(-3, -2, -1), keepdim=True))
    assert torch.allclose(proj_jnd, expected, atol=1e-6)
    assert (proj_jnd < 0).all()  # must preserve negative log-mel domain


def test_imagebind_kaldi_mel_gpu_matches_torchaudio_kaldi_fbank():
    torch.manual_seed(42)
    sr = 16000
    wav_clip = 0.3 * torch.randn(1, 2 * sr)

    # Reference: exact ImageBind imagebind.data.waveform2melspec logic
    w_ref = wav_clip.clone()
    w_ref -= w_ref.mean()
    fbank_ref = torchaudio.compliance.kaldi.fbank(
        w_ref,
        htk_compat=True,
        sample_frequency=sr,
        use_energy=False,
        window_type="hanning",
        num_mel_bins=128,
        dither=0.0,
        frame_length=25,
        frame_shift=10,
    ).transpose(0, 1)  # [128, n_frames]
    pad = 204 - fbank_ref.shape[1]
    fbank_ref = torch.nn.functional.pad(fbank_ref, (0, pad), mode="constant", value=0.0).unsqueeze(0)

    gpu_mel = ImageBindKaldiMelGPU(sample_rate=sr)
    fbank_gpu = gpu_mel.waveform_clip_to_fbank(wav_clip).squeeze(0)

    assert fbank_gpu.shape == fbank_ref.shape == (1, 128, 204)
    max_diff = float((fbank_gpu - fbank_ref).abs().max())
    assert max_diff < 1e-3, f"GPU Kaldi fbank drifted from torchaudio reference: max_diff={max_diff}"

    # Verify full 3-clip normalized output shape and normalization stats
    full_wav = 0.2 * torch.randn(2, 10 * sr)
    out = gpu_mel(full_wav)
    assert out.shape == (2, 3, 1, 128, 204)
    assert torch.isfinite(out).all()


def test_load_query_configs_and_modality_flags():
    import sys
    import types

    # Avoid importing heavy optional model deps when only testing config & attack helpers
    dummy_models = types.ModuleType("models")
    dummy_models.load_model = lambda *a, **kw: None
    dummy_dataset = types.ModuleType("dataset_utils")
    dummy_dataset.create_dataset = lambda *a, **kw: None
    dummy_dataset.get_embeddings = lambda *a, **kw: None
    dummy_utils = types.ModuleType("utils")
    dummy_utils.criterion = torch.nn.functional.cosine_similarity
    dummy_utils.norm = lambda x: x
    dummy_utils.unnorm = lambda x: x
    sys.modules.setdefault("models", dummy_models)
    sys.modules.setdefault("dataset_utils", dummy_dataset)
    sys.modules.setdefault("utils", dummy_utils)

    from query_attack import load_query_config

    cfg_aud = load_query_config("audiocaps", "imagebind-audio")
    assert cfg_aud["modality"] == "audio"
    assert cfg_aud["audio_repr"] == "waveform_16k"
    assert cfg_aud["normalize_embeddings"] is False
    assert cfg_aud["use_jnd"] is True
    assert 0.0 < cfg_aud["epsilon"] <= 1.0
    assert cfg_aud["temperature"] == pytest.approx(0.5)
    assert cfg_aud["clips_per_video"] == 5

    # 5 clips of 2s across 10s should tile contiguously [0..2, 2..4, 4..6, 6..8, 8..10]
    pts5 = ImageBindKaldiMelGPU(sample_rate=16000, clips_per_video=5)._clip_timepoints(160000)
    assert pts5 == [(0, 32000), (32000, 64000), (64000, 96000), (96000, 128000), (128000, 160000)]

    cfg_img_ib = load_query_config("imagenet", "imagebind")
    assert cfg_img_ib["modality"] == "vision"
    assert cfg_img_ib["normalize_embeddings"] is True
    assert cfg_img_ib["use_jnd"] is True
    assert cfg_img_ib["temperature"] == pytest.approx(0.5)
    assert cfg_img_ib["clips_per_video"] == 3

    cfg_img_ac = load_query_config("imagenet", "audioclip")
    assert cfg_img_ac["normalize_embeddings"] is True

    cfg_aud_ac = load_query_config("audiocaps", "audioclip-audio")
    assert cfg_aud_ac["model_flag"] == "audioclip"
    assert cfg_aud_ac["dataset_flag"] == "audiocaps"
    assert cfg_aud_ac["modality"] == "audio"
    assert cfg_aud_ac["audio_repr"] == "waveform_16k"
    assert cfg_aud_ac["sample_rate"] == 16000
    assert cfg_aud_ac["audioclip_sample_rate"] == 44100
    assert cfg_aud_ac["normalize_embeddings"] is False
    assert cfg_aud_ac["use_jnd"] is True
    assert cfg_aud_ac["epsilon"] == pytest.approx(0.5)


def test_audioclip_waveform_preprocessor_and_factory():
    sr_in, sr_out = 16000, 44100
    t = torch.linspace(0.0, 1.0, sr_in + 1)[:-1]
    tone_1k = 0.5 * torch.sin(2.0 * np.pi * 1000.0 * t)
    wav_batch = torch.stack([tone_1k, 0.2 * torch.randn(sr_in)], dim=0)

    preproc = AudioCLIPWaveformPreprocessorGPU(orig_sample_rate=sr_in, target_sample_rate=sr_out)
    out = preproc(wav_batch)
    assert out.shape == (2, sr_out)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()

    # 1 kHz tone at 16 kHz must stay centered at 1 kHz after 44.1 kHz resampling
    freqs = np.fft.rfftfreq(sr_out, d=1.0 / sr_out)
    peak_hz = float(freqs[np.argmax(np.abs(np.fft.rfft(out[0].numpy())))])
    assert abs(peak_hz - 1000.0) <= 2.0

    # 1D input and identity sample rate pass-through
    out_1d = preproc(tone_1k)
    assert out_1d.shape == (1, sr_out)
    ident = AudioCLIPWaveformPreprocessorGPU(orig_sample_rate=sr_out, target_sample_rate=sr_out)
    assert ident.resampler is None
    assert torch.allclose(ident(out), out)

    # Factory routing
    assert isinstance(build_audio_encoder_preprocessor("imagebind", clips_per_video=5), ImageBindKaldiMelGPU)
    assert isinstance(build_audio_encoder_preprocessor("audioclip"), AudioCLIPWaveformPreprocessorGPU)
    assert isinstance(build_audio_encoder_preprocessor("audioclip_partial"), AudioCLIPWaveformPreprocessorGPU)
    with pytest.raises(NotImplementedError):
        build_audio_encoder_preprocessor("openclip")


def test_square_attack_audio_vocoded_end_to_end_with_mocks(tmp_path: Path):
    from query_attack import dense_to_onehot, square_attack_audio_vocoded

    sr = 16000
    duration_s = 3.0
    wav_batch = 0.2 * torch.randn(2, int(sr * duration_s))

    seen_normalize_flags = []

    class DummyImageBind:
        def forward(self, x, modality, normalize=True):
            assert modality == "audio"
            assert x.ndim == 5 and x.shape[1] == 3 and x.shape[3] == 128 and x.shape[4] == 204
            seen_normalize_flags.append(normalize)
            # Deterministic embedding sensitive to mel energy
            feat = x.mean(dim=(1, 2, 4))  # [B, 128]
            return feat

    class DummyVocoder(torch.nn.Module):
        def forward(self, mel64):
            # Map [B, 1, 64, T] -> [B, T * 160] deterministically
            B, _, _, T = mel64.shape
            sig = mel64.mean(dim=(1, 2))  # [B, T]
            return sig.repeat_interleave(160, dim=-1)

    labels = torch.randn(5, 128)
    y_onehot = dense_to_onehot(np.array([1, 3]), n_cls=5)
    ckpt_path = tmp_path / "wip.pt"
    metrics_path = tmp_path / "metrics.npy"

    n_q, mel_clean, mel_best, wav_clean_voc, wav_adv, final_embeds = square_attack_audio_vocoded(
        DummyImageBind(),
        wav_batch,
        y_onehot,
        eps=0.5,
        n_iters=6,
        p_init=0.05,
        metrics_path=str(metrics_path),
        targeted=True,
        loss_type="cross_entropy",
        audio_jnd=PsychoacousticAudioJND(sample_rate=sr),
        vocoder=DummyVocoder(),
        kaldi_mel_gpu=ImageBindKaldiMelGPU(sample_rate=sr),
        device="cpu",
        label_embeddings=labels,
        gamma=0.5,
        temperature=0.5,
        use_jnd=True,
        full_flag=True,
        normalize_embeddings=False,
        checkpoint_path=ckpt_path,
        checkpoint_every=3,
    )

    assert all(flag is False for flag in seen_normalize_flags)
    assert mel_best.shape == mel_clean.shape
    assert wav_adv.shape == wav_clean_voc.shape
    assert final_embeds.shape == (2, 128)
    assert ckpt_path.is_file()
    # Perturbation must stay strictly within eps=0.5
    assert float((mel_best - mel_clean).abs().max()) <= 0.5 + 1e-5


def test_square_attack_audio_vocoded_audioclip_end_to_end_with_mocks(tmp_path: Path):
    from query_attack import dense_to_onehot, square_attack_audio_vocoded

    sr = 16000
    duration_s = 2.0
    wav_batch = 0.2 * torch.randn(2, int(sr * duration_s))

    seen_shapes = []

    class DummyAudioCLIP:
        def forward(self, x, modality, normalize=True):
            assert modality == "audio"
            assert x.ndim == 2
            seen_shapes.append(tuple(x.shape))
            # Deterministic [B, 64] feature sensitive to waveform energy across windows
            return x[:, : 64 * 100].reshape(x.shape[0], 64, 100).mean(dim=-1)

    class DummyVocoder(torch.nn.Module):
        def forward(self, mel64):
            sig = mel64.mean(dim=(1, 2))  # [B, T]
            return sig.repeat_interleave(160, dim=-1)

    labels = torch.randn(5, 64)
    y_onehot = dense_to_onehot(np.array([0, 4]), n_cls=5)
    preproc = build_audio_encoder_preprocessor("audioclip", sample_rate=sr, audioclip_sample_rate=44100)

    n_q, mel_clean, mel_best, wav_clean_voc, wav_adv, final_embeds = square_attack_audio_vocoded(
        DummyAudioCLIP(),
        wav_batch,
        y_onehot,
        eps=0.5,
        n_iters=5,
        p_init=0.05,
        metrics_path=str(tmp_path / "metrics_ac.npy"),
        targeted=True,
        loss_type="cross_entropy",
        audio_jnd=PsychoacousticAudioJND(sample_rate=sr),
        vocoder=DummyVocoder(),
        audio_preprocessor=preproc,
        device="cpu",
        label_embeddings=labels,
        gamma=0.5,
        temperature=0.5,
        use_jnd=True,
        full_flag=True,
        normalize_embeddings=False,
    )

    expected_44k = int(round(wav_clean_voc.shape[-1] * 44100 / 16000))
    assert seen_shapes and all(abs(s[1] - expected_44k) <= 2 for s in seen_shapes)
    assert mel_best.shape == mel_clean.shape
    assert wav_adv.shape == wav_clean_voc.shape
    assert final_embeds.shape == (2, 64)
    assert float((mel_best - mel_clean).abs().max()) <= 0.5 + 1e-5

    with pytest.raises(ValueError, match="audio_preprocessor"):
        square_attack_audio_vocoded(
            DummyAudioCLIP(),
            wav_batch,
            y_onehot,
            eps=0.5,
            n_iters=2,
            p_init=0.05,
            metrics_path=str(tmp_path / "metrics_err.npy"),
            targeted=True,
            loss_type="cross_entropy",
            audio_jnd=PsychoacousticAudioJND(sample_rate=sr),
            vocoder=DummyVocoder(),
            device="cpu",
            label_embeddings=labels,
        )


def test_utils_save_wav_batch_and_removed_from_query_attack(tmp_path: Path):
    import importlib
    import sys
    import soundfile as sf
    import query_attack

    assert not hasattr(query_attack, "_save_wav_batch")

    # Reload real utils (replacing dummy stub inserted by earlier test)
    sys.modules.pop("utils", None)
    real_utils = importlib.import_module("utils")

    wavs = torch.randn(2, 1600) * 2.0  # exceeds [-1, 1] to verify peak normalization
    paths = real_utils.save_wav_batch(wavs, tmp_path / "wavs", prefix="adv", start_idx=5, sample_rate=16000)
    assert len(paths) == 2
    assert paths[0].name == "adv_005.wav"
    assert paths[1].name == "adv_006.wav"
    data, sr = sf.read(str(paths[0]))
    assert sr == 16000
    assert len(data) == 1600
    assert float(np.max(np.abs(data))) <= 1.0 + 1e-5


def test_imagebind_multihead_attention_sdpa_matches_reference():
    from imagebind.models.transformer import MultiheadAttention

    torch.manual_seed(0)
    for add_bias_kv in (False, True):
        attn = MultiheadAttention(embed_dim=64, num_heads=4, bias=True, add_bias_kv=add_bias_kv)
        attn.eval()
        x = torch.randn(17, 3, 64)

        attn.use_sdpa = False
        with torch.no_grad():
            ref = attn(x, attn_mask=None)
        attn.use_sdpa = True
        with torch.no_grad():
            fast = attn(x, attn_mask=None)
        assert torch.allclose(fast, ref, atol=1e-5), f"SDPA mismatch (add_bias_kv={add_bias_kv})"

        # Also verify with additive causal attention mask (text trunk case)
        mask = torch.full((17, 17), float("-inf")).triu(1)
        attn.use_sdpa = False
        with torch.no_grad():
            ref_masked = attn(x, attn_mask=mask)
        attn.use_sdpa = True
        with torch.no_grad():
            fast_masked = attn(x, attn_mask=mask)
        assert torch.allclose(fast_masked, ref_masked, atol=1e-5)


def test_vocode_mel_delta_matches_full_local_conv_vocoder():
    from types import SimpleNamespace
    from audio_jnd import compute_hifigan_receptive_field_frames, vocode_mel_delta

    torch.manual_seed(7)
    cfg = SimpleNamespace(
        upsample_rates=[5, 4, 2, 2, 2],
        upsample_kernel_sizes=[11, 8, 4, 4, 4],
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    )
    hop_cfg, rf_cfg = compute_hifigan_receptive_field_frames(cfg)
    assert hop_cfg == 160
    assert 20 <= rf_cfg <= 35

    # Synthetic purely local Conv1d + ConvTranspose1d vocoder (hop=16, exact RF <= 6 mel frames)
    class LocalConvVocoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hop_length = 16
            self.receptive_field_frames = 6
            self.conv_pre = torch.nn.Conv1d(8, 8, kernel_size=5, padding=2)  # radius 2 frames
            self.up = torch.nn.ConvTranspose1d(8, 4, kernel_size=32, stride=16, padding=8)  # radius ~1 frame
            self.conv_post = torch.nn.Conv1d(4, 1, kernel_size=5, padding=2)

        def forward(self, mel):
            if mel.ndim == 4:
                mel = mel.squeeze(1)
            h = torch.nn.functional.leaky_relu(self.conv_pre(mel), 0.1)
            h = torch.nn.functional.leaky_relu(self.up(h), 0.1)
            return torch.tanh(self.conv_post(h)).squeeze(1)

    voc = LocalConvVocoder().eval()
    B, F_bins, T = 4, 8, 120
    mel_base = torch.randn(B, 1, F_bins, T)
    with torch.no_grad():
        wav_base = voc(mel_base)

    # Test left boundary (0), near-left (4), interior (55), and right boundary (T - s)
    s = 6
    t0s = [0, 4, 55, T - s]
    mel_new = mel_base.clone()
    for i, t0 in enumerate(t0s):
        mel_new[i, :, 1:5, t0 : t0 + s] += 0.5

    with torch.no_grad():
        wav_full = voc(mel_new)
        seen_lens = []

        def _spy(m):
            seen_lens.append(int(m.shape[-1]))
            return voc(m)

        wav_delta, wav_starts, wav_ends = vocode_mel_delta(
            _spy,
            mel_new,
            wav_base,
            t0s,
            s,
            hop_length=voc.hop_length,
            receptive_field_frames=voc.receptive_field_frames,
        )

    assert seen_lens == [s + 4 * voc.receptive_field_frames]
    assert wav_delta.shape == wav_full.shape
    assert wav_starts.shape == (B,) and wav_ends.shape == (B,)
    assert float((wav_delta - wav_full).abs().max()) < 1e-5

    # Also test ConvTranspose1d with odd (kernel - stride), e.g. stride=5, k=10, pad=2 -> L_out = 5*T + 1
    # followed by stride=2, k=4, pad=1 -> L_out = 10*T + 2 (mirrors AudioLDM's +32 tail overhang).
    class TailOverhangVocoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hop_length = 10
            self.receptive_field_frames = 6
            self.conv_pre = torch.nn.Conv1d(8, 8, kernel_size=5, padding=2)
            self.up1 = torch.nn.ConvTranspose1d(8, 4, kernel_size=10, stride=5, padding=2)
            self.up2 = torch.nn.ConvTranspose1d(4, 1, kernel_size=4, stride=2, padding=1)

        def forward(self, mel):
            if mel.ndim == 4:
                mel = mel.squeeze(1)
            h = torch.nn.functional.leaky_relu(self.conv_pre(mel), 0.1)
            h = torch.nn.functional.leaky_relu(self.up1(h), 0.1)
            return torch.tanh(self.up2(h)).squeeze(1)

    voc_tail = TailOverhangVocoder().eval()
    with torch.no_grad():
        wav_base_t = voc_tail(mel_base)
        assert wav_base_t.shape[-1] == T * voc_tail.hop_length + 2
        wav_full_t = voc_tail(mel_new)
        seen_tail = []

        def _spy_tail(m):
            seen_tail.append(int(m.shape[-1]))
            return voc_tail(m)

        wav_delta_t, _, _ = vocode_mel_delta(
            _spy_tail,
            mel_new,
            wav_base_t,
            t0s,
            s,
            hop_length=voc_tail.hop_length,
            receptive_field_frames=voc_tail.receptive_field_frames,
        )

    assert seen_tail == [s + 4 * voc_tail.receptive_field_frames]
    assert wav_delta_t.shape == wav_full_t.shape
    assert float((wav_delta_t - wav_full_t).abs().max()) < 1e-5


def test_imagebind_kaldi_mel_encode_selected_clips_matches_forward():
    torch.manual_seed(11)
    sr = 16000
    preproc = ImageBindKaldiMelGPU(sample_rate=sr, clips_per_video=5)
    wav = 0.2 * torch.randn(4, 10 * sr)

    full = preproc(wav)  # [4, 5, 1, 128, 204]
    wav_starts = torch.tensor([0, 31000, 65000, 140000], dtype=torch.long)
    wav_ends = torch.tensor([12000, 35000, 80000, 160000], dtype=torch.long)
    dirty_mask = preproc.dirty_clips_mask(wav.shape[-1], wav_starts, wav_ends)

    # Expected touched clips: ex0->[0], ex1->[0,1], ex2->[2], ex3->[4]
    expected_mask = torch.tensor(
        [
            [True, False, False, False, False],
            [True, True, False, False, False],
            [False, False, True, False, False],
            [False, False, False, False, True],
        ]
    )
    assert torch.equal(dirty_mask, expected_mask)

    ex_idx, cl_idx = dirty_mask.nonzero(as_tuple=True)
    selected = preproc.encode_selected_clips(wav, ex_idx, cl_idx)
    assert selected.shape == (5, 1, 128, 204)
    assert torch.allclose(selected, full[ex_idx, cl_idx], atol=1e-6)


def test_square_attack_audio_vocoded_delta_and_clip_cache_matches_baseline(tmp_path: Path):
    from audio_jnd import vocode_mel_delta
    from query_attack import dense_to_onehot, square_attack_audio_vocoded

    sr = 16000
    duration_s = 10.0
    torch.manual_seed(21)
    wav_batch = 0.2 * torch.randn(3, int(sr * duration_s))

    class MockImageBindPerClip:
        flag = "imagebind"

        def __init__(self):
            self.clips_encoded = 0

        def forward(self, x, modality, normalize=True):
            assert modality == "audio"
            if x.ndim == 5:
                B, S = x.shape[:2]
                self.clips_encoded += B * S
                per_clip = x.reshape(B * S, *x.shape[2:]).mean(dim=(1, 3))
                return per_clip.reshape(B, S, -1).mean(dim=1)
            assert x.ndim == 4
            self.clips_encoded += x.shape[0]
            return x.mean(dim=(1, 3))  # [M, 128]

    class LocalDeltaVocoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hop_length = 160
            self.receptive_field_frames = 4
            self.conv = torch.nn.Conv1d(64, 1, kernel_size=5, padding=2, bias=False)
            torch.nn.init.normal_(self.conv.weight, std=0.05)

        def forward(self, mel64):
            if mel64.ndim == 4:
                mel64 = mel64.squeeze(1)
            sig = torch.tanh(self.conv(mel64)).squeeze(1)  # [B, T]
            return sig.repeat_interleave(self.hop_length, dim=-1)

        def vocode_delta(self, mel_new, wav_base, t0s, patch_width):
            return vocode_mel_delta(
                self.forward,
                mel_new,
                wav_base,
                t0s,
                patch_width,
                hop_length=self.hop_length,
                receptive_field_frames=self.receptive_field_frames,
            )

    audio_jnd = PsychoacousticAudioJND(sample_rate=sr)
    voc = LocalDeltaVocoder().eval()
    preproc = ImageBindKaldiMelGPU(sample_rate=sr, clips_per_video=5)
    labels = torch.randn(6, 128)
    y_onehot = dense_to_onehot(np.array([0, 2, 4]), n_cls=6)

    m_base = MockImageBindPerClip()
    torch.manual_seed(99)
    nq_b, _, mel_b, _, wav_b, emb_b = square_attack_audio_vocoded(
        m_base,
        wav_batch,
        y_onehot,
        eps=0.5,
        n_iters=10,
        p_init=0.01,
        metrics_path=str(tmp_path / "m_base.npy"),
        targeted=True,
        loss_type="cross_entropy",
        audio_jnd=audio_jnd,
        vocoder=voc,
        audio_preprocessor=preproc,
        device="cpu",
        label_embeddings=labels,
        full_flag=True,
        normalize_embeddings=False,
        use_delta_vocoding=False,
        use_clip_cache=False,
    )

    m_opt = MockImageBindPerClip()
    torch.manual_seed(99)
    nq_o, _, mel_o, _, wav_o, emb_o = square_attack_audio_vocoded(
        m_opt,
        wav_batch,
        y_onehot,
        eps=0.5,
        n_iters=10,
        p_init=0.01,
        metrics_path=str(tmp_path / "m_opt.npy"),
        targeted=True,
        loss_type="cross_entropy",
        audio_jnd=audio_jnd,
        vocoder=voc,
        audio_preprocessor=preproc,
        device="cpu",
        label_embeddings=labels,
        full_flag=True,
        normalize_embeddings=False,
        use_delta_vocoding=True,
        use_clip_cache=True,
    )

    assert np.array_equal(nq_b, nq_o)
    assert torch.allclose(mel_b, mel_o, atol=1e-6)
    assert torch.allclose(wav_b, wav_o, atol=1e-5)
    assert torch.allclose(emb_b, emb_o, atol=1e-5)
    # Clip cache must encode substantially fewer clips than the 5-clip baseline
    assert m_opt.clips_encoded < m_base.clips_encoded * 0.6


def test_scaled_cross_entropy_and_negative_margin_threshold(tmp_path: Path):
    from query_attack import dense_to_onehot, get_loss, square_attack_linf

    # 1. Scaled cross_entropy must reject a step that worsens top-1 margin while lowering 498 background classes
    y = dense_to_onehot(np.array([0]), n_cls=500)
    logits_before = np.zeros((1, 500), dtype=np.float32)
    logits_before[0, 0] = 0.20  # target
    logits_before[0, 1] = 0.25  # top rival (margin = +0.05)

    logits_worse = np.full((1, 500), -0.01, dtype=np.float32)
    logits_worse[0, 0] = 0.20  # target unchanged
    logits_worse[0, 1] = 0.35  # rival worsened (margin = +0.15)

    ce_unscaled_before = get_loss(y, logits_before, targeted=True, loss_type="cross_entropy", logit_scale=1.0)[0]
    ce_unscaled_worse = get_loss(y, logits_worse, targeted=True, loss_type="cross_entropy", logit_scale=1.0)[0]
    assert ce_unscaled_worse < ce_unscaled_before  # illustrates why unscaled CE accepted margin regression

    ce_scaled_before = get_loss(y, logits_before, targeted=True, loss_type="cross_entropy", logit_scale=50.0)[0]
    ce_scaled_worse = get_loss(y, logits_worse, targeted=True, loss_type="cross_entropy", logit_scale=50.0)[0]
    assert ce_scaled_worse > ce_scaled_before  # scaled CE rejects it

    # Stable log-softmax must remain strictly monotonic even for very large gaps (no 1e-12 clipping plateau)
    logits_far = np.zeros((1, 500), dtype=np.float32)
    logits_far[0, 0] = -0.30
    logits_far[0, 1] = 0.60
    logits_slightly_closer = logits_far.copy()
    logits_slightly_closer[0, 0] = -0.25
    assert (
        get_loss(y, logits_slightly_closer, targeted=True, loss_type="cross_entropy", logit_scale=50.0)[0]
        < get_loss(y, logits_far, targeted=True, loss_type="cross_entropy", logit_scale=50.0)[0]
    )

    # 2. Negative margin_threshold keeps optimizing when initial margin is in (margin_threshold, 0]
    class NearlyTiedModel:
        def forward(self, imgs, modality, normalize=True):
            # Returns unit vector with target dim slightly ahead (+0.001 margin) unless perturbed
            b = imgs.shape[0]
            out = torch.zeros((b, 2), dtype=torch.float32)
            out[:, 0] = 0.7076 + 0.05 * imgs.mean(dim=(1, 2, 3))
            out[:, 1] = 0.7066
            return out

    labels = torch.eye(2)
    x = torch.zeros((1, 3, 16, 16))
    y2 = dense_to_onehot(np.array([0]), n_cls=2)

    nq_zero, _ = square_attack_linf(
        NearlyTiedModel(), x, y2, eps=0.1, n_iters=5, p_init=0.1,
        metrics_path=str(tmp_path / "m0.npy"), targeted=True, loss_type="cross_entropy",
        modality="vision", device="cpu", label_embeddings=labels,
        full_flag=False, use_amp=False, margin_threshold=0.0,
    )
    nq_neg, _ = square_attack_linf(
        NearlyTiedModel(), x, y2, eps=0.1, n_iters=5, p_init=0.1,
        metrics_path=str(tmp_path / "mn.npy"), targeted=True, loss_type="cross_entropy",
        modality="vision", device="cpu", label_embeddings=labels,
        full_flag=False, use_amp=False, margin_threshold=-0.01,
    )
    # With threshold=0.0 it stops immediately (1 query); with threshold=-0.01 it keeps querying
    assert nq_zero[0] == 1
    assert nq_neg[0] > 1


