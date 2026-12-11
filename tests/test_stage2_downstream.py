"""Unit tests for Stage 2: MLP Projectors, SDXL IP-Adapter, DeCap, and Audio Generation."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from downstream.audio_generation import (
    project_imagebind_to_clap,
    seeing_and_hearing_guidance_step,
)
from downstream.decap import (
    DeCapDecoder,
    load_decap,
    project_to_memory_bank,
    save_decap,
    train_decap,
)
from downstream.projectors import (
    EmbeddingMLPProjector,
    load_projector,
    save_projector,
    train_projector,
)
from downstream.sdxl_ip_adapter import prepare_ip_adapter_embeds


def test_mlp_projector_trains_and_roundtrips(tmp_path: Path):
    torch.manual_seed(0)
    # Synthetic linear rotation mapping 64-d -> 32-d (mimics IB->CLAP)
    W = torch.randn(64, 32)
    src = F.normalize(torch.randn(600, 64), dim=-1)
    tgt = F.normalize(src @ W, dim=-1)

    model, metrics = train_projector(
        src, tgt, hidden_dim=128, epochs=40, batch_size=64, lr=3e-3, device="cpu", seed=0
    )
    assert metrics["val_cosine"] > 0.90

    ckpt = tmp_path / "proj.pt"
    save_projector(model, ckpt, metrics=metrics)
    loaded = load_projector(ckpt, device="cpu")
    with torch.no_grad():
        assert torch.allclose(model(src[:5]), loaded(src[:5]), atol=1e-6)


def test_prepare_ip_adapter_embeds_native_and_audioclip_bridge():
    emb = torch.randn(3, 1024)
    # Native ImageBind with CFG -> [2*3, 1, 1024]
    ip_cfg = prepare_ip_adapter_embeds(emb, target_norm=20.0, do_classifier_free_guidance=True)
    assert len(ip_cfg) == 1
    assert ip_cfg[0].shape == (6, 1, 1024)
    assert torch.allclose(ip_cfg[0][:3], torch.zeros(3, 1, 1024))
    assert torch.allclose(ip_cfg[0][3:].norm(dim=-1), torch.full((3, 1), 20.0), atol=1e-4)

    # AudioCLIP bridge via EmbeddingMLPProjector
    proj = EmbeddingMLPProjector(in_dim=1024, out_dim=1024, hidden_dim=256, dropout=0.0)
    ip_ac = prepare_ip_adapter_embeds(emb, target_norm=22.0, projector=proj, do_classifier_free_guidance=False)
    assert ip_ac[0].shape == (3, 1, 1024)
    assert torch.allclose(ip_ac[0].norm(dim=-1), torch.full((3, 1), 22.0), atol=1e-4)


def test_decap_memory_projection_training_and_generation(tmp_path: Path):
    torch.manual_seed(7)
    mem = F.normalize(torch.randn(50, 128), dim=-1)
    # Query identical to memory row 12 should retrieve ~row 12 at sharp tau
    projected = project_to_memory_bank(mem[12:13], mem, tau=0.005)
    assert float(F.cosine_similarity(projected, mem[12:13]).item()) > 0.999

    # Text-only training + save/load + greedy decoding
    text_embs = F.normalize(torch.randn(40, 128), dim=-1)
    token_ids = torch.randint(3, 100, (40, 12))
    token_ids[:, 0] = 1  # BOS
    token_ids[:, -1] = 2  # EOS

    model, stats = train_decap(
        text_embs,
        token_ids,
        vocab_size=100,
        d_model=64,
        nhead=4,
        num_layers=2,
        epochs=3,
        batch_size=16,
        device="cpu",
    )
    assert stats["train_loss"] > 0

    ckpt = tmp_path / "decap.pt"
    save_decap(model, ckpt, tokenizer_name="gpt2")
    loaded, tok_name = load_decap(ckpt, device="cpu")
    assert tok_name == "gpt2"

    gen_ids = loaded.generate_ids(text_embs[:4], memory_bank=mem, tau=0.01, max_new_tokens=10)
    assert gen_ids.shape[0] == 4
    assert 2 <= gen_ids.shape[1] <= 11


def test_audio_generation_mlp_and_seeing_and_hearing_guidance():
    torch.manual_seed(0)
    proj = EmbeddingMLPProjector(in_dim=1024, out_dim=512, hidden_dim=256, dropout=0.0)
    clap = project_imagebind_to_clap(torch.randn(2, 1024), proj)
    assert clap.shape == (2, 512)
    assert torch.allclose(clap.norm(dim=-1), torch.ones(2), atol=1e-5)

    # Seeing-and-Hearing guidance step must move z_t to increase cosine alignment with target
    z_t = torch.randn(1, 8, 16, 16)
    eps_pred = torch.zeros_like(z_t)
    target = F.normalize(torch.randn(1, 32), dim=-1)
    linear_head = torch.nn.Linear(8 * 16 * 16, 32, bias=False)
    decoder_fn = lambda z0: linear_head(z0.reshape(z0.shape[0], -1))

    cos_before = float(F.cosine_similarity(F.normalize(decoder_fn(z_t), dim=-1), target).item())
    z_guided = seeing_and_hearing_guidance_step(
        z_t, eps_pred, alpha_bar_t=0.5, target_ib_emb=target, decode_latent_to_ib_emb=decoder_fn, guidance_lr=0.5
    )
    cos_after = float(F.cosine_similarity(F.normalize(decoder_fn(z_guided), dim=-1), target).item())
    assert cos_after > cos_before


def test_extract_and_save_embeddings(tmp_path: Path):
    import numpy as np
    from downstream.embeddings import extract_and_save_embeddings

    class DummyEncoder(torch.nn.Module):
        def forward(self, X, modality, normalize=True):
            out = X.reshape(X.shape[0], -1)[:, :16]
            return F.normalize(out, dim=-1) if normalize else out

    np.save(tmp_path / "x_inits.npy", np.random.randn(5, 3, 4, 4).astype(np.float32))
    np.save(tmp_path / "x_advs.npy", np.random.randn(5, 3, 4, 4).astype(np.float32))
    np.save(tmp_path / "x_advs_500.npy", np.random.randn(5, 3, 4, 4).astype(np.float32))

    saved = extract_and_save_embeddings(
        tmp_path,
        model_flag="imagebind",
        modality="vision",
        batch_size=2,
        device="cpu",
        model=DummyEncoder(),
        show_progress=False,
    )
    assert set(saved.keys()) == {"x_inits", "x_advs", "x_advs_500"}
    for stem, path in saved.items():
        assert path == tmp_path / f"{stem}_embs.npy"
        arr = np.load(path)
        assert arr.shape == (5, 16)
        assert arr.dtype == np.float32
        assert np.allclose(np.linalg.norm(arr, axis=-1), 1.0, atol=1e-5)


def test_extract_and_save_embeddings_vocoded_audio_skips_mels_and_supports_audioclip(tmp_path: Path):
    import numpy as np
    from downstream.embeddings import extract_and_save_embeddings

    seen_shapes = []

    class DummyAudioCLIPEncoder(torch.nn.Module):
        def forward(self, X, modality, normalize=True):
            assert modality == "audio"
            seen_shapes.append(tuple(X.shape))
            out = X[:, :16]
            return F.normalize(out, dim=-1) if normalize else out

    # Vocoded audio directory contains both 64-bin mels (for Stage 3 LSD) and 16 kHz waveforms
    np.save(tmp_path / "x_inits.npy", np.random.randn(3, 1, 64, 50).astype(np.float32))
    np.save(tmp_path / "x_advs.npy", np.random.randn(3, 1, 64, 50).astype(np.float32))
    np.save(tmp_path / "wav_origs.npy", np.random.randn(3, 16000).astype(np.float32))
    np.save(tmp_path / "wav_clean_voc.npy", np.random.randn(3, 16000).astype(np.float32))
    np.save(tmp_path / "wav_advs.npy", np.random.randn(3, 16000).astype(np.float32))
    np.save(tmp_path / "gts.npy", np.random.randn(3, 16000).astype(np.float32))

    saved = extract_and_save_embeddings(
        tmp_path,
        model_flag="audioclip",
        modality="audio",
        batch_size=2,
        device="cpu",
        model=DummyAudioCLIPEncoder(),
        sample_rate=16000,
        audioclip_sample_rate=44100,
        show_progress=False,
    )
    assert set(saved.keys()) == {"wav_origs", "wav_clean_voc", "wav_advs", "gts"}
    assert not (tmp_path / "x_inits_embs.npy").exists()
    assert not (tmp_path / "x_advs_embs.npy").exists()
    # 1s at 16 kHz must be resampled to 44,100 samples before AudioCLIP forward
    assert all(len(s) == 2 and s[1] == 44100 for s in seen_shapes)
    for stem, path in saved.items():
        arr = np.load(path)
        assert arr.shape == (3, 16)
        assert arr.dtype == np.float32

    # Explicitly attempting to feed the 64-bin AudioLDM mel directly must fail clearly
    with pytest.raises(ValueError, match="64-bin mel-spectrogram"):
        extract_and_save_embeddings(
            tmp_path,
            model_flag="audioclip",
            modality="audio",
            files=["x_advs.npy"],
            device="cpu",
            model=DummyAudioCLIPEncoder(),
            show_progress=False,
        )


def test_extract_and_save_embeddings_unnorm_vision(tmp_path: Path):
    import numpy as np
    from downstream.embeddings import _CLIP_IMG_MEAN, _CLIP_IMG_STD, extract_and_save_embeddings

    seen = []

    class CaptureEncoder(torch.nn.Module):
        def forward(self, X, modality, normalize=True):
            seen.append(X.detach().cpu())
            return F.normalize(X.reshape(X.shape[0], -1)[:, :8], dim=-1)

    raw_01 = torch.rand(2, 3, 4, 4)
    mean = torch.tensor(_CLIP_IMG_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(_CLIP_IMG_STD).view(1, 3, 1, 1)
    normed = (raw_01 - mean) / std
    np.save(tmp_path / "x_advs.npy", normed.numpy().astype(np.float32))

    extract_and_save_embeddings(
        tmp_path,
        model_flag="audioclip",
        modality="vision",
        files=["x_advs.npy"],
        device="cpu",
        model=CaptureEncoder(),
        unnorm_vision=True,
        show_progress=False,
    )
    assert len(seen) == 1
    assert torch.allclose(seen[0], raw_01, atol=1e-5)



