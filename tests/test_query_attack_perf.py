"""Unit tests for query_attack performance optimizations and equivalence."""

from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from Generate_JND_Matrix import (
    CachedPatchSampler,
    CalculateJND,
    compute_jnd_bounds,
    project_to_jnd,
    sample_patch_location,
)
import utils


def _import_models_offline():
    """Import models.py without requiring heavy optional model packages if absent."""
    if "models" in sys.modules:
        return sys.modules["models"]
    try:
        import models
        return models
    except ImportError:
        for mod_name in ("imagebind", "imagebind.models", "imagebind.data", "AudioCLIP", "open_clip"):
            sys.modules.setdefault(mod_name, types.ModuleType(mod_name))
        sys.modules["imagebind.models"].imagebind_model = None
        sys.modules["AudioCLIP"].AudioCLIP = None
        sys.modules["open_clip"].tokenizer = None
        import models
        return models


def _import_query_attack_offline():
    """Import query_attack using real utils/models helpers without heavy dataset deps."""
    _import_models_offline()
    dummy_dataset = types.ModuleType("dataset_utils")
    dummy_dataset.create_dataset = lambda *a, **kw: None
    dummy_dataset.get_embeddings = lambda *a, **kw: None
    sys.modules.setdefault("dataset_utils", dummy_dataset)

    import query_attack

    return query_attack


def test_compute_jnd_bounds_matches_project_to_jnd():
    torch.manual_seed(0)
    clean = torch.rand(4, 3, 32, 32)
    jnd = CalculateJND(c_lt=0.3, pool_size=3, value_range=1.0)(clean)
    cand = clean + 0.5 * torch.randn_like(clean)

    for gamma in (0.0, 0.5, 1.0):
        lower, upper = compute_jnd_bounds(clean, jnd, eps=16 / 255, gamma=gamma, value_range=1.0)
        fast_proj = torch.clamp(cand, min=lower, max=upper)
        ref_proj = project_to_jnd(cand, clean, jnd, eps=16 / 255, gamma=gamma, value_range=1.0)
        assert torch.allclose(fast_proj, ref_proj, atol=1e-7)


def test_cached_patch_sampler_matches_sample_patch_location_distribution():
    torch.manual_seed(42)
    sal = torch.rand(3, 3, 32, 40)
    # Make item 1 constant to test uniform fallback
    sal[1].fill_(0.5)

    sampler = CachedPatchSampler(sal, temperature=0.5, device="cpu")
    probs_cached, cdf_cached, n_cols = sampler._get_table(s=8)
    assert n_cols == 40 - 8 + 1
    assert probs_cached.shape == cdf_cached.shape == (3, (32 - 8 + 1) * (40 - 8 + 1))
    assert torch.allclose(cdf_cached[:, -1], torch.ones(3))

    for i in range(3):
        _, _, _, ref_probs = sample_patch_location(
            sal[i], s=8, temperature=0.5, device="cpu", return_prob=True
        )
        assert torch.allclose(
            probs_cached[i], ref_probs.reshape(-1).to(torch.float32), atol=1e-6
        )

    # Second call with same s should reuse cached tensor objects
    probs_cached_2, cdf_cached_2, _ = sampler._get_table(s=8)
    assert probs_cached_2 is probs_cached
    assert cdf_cached_2 is cdf_cached

    # Active mask sampling returns valid coordinates for active subset only
    active_mask = np.array([True, False, True])
    hs, ws = sampler.sample(s=8, active_indices=active_mask)
    assert len(hs) == 2 and len(ws) == 2
    assert all(0 <= h <= 32 - 8 for h in hs)
    assert all(0 <= w <= 40 - 8 for w in ws)


def test_cosine_logits_gpu_matches_3d_broadcast():
    torch.manual_seed(7)
    embeds = torch.randn(10, 1024)
    labels = torch.randn(1000, 1024)

    ref = F.cosine_similarity(embeds[:, None, :], labels[None, :, :], dim=2).numpy()
    labels_norm = F.normalize(labels, dim=-1, eps=1e-8)
    fast = utils.cosine_logits_gpu(embeds, labels_norm)

    assert fast.shape == ref.shape == (10, 1000)
    assert np.allclose(fast, ref, atol=1e-5)


def test_square_attack_linf_vision_jnd_end_to_end_with_mocks(tmp_path: Path):
    qa = _import_query_attack_offline()
    torch.manual_seed(123)
    B = 4
    x_raw = torch.rand(B, 3, 32, 32)
    x = utils.norm(x_raw)
    jnd = CalculateJND(c_lt=0.3, pool_size=3, value_range=1.0)(x_raw)
    eps = 16 / 255
    gamma = 0.5

    class DummyVisionModel:
        def forward(self, imgs, modality, normalize=True):
            assert modality == "vision"
            assert imgs.shape[1:] == (3, 32, 32)
            # Deterministic linear projection into 16-d embedding space
            flat = imgs.reshape(imgs.shape[0], -1)
            return flat[:, :16] + 0.5 * flat[:, 16:32]

    labels = torch.randn(10, 16)
    y_onehot = qa.dense_to_onehot(np.array([0, 2, 5, 7]), n_cls=10)
    metrics_path = tmp_path / "metrics.npy"
    ckpt_path = tmp_path / "wip.pt"

    n_q, x_best = qa.square_attack_linf(
        DummyVisionModel(),
        x,
        y_onehot,
        eps=eps,
        n_iters=12,
        p_init=0.1,
        metrics_path=str(metrics_path),
        targeted=True,
        loss_type="cross_entropy",
        modality="vision",
        device="cpu",
        label_embeddings=labels,
        gamma=gamma,
        temperature=0.5,
        full_flag=True,
        normalize_embeddings=True,
        JND_matrix=jnd,
        checkpoint_path=ckpt_path,
        checkpoint_every=5,
        use_amp=True,
        metrics_save_every=5,
    )

    assert x_best.shape == x.shape
    assert len(n_q) == B
    assert metrics_path.is_file()
    assert ckpt_path.is_file()

    # Every pixel must strictly obey the JND-calibrated L_inf bounds
    lower, upper = compute_jnd_bounds(x_raw, jnd, eps=eps, gamma=gamma, value_range=1.0)
    assert (x_best >= lower - 1e-6).all()
    assert (x_best <= upper + 1e-6).all()


def test_load_query_config_perf_defaults():
    cfg = utils.load_query_config("imagenet", "imagebind")
    assert cfg["use_amp"] is True
    assert cfg["metrics_save_every"] == 500
    assert cfg["logit_scale"] == pytest.approx(100.0)
    assert cfg["solve_margin"] == pytest.approx(-0.005)


def test_scaled_cross_entropy_tracks_top_competitor_without_underflow():
    qa = _import_query_attack_offline()
    # Target is class 0; class 1 is the top competitor; 998 other classes are background
    y = qa.dense_to_onehot(np.array([0, 0]), n_cls=1000)
    logits = np.full((2, 1000), 0.05, dtype=np.float32)
    # Row 0: very large margin (0.50) — must not underflow/clip at logit_scale=100
    logits[0, 0] = 0.00
    logits[0, 1] = 0.50
    # Row 1: slightly smaller margin (0.48) — must strictly reduce loss
    logits[1, 0] = 0.02
    logits[1, 1] = 0.50

    loss_scaled = qa.get_loss(y, logits, targeted=True, loss_type="cross_entropy", logit_scale=100.0)
    assert np.all(np.isfinite(loss_scaled))
    assert loss_scaled[0] == pytest.approx(50.0, abs=1e-2)
    assert loss_scaled[1] == pytest.approx(48.0, abs=1e-2)
    assert loss_scaled[1] < loss_scaled[0]

    # Reducing the top competitor should dominate over tiny shifts in background classes
    logits_cmp = np.full((2, 1000), 0.05, dtype=np.float32)
    logits_cmp[0, 0] = 0.15
    logits_cmp[0, 1] = 0.25  # margin = 0.10
    logits_cmp[1, 0] = 0.15
    logits_cmp[1, 1] = 0.22  # margin = 0.07 (better!)
    logits_cmp[1, 2:] = 0.055  # background slightly higher
    loss_cmp = qa.get_loss(y, logits_cmp, targeted=True, loss_type="cross_entropy", logit_scale=100.0)
    assert loss_cmp[1] < loss_cmp[0]


def test_square_attack_respects_negative_solve_margin(tmp_path: Path):
    qa = _import_query_attack_offline()
    x = torch.zeros(1, 3, 16, 16)
    y = qa.dense_to_onehot(np.array([0]), n_cls=4)
    labels = torch.eye(4, dtype=torch.float32)

    class RazorMarginModel:
        def forward(self, imgs, modality, normalize=True):
            # Target class 0 beats class 1 by only +0.0005 (margin = -0.0005)
            return torch.tensor([[0.7075, 0.7070, 0.0, 0.0]], dtype=torch.float32).repeat(imgs.shape[0], 1)

    # With solve_margin=0.0, margin=-0.0005 stops immediately (1 query)
    nq_zero, _ = qa.square_attack_linf(
        RazorMarginModel(),
        x,
        y,
        eps=16 / 255,
        n_iters=6,
        p_init=0.1,
        metrics_path=str(tmp_path / "m_zero.npy"),
        targeted=True,
        loss_type="cross_entropy",
        modality="vision",
        device="cpu",
        label_embeddings=labels,
        full_flag=False,
        solve_margin=0.0,
    )
    assert nq_zero[0] == 1

    # With solve_margin=-0.005, margin=-0.0005 is NOT solved yet so attack keeps running
    nq_buf, _ = qa.square_attack_linf(
        RazorMarginModel(),
        x,
        y,
        eps=16 / 255,
        n_iters=6,
        p_init=0.1,
        metrics_path=str(tmp_path / "m_buf.npy"),
        targeted=True,
        loss_type="cross_entropy",
        modality="vision",
        device="cpu",
        label_embeddings=labels,
        full_flag=False,
        solve_margin=-0.005,
    )
    assert nq_buf[0] > 1


def test_resolve_amp_uses_fp16_on_turing_t4_and_bf16_on_ampere(monkeypatch):
    # Simulate Colab T4 (SM 7.5): PyTorch is_bf16_supported(including_emulation=True) is True,
    # but hardware SM < 8 must select torch.float16 instead of software-emulated bfloat16.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=0: (7, 5))
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: bool(including_emulation),
    )
    enabled, dtype = utils.resolve_amp("cuda:0", use_amp=True)
    assert enabled is True
    assert dtype is torch.float16

    # Simulate L4 / A100 / RTX 30xx+ (SM 8.9): native BF16 hardware must select torch.bfloat16.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=0: (8, 9))
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: True,
    )
    enabled_ampere, dtype_ampere = utils.resolve_amp("cuda:0", use_amp=True)
    assert enabled_ampere is True
    assert dtype_ampere is torch.bfloat16

    # Disabled AMP stays float32
    enabled_off, dtype_off = utils.resolve_amp("cuda:0", use_amp=False)
    assert enabled_off is False
    assert dtype_off is torch.float32


def test_optimize_model_for_attack_offloads_unused_towers_and_casts_active(monkeypatch):
    models_mod = _import_models_offline()

    class FakeImageBindInner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.modality_preprocessors = torch.nn.ModuleDict({
                "vision": torch.nn.Linear(4, 4),
                "audio": torch.nn.Linear(4, 4),
                "text": torch.nn.Linear(4, 4),
            })
            self.modality_trunks = torch.nn.ModuleDict({
                "vision": torch.nn.Linear(4, 4),
                "audio": torch.nn.Linear(4, 4),
                "text": torch.nn.Linear(4, 4),
            })
            self.modality_heads = torch.nn.ModuleDict({
                "vision": torch.nn.Linear(4, 4),
                "audio": torch.nn.Linear(4, 4),
                "text": torch.nn.Linear(4, 4),
            })
            self.modality_postprocessors = torch.nn.ModuleDict({
                "vision": torch.nn.Linear(4, 4),
                "audio": torch.nn.Linear(4, 4),
                "text": torch.nn.Linear(4, 4),
            })

    class FakeWrapper:
        def __init__(self):
            self.flag = "imagebind"
            self.model = FakeImageBindInner()
            self.seen_input_dtype = None

        def forward(self, x, modality, normalize=True):
            self.seen_input_dtype = x.dtype
            return x.float()

    wrapper = FakeWrapper()
    # Force resolve_amp to simulate bfloat16 on CPU without requiring CUDA hardware
    monkeypatch.setattr(models_mod, "resolve_amp", lambda device, use_amp: (True, torch.bfloat16))
    models_mod.optimize_model_for_attack(wrapper, "vision", "cpu", use_amp=True)

    assert wrapper.model.modality_preprocessors["vision"].weight.dtype == torch.bfloat16
    assert wrapper.model.modality_trunks["vision"].weight.dtype == torch.bfloat16
    assert wrapper.model.modality_heads["vision"].weight.dtype == torch.bfloat16
    # Postprocessor stays FP32 to prevent FP16 norm overflow
    assert wrapper.model.modality_postprocessors["vision"].weight.dtype == torch.float32
    # Unused modalities stay on CPU in original FP32
    assert wrapper.model.modality_trunks["audio"].weight.dtype == torch.float32
    assert wrapper.model.modality_trunks["text"].weight.dtype == torch.float32
    assert wrapper._attack_input_dtype == torch.bfloat16

    # forward_model automatically casts FP32 inputs to _attack_input_dtype
    out = models_mod.forward_model(
        wrapper,
        torch.randn(2, 4, dtype=torch.float32),
        "vision",
        normalize=True,
        amp_enabled=False,
        amp_dtype=torch.bfloat16,
    )
    assert wrapper.seen_input_dtype == torch.bfloat16
    assert out.shape == (2, 4)

