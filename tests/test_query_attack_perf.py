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


def _import_query_attack_offline():
    """Import query_attack without requiring heavy optional model deps."""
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
    qa = _import_query_attack_offline()
    torch.manual_seed(7)
    embeds = torch.randn(10, 1024)
    labels = torch.randn(1000, 1024)

    ref = F.cosine_similarity(embeds[:, None, :], labels[None, :, :], dim=2).numpy()
    labels_norm = F.normalize(labels, dim=-1, eps=1e-8)
    fast = qa._cosine_logits_gpu(embeds, labels_norm)

    assert fast.shape == ref.shape == (10, 1000)
    assert np.allclose(fast, ref, atol=1e-5)


def test_square_attack_linf_vision_jnd_end_to_end_with_mocks(tmp_path: Path):
    qa = _import_query_attack_offline()
    torch.manual_seed(123)
    B = 4
    x = torch.rand(B, 3, 32, 32)
    jnd = CalculateJND(c_lt=0.3, pool_size=3, value_range=1.0)(x)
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
    lower, upper = compute_jnd_bounds(x, jnd, eps=eps, gamma=gamma, value_range=1.0)
    assert (x_best >= lower - 1e-6).all()
    assert (x_best <= upper + 1e-6).all()


def test_load_query_config_perf_defaults():
    qa = _import_query_attack_offline()
    cfg = qa.load_query_config("imagenet", "imagebind")
    assert cfg["use_amp"] is True
    assert cfg["metrics_save_every"] == 500


def test_resolve_amp_uses_fp16_on_turing_t4_and_bf16_on_ampere(monkeypatch):
    qa = _import_query_attack_offline()

    # Simulate Colab T4 (SM 7.5): PyTorch is_bf16_supported(including_emulation=True) is True,
    # but hardware SM < 8 must select torch.float16 instead of software-emulated bfloat16.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=0: (7, 5))
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: bool(including_emulation),
    )
    enabled, dtype = qa._resolve_amp("cuda:0", use_amp=True)
    assert enabled is True
    assert dtype is torch.float16

    # Simulate L4 / A100 / RTX 30xx+ (SM 8.9): native BF16 hardware must select torch.bfloat16.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=0: (8, 9))
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: True,
    )
    enabled_ampere, dtype_ampere = qa._resolve_amp("cuda:0", use_amp=True)
    assert enabled_ampere is True
    assert dtype_ampere is torch.bfloat16

    # Disabled AMP stays float32
    enabled_off, dtype_off = qa._resolve_amp("cuda:0", use_amp=False)
    assert enabled_off is False
    assert dtype_off is torch.float32


def test_optimize_model_for_attack_offloads_unused_towers_and_casts_active(monkeypatch):
    qa = _import_query_attack_offline()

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
    # Force _resolve_amp to simulate bfloat16 on CPU without requiring CUDA hardware
    monkeypatch.setattr(qa, "_resolve_amp", lambda device, use_amp: (True, torch.bfloat16))
    qa._optimize_model_for_attack(wrapper, "vision", "cpu", use_amp=True)

    assert wrapper.model.modality_preprocessors["vision"].weight.dtype == torch.bfloat16
    assert wrapper.model.modality_trunks["vision"].weight.dtype == torch.bfloat16
    assert wrapper.model.modality_heads["vision"].weight.dtype == torch.bfloat16
    # Postprocessor stays FP32 to prevent FP16 norm overflow
    assert wrapper.model.modality_postprocessors["vision"].weight.dtype == torch.float32
    # Unused modalities stay on CPU in original FP32
    assert wrapper.model.modality_trunks["audio"].weight.dtype == torch.float32
    assert wrapper.model.modality_trunks["text"].weight.dtype == torch.float32
    assert wrapper._attack_input_dtype == torch.bfloat16

    # _forward_model automatically casts FP32 inputs to _attack_input_dtype
    out = qa._forward_model(
        wrapper,
        torch.randn(2, 4, dtype=torch.float32),
        "vision",
        normalize=True,
        amp_enabled=False,
        amp_dtype=torch.bfloat16,
    )
    assert wrapper.seen_input_dtype == torch.bfloat16
    assert out.shape == (2, 4)

