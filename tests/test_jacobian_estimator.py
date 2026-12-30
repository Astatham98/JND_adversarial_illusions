"""Unit tests for dual regularized multi-class Jacobian estimation and Colab smoke test."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jacobian_estimator as je


def test_directional_prior_matmul_and_probes():
    rng = np.random.default_rng(0)
    D, r, m = 48, 6, 12
    U, _ = np.linalg.qr(rng.standard_normal((D, r)), mode="reduced")
    weights = np.linspace(2.0, 0.5, r)
    alpha = 0.05

    prior = je.DirectionalPrior(dim=D, alpha=alpha, max_rank=r, U=U, weights=weights)
    Sigma = alpha * np.eye(D) + U @ np.diag(weights) @ U.T

    # 2D and 1D matmul match dense Sigma exactly
    M = rng.standard_normal((D, 7))
    assert np.allclose(prior.matmul(M), Sigma @ M, atol=1e-12)
    v = rng.standard_normal(D)
    assert np.allclose(prior.matmul(v), Sigma @ v, atol=1e-12)

    # Orthogonalized probes have exact norm sigma and are mutually orthogonal
    sigma = 0.25
    DX = prior.sample_probes(m=m, sigma=sigma, rng=rng, orthogonalize=True)
    assert DX.shape == (D, m)
    assert np.allclose(DX.T @ DX, (sigma ** 2) * np.eye(m), atol=1e-11)

    # Gaussian mode with strong prior concentrates >90% energy inside span(U)
    prior_strong = je.DirectionalPrior(
        dim=D, alpha=1e-3, max_rank=r, U=U, weights=np.full(r, 10.0)
    )
    DX_gauss = prior_strong.sample_probes(
        m=r, sigma=1.0, rng=rng, orthogonalize=True, probe_mode="gaussian"
    )
    energy_in_u = np.mean(np.sum((U.T @ DX_gauss) ** 2, axis=0))
    assert energy_in_u > 0.90  # vs random r/D = 0.125

    # Structured mode puts prior_fraction inside span(U) and remainder strictly orthogonal to U
    DX_struct = prior_strong.sample_probes(
        m=m, sigma=1.0, rng=rng, probe_mode="structured", prior_fraction=0.5
    )
    assert np.allclose(DX_struct.T @ DX_struct, np.eye(m), atol=1e-11)
    assert np.allclose(np.sum((U.T @ DX_struct[:, :r]) ** 2, axis=0), 1.0, atol=1e-11)
    assert np.allclose(U.T @ DX_struct[:, r:], 0.0, atol=1e-11)


def test_directional_prior_update_merges_and_saves(tmp_path: Path):
    rng = np.random.default_rng(1)
    D, max_rank = 32, 6
    prior = je.DirectionalPrior(dim=D, alpha=0.1, max_rank=max_rank)

    U1, _ = np.linalg.qr(rng.standard_normal((D, 4)), mode="reduced")
    s1 = np.array([4.0, 2.0, 1.0, 0.5])
    prior.update(U1, s1, decay=0.8, gain=1.0)
    assert prior.rank == 4
    assert np.allclose(prior.U.T @ prior.U, np.eye(4), atol=1e-11)

    # Second update merges covariances via thin QR + SVD and caps rank at max_rank
    U2, _ = np.linalg.qr(rng.standard_normal((D, 5)), mode="reduced")
    s2 = np.array([3.0, 2.5, 1.5, 0.8, 0.2])
    cov_before = prior.U @ np.diag(prior.weights) @ prior.U.T
    s2_norm = s2 / (s2[0] + 1e-12)
    cov_expected = 0.8 * cov_before + U2 @ np.diag(s2_norm ** 2) @ U2.T
    eigvals_exp = np.linalg.eigvalsh(cov_expected)[::-1][:max_rank]

    prior.update(U2, s2, decay=0.8, gain=1.0)
    assert prior.rank == max_rank
    assert np.allclose(prior.U.T @ prior.U, np.eye(max_rank), atol=1e-11)
    assert np.allclose(prior.weights, eigvals_exp, atol=1e-10)

    # Round-trip persistence
    save_path = tmp_path / "prior.npz"
    prior.save(save_path)
    loaded = je.DirectionalPrior.load(save_path)
    assert loaded.dim == prior.dim
    assert loaded.alpha == pytest.approx(prior.alpha)
    assert loaded.max_rank == prior.max_rank
    assert np.allclose(loaded.U, prior.U, atol=1e-12)
    assert np.allclose(loaded.weights, prior.weights, atol=1e-12)


def test_estimate_jacobian_dual_matches_primal_exact():
    rng = np.random.default_rng(2)
    D, K, m, r = 40, 10, 12, 5
    lam = 3e-2

    U, _ = np.linalg.qr(rng.standard_normal((D, r)), mode="reduced")
    weights = np.linspace(3.0, 0.5, r)
    alpha = 0.2
    prior = je.DirectionalPrior(dim=D, alpha=alpha, max_rank=r, U=U, weights=weights)
    Sigma = alpha * np.eye(D) + U @ np.diag(weights) @ U.T
    Sigma_inv = np.linalg.inv(Sigma)

    J_true = rng.standard_normal((K, D))
    J0_dense = 0.3 * rng.standard_normal((K, D))
    DX = rng.standard_normal((D, m))
    DS = J_true @ DX + 0.01 * rng.standard_normal((K, m))

    # Primal closed form:
    # -(DS - J DX) DX^T + lam (J - J0) Sigma^{-1} = 0
    # => J (DX DX^T + lam Sigma^{-1}) = DS DX^T + lam J0 Sigma^{-1}
    J_primal = (DS @ DX.T + lam * J0_dense @ Sigma_inv) @ np.linalg.inv(
        DX @ DX.T + lam * Sigma_inv
    )

    est = je.estimate_jacobian_dual(DX, DS, lam=lam, J0=J0_dense, prior=prior)
    assert np.allclose(est.to_dense(), J_primal, atol=1e-10)

    # Check matvec & rmatvec without forming dense matrix
    delta = rng.standard_normal(D)
    grad_s = rng.standard_normal(K)
    assert np.allclose(est.matvec(delta), J_primal @ delta, atol=1e-10)
    assert np.allclose(est.rmatvec(grad_s), J_primal.T @ grad_s, atol=1e-10)

    # Check top_input_directions matches dense SVD of A @ B.T
    V_r, S_r = est.top_input_directions(rank=5)
    _, S_dense, Vt_dense = np.linalg.svd(est.A @ est.B.T, full_matrices=False)
    assert np.allclose(S_r, S_dense[:5], atol=1e-10)
    # Right singular vectors match up to sign
    for j in range(5):
        cos = abs(float(np.dot(V_r[:, j], Vt_dense[j])))
        assert cos > 1.0 - 1e-10


def test_factored_j0_and_compression():
    rng = np.random.default_rng(3)
    D, K, m = 36, 9, 8
    DX1 = rng.standard_normal((D, m))
    DS1 = rng.standard_normal((K, m))
    est1 = je.estimate_jacobian_dual(DX1, DS1, lam=1e-2)

    DX2 = rng.standard_normal((D, m))
    DS2 = rng.standard_normal((K, m))
    est2_factored = je.estimate_jacobian_dual(DX2, DS2, lam=1e-2, J0=est1.scaled(0.5))
    est2_dense_j0 = je.estimate_jacobian_dual(DX2, DS2, lam=1e-2, J0=0.5 * est1.to_dense())

    assert np.allclose(est2_factored.to_dense(), est2_dense_j0.to_dense(), atol=1e-10)

    # Exact rank-preserving compression when max_rank >= K
    compressed = est2_factored.compress(max_rank=K)
    assert compressed.J0 is None
    assert np.allclose(compressed.to_dense(), est2_factored.to_dense(), atol=1e-10)


@pytest.mark.parametrize("loss_mode", ["smooth_margin", "cross_entropy"])
def test_similarity_objective_grad_matches_finite_differences(loss_mode: str):
    rng = np.random.default_rng(4)
    s = rng.uniform(-0.3, 0.5, size=20)
    target_idx = 7
    grad_analytic = je.similarity_objective_grad(
        s, target_idx, loss_mode=loss_mode, temperature=0.05, logit_scale=50.0
    )

    eps = 1e-6
    grad_fd = np.zeros_like(s)
    for k in range(len(s)):
        e = np.zeros_like(s)
        e[k] = eps
        f_plus = je.similarity_objective_value(
            s + e, target_idx, loss_mode=loss_mode, temperature=0.05, logit_scale=50.0
        )
        f_minus = je.similarity_objective_value(
            s - e, target_idx, loss_mode=loss_mode, temperature=0.05, logit_scale=50.0
        )
        grad_fd[k] = (f_plus - f_minus) / (2.0 * eps)

    assert np.allclose(grad_analytic, grad_fd, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("diff_mode", ["forward", "central"])
def test_probe_cosine_oracle_batched_matches_sequential(diff_mode: str):
    rng = np.random.default_rng(5)
    D, K, m = 24, 8, 7
    W = rng.standard_normal((K, D))

    def single_oracle(x: np.ndarray) -> np.ndarray:
        return 1.0 - np.tanh(W @ x)

    def batch_oracle(X: np.ndarray) -> np.ndarray:
        return 1.0 - np.tanh(X @ W.T)

    x0 = rng.standard_normal(D)
    DX = 0.05 * rng.standard_normal((D, m))
    s_seq, DS_seq = je.probe_cosine_oracle(single_oracle, x0, DX, diff_mode=diff_mode)
    s_bat, DS_bat = je.probe_cosine_oracle_batched(
        batch_oracle, x0, DX, diff_mode=diff_mode, batch_size=3
    )
    assert np.allclose(s_seq, s_bat, atol=1e-12)
    assert np.allclose(DS_seq, DS_bat, atol=1e-12)


@pytest.mark.parametrize("basis_type", ["dct", "patch", "pixel"])
def test_perturbation_bases_orthonormality(basis_type: str):
    torch.manual_seed(6)
    basis = je.build_perturbation_basis(basis_type, channels=3, height=32, width=32, basis_size=8)
    u = torch.randn(4, basis.dim, dtype=torch.float64)
    img = basis.decode_torch(u)
    assert img.shape == (4, 3, 32, 32)

    u_rec = basis.encode_torch(img)
    assert torch.allclose(u_rec, u, atol=1e-10)
    # Orthonormality preserves L2 norms and inner products
    assert torch.allclose(img.flatten(1).norm(dim=1), u.norm(dim=1), atol=1e-10)

    # 1D / 3D unbatched consistency
    assert torch.allclose(basis.decode_torch(u[0]), img[0], atol=1e-12)
    assert torch.allclose(basis.encode_torch(img[0]), u[0], atol=1e-10)


def test_warmed_prior_improves_direction_alignment_on_low_rank_oracle():
    """Verify the PDF's core hypothesis: cross-run DirectionalPrior improves gradient estimation."""
    rng = np.random.default_rng(7)
    D, d_emb, K, r_true = 192, 32, 16, 6

    U_true, _ = np.linalg.qr(rng.standard_normal((D, r_true)), mode="reduced")
    W_proj = rng.standard_normal((d_emb, r_true)) @ U_true.T + 0.015 * rng.standard_normal((d_emb, D))
    C = rng.standard_normal((K, d_emb))
    C /= np.linalg.norm(C, axis=1, keepdims=True)

    def black_box_dist(x: np.ndarray) -> np.ndarray:
        h = np.tanh(W_proj @ x)
        z = h / (np.linalg.norm(h) + 1e-12)
        return 1.0 - (C @ z)

    def true_grad_target(x: np.ndarray, target_idx: int) -> np.ndarray:
        # Exact Jacobian of s(x) = C @ normalize(tanh(W_proj @ x))
        pre = W_proj @ x
        h = np.tanh(pre)
        n = np.linalg.norm(h) + 1e-12
        z = h / n
        s = C @ z
        gs = je.targeted_margin_grad(s, target_idx=target_idx)
        dz = C.T @ gs
        dh = (dz - z * np.dot(z, dz)) / n
        dpre = dh * (1.0 - h ** 2)
        return W_proj.T @ dpre

    # 1. Warm up cross-run DirectionalPrior over 16 inputs using structured prior+exploratory probes
    prior = je.DirectionalPrior(dim=D, alpha=0.05, max_rank=r_true)
    for _ in range(16):
        x_run = 0.5 * rng.standard_normal(D)
        DX = prior.sample_probes(m=16, sigma=1e-2, rng=rng, probe_mode="structured")
        _, DS = je.probe_cosine_oracle(black_box_dist, x_run, DX, diff_mode="central")
        est = je.estimate_jacobian_dual(DX, DS, lam=1e-7, prior=prior)
        V_r, S_r = est.top_input_directions(rank=r_true)
        prior.update(V_r, S_r, decay=0.5, gain=1.0)

    # 2. Evaluate on unseen input with only m=10 probes: prior vs isotropic
    x_test = 0.5 * rng.standard_normal(D)
    target_idx = 3
    g_true = true_grad_target(x_test, target_idx)

    # Prior captures >10x more true gradient energy than a random r_true/D = 0.031 subspace
    assert prior.energy_capture(g_true) > 0.40

    DX_prior = prior.sample_probes(m=10, sigma=1e-2, rng=rng, probe_mode="structured")
    s_x, DS_prior = je.probe_cosine_oracle(black_box_dist, x_test, DX_prior, diff_mode="central")
    est_prior = je.estimate_jacobian_dual(DX_prior, DS_prior, lam=1e-7, prior=prior)
    g_prior = est_prior.rmatvec(je.targeted_margin_grad(s_x, target_idx))

    Z_iso = rng.standard_normal((D, 10))
    Q_iso, _ = np.linalg.qr(Z_iso, mode="reduced")
    DX_iso = Q_iso * 1e-2
    _, DS_iso = je.probe_cosine_oracle(black_box_dist, x_test, DX_iso, diff_mode="central", s_x=s_x)
    est_iso = je.estimate_jacobian_dual(DX_iso, DS_iso, lam=1e-7, prior=None)
    g_iso = est_iso.rmatvec(je.targeted_margin_grad(s_x, target_idx))

    cos_prior = je._cosine_similarity_1d(g_prior, g_true)
    cos_iso = je._cosine_similarity_1d(g_iso, g_true)
    assert cos_prior > 0.60
    assert cos_prior > cos_iso + 0.25


def test_vision_cosine_oracle_and_bounded_attack():
    torch.manual_seed(11)
    basis = je.build_perturbation_basis("dct", channels=3, height=32, width=32, basis_size=8)

    class ToyVisionModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(basis.dim, 16, bias=False)

        def forward(self, x: torch.Tensor, modality: str, normalize: bool = True) -> torch.Tensor:
            assert modality == "vision"
            u = basis.encode_torch(x.float())
            h = torch.tanh(self.proj(u))
            return F.normalize(h, dim=-1, eps=1e-8) if normalize else h

    model = ToyVisionModel().eval()
    labels = F.normalize(torch.randn(12, 16), dim=-1)
    oracle = je.VisionCosineOracle(model, labels, basis, device="cpu")

    x_clean = torch.rand(3, 32, 32)
    eps = 16.0 / 255.0
    lower = (x_clean - eps).clamp(0.0, 1.0)
    upper = (x_clean + eps).clamp(0.0, 1.0)

    clean_sims = 1.0 - oracle.query_images_01(x_clean.unsqueeze(0))[0]
    target_idx = int(np.argmin(clean_sims))

    prior = je.DirectionalPrior(dim=basis.dim, alpha=0.05, max_rank=8)
    res = je.jacobian_guided_attack_single(
        oracle,
        x_clean,
        target_idx,
        lower,
        upper,
        n_steps=6,
        m_probes=8,
        probe_rms=0.01,
        step_size=0.02,
        prior=prior,
        update_prior=True,
        prior_rank=8,
        eval_diagnostics=True,
        val_probes=4,
        seed=0,
    )

    x_adv = res["x_adv_01"]
    assert x_adv.shape == (3, 32, 32)
    assert (x_adv >= lower - 1e-6).all()
    assert (x_adv <= upper + 1e-6).all()
    assert res["final_target_sim"] > float(clean_sims[target_idx])
    assert res["history"][1]["grad_cos"] is not None
    assert res["history"][1]["val_pred_cos"] is not None


def test_colab_smoke_test_cli_mock(tmp_path: Path):
    from PIL import Image
    from colab import jacobian_audioclip_smoke_test as smoke

    # Create a miniature ImageNet-like directory tree to verify --imagenet-dir loading
    fake_imagenet = tmp_path / "fake_imagenet"
    for synset_i in range(4):
        d = fake_imagenet / "val" / f"n0144076{synset_i}"
        d.mkdir(parents=True, exist_ok=True)
        arr = np.full((40, 40, 3), 40 + 40 * synset_i, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(d / f"img_{synset_i}.png")

    out_dir = tmp_path / "out"
    rc = smoke.main(
        [
            "--mock",
            "--no-jnd",
            "--no-square-baseline",
            "--imagenet-dir",
            str(fake_imagenet),
            "--image-size",
            "32",
            "--basis",
            "dct",
            "--basis-size",
            "8",
            "--n-warmup",
            "3",
            "--n-steps",
            "4",
            "--m-probes",
            "8",
            "--warmup-probes",
            "12",
            "--prior-rank",
            "8",
            "--val-probes",
            "4",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "warmed_prior.npz").is_file()
    for fname in (
        "clean.png",
        "isotropic_jacobian.png",
        "online_prior_jacobian.png",
        "cross_run_prior_jacobian.png",
    ):
        assert (out_dir / "images" / fname).is_file()
