"""Dual regularized multi-class Jacobian estimation and cross-run directional priors.

Implements black-box local input-to-class-similarity Jacobian estimation from full
K-dimensional cosine distance/similarity vectors without materializing (D, D) or (K, D)
matrices:

    J_hat = J0 + (Delta_S - J0 @ Delta_X) (Delta_X.T @ Sigma @ Delta_X + lam * I_m)^{-1} Delta_X.T @ Sigma

where Sigma = alpha * I_D + U @ diag(weights) @ U.T is an online low-rank directional
covariance prior updated across steps and across runs via thin QR + small SVD.

Also provides orthonormal image perturbation bases (2D low-frequency DCT, spatial patch
grid, or raw pixel identity), a batched vision cosine-distance oracle compatible with
AudioCLIP / ImageBind / OpenCLIP wrappers from ``models.py``, and a JND-bounded
Jacobian-guided iterative black-box attack loop.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

# Matches utils.IMG_MEAN / utils.IMG_STD (CLIP / ImageBind / AudioCLIP vision stats)
_IMG_MEAN = (0.48145466, 0.4578275, 0.40821073)
_IMG_STD = (0.26862954, 0.26130258, 0.27577711)


def _norm_vision(tensor: torch.Tensor) -> torch.Tensor:
    device = tensor.device
    dtype = tensor.dtype if tensor.is_floating_point() else torch.float32
    t = tensor.to(dtype=dtype)
    shape = (1, -1, 1, 1) if t.ndim == 4 else (-1, 1, 1)
    mean_t = torch.as_tensor(_IMG_MEAN, device=device, dtype=dtype).view(*shape)
    std_t = torch.as_tensor(_IMG_STD, device=device, dtype=dtype).view(*shape)
    return (t - mean_t) / std_t


def _cosine_logits(embeds: torch.Tensor, label_embeddings_norm: torch.Tensor) -> np.ndarray:
    embeds_f32 = embeds.float()
    labels_f32 = label_embeddings_norm.to(device=embeds_f32.device, dtype=torch.float32)
    embeds_norm = F.normalize(embeds_f32, dim=-1, eps=1e-8)
    return (embeds_norm @ labels_f32.T).detach().cpu().numpy()


def _forward_frozen(
    model: torch.nn.Module,
    x_in: torch.Tensor,
    modality: str,
    *,
    normalize: bool,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    target_dtype = getattr(model, "_attack_input_dtype", None)
    if target_dtype is not None and x_in.is_floating_point():
        x_in = x_in.to(dtype=target_dtype)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
        return model.forward(x_in, modality, normalize=normalize)


# ---------------------------------------------------------------------------
# Factored Anisotropic Directional Prior
# ---------------------------------------------------------------------------


@dataclass
class DirectionalPrior:
    """Factored anisotropic input-space covariance prior.

    Represents:
        Sigma = alpha * I_D + U @ diag(weights) @ U.T

    without ever materializing a (D, D) matrix.
    """

    dim: int
    alpha: float = 0.1
    max_rank: int = 16
    U: Optional[np.ndarray] = None  # (D, r), orthonormal columns (float64)
    weights: Optional[np.ndarray] = None  # (r,), non-negative eigenvalues (float64)

    def __post_init__(self) -> None:
        if self.dim <= 0:
            raise ValueError(f"dim must be positive, got {self.dim}")
        if self.alpha <= 0:
            raise ValueError(f"alpha must be strictly positive for SPD Sigma, got {self.alpha}")
        if self.max_rank < 0:
            raise ValueError(f"max_rank must be non-negative, got {self.max_rank}")
        if self.U is not None:
            self.U = np.asarray(self.U, dtype=np.float64)
        if self.weights is not None:
            self.weights = np.asarray(self.weights, dtype=np.float64)

    @property
    def rank(self) -> int:
        if self.U is None or self.weights is None:
            return 0
        return int(self.U.shape[1])

    def copy(self) -> "DirectionalPrior":
        return DirectionalPrior(
            dim=self.dim,
            alpha=float(self.alpha),
            max_rank=int(self.max_rank),
            U=None if self.U is None else self.U.copy(),
            weights=None if self.weights is None else self.weights.copy(),
        )

    def matmul(self, M: np.ndarray) -> np.ndarray:
        """Compute Sigma @ M for M of shape (D, m) or (D,) in O(D * r * m)."""
        M_arr = np.asarray(M, dtype=np.float64)
        is_1d = M_arr.ndim == 1
        M_2d = M_arr[:, None] if is_1d else M_arr
        if M_2d.shape[0] != self.dim:
            raise ValueError(f"Expected leading dimension {self.dim}, got {M_2d.shape[0]}")
        out = self.alpha * M_2d
        if self.U is not None and self.weights is not None and self.U.shape[1] > 0:
            out = out + self.U @ (self.weights[:, None] * (self.U.T @ M_2d))
        return out[:, 0] if is_1d else out

    def sample_probes(
        self,
        m: int,
        sigma: float,
        rng: np.random.Generator,
        orthogonalize: bool = True,
        probe_mode: Literal["structured", "gaussian"] = "structured",
        prior_fraction: float = 0.5,
    ) -> np.ndarray:
        """Sample m probes guided by ``Sigma`` scaled to L2 norm ``sigma``.

        - ``probe_mode="structured"`` (default): allocates up to ``min(rank, max(1, int(m * prior_fraction)))``
          probes as a random orthogonal basis spanning the top prior directions ``U[:, :k]``, and
          fills the remaining ``m - k`` probes with random directions explicitly orthogonalized
          against ``U`` so every step both exploits the prior and explores unseen dimensions.
        - ``probe_mode="gaussian"``: draws ``X ~ N(0, Sigma)`` and optionally QR-orthogonalizes.

        Returns Delta_X of shape (D, m) in float64.
        """
        if m <= 0:
            raise ValueError(f"m must be positive, got {m}")
        if sigma <= 0:
            raise ValueError(f"sigma must be positive, got {sigma}")

        has_prior = self.U is not None and self.weights is not None and self.U.shape[1] > 0

        if probe_mode == "structured" and has_prior and m <= self.dim:
            r_avail = int(self.U.shape[1])
            if m == 1:
                k_prior = 1
            else:
                target_k = max(1, int(round(m * float(prior_fraction))))
                # Leave room for exploration whenever m > 1 and dim > r_avail
                max_k = min(r_avail, m if r_avail >= self.dim else max(1, m - 1))
                k_prior = min(target_k, max_k)
            U_top = self.U[:, :k_prior]
            R_rot, _ = np.linalg.qr(rng.standard_normal((k_prior, k_prior)))
            P_prior = U_top @ R_rot  # (D, k_prior), orthonormal inside span(U_top)

            n_exp = m - k_prior
            if n_exp > 0:
                Z = rng.standard_normal((self.dim, n_exp))
                # Strictly orthogonalize exploratory probes against the entire known prior U
                Z = Z - self.U @ (self.U.T @ Z)
                # Re-orthogonalize once for numerical precision
                Z = Z - P_prior @ (P_prior.T @ Z)
                Q_exp, _ = np.linalg.qr(Z, mode="reduced")
                Q = np.hstack([P_prior, Q_exp])
            else:
                Q = P_prior
            return Q * float(sigma)

        if probe_mode not in ("structured", "gaussian"):
            raise ValueError(f"Unknown probe_mode={probe_mode!r}; expected 'structured' or 'gaussian'")

        Z = rng.standard_normal((self.dim, m))
        sqrt_a = math.sqrt(self.alpha)
        X = sqrt_a * Z
        if has_prior:
            scale = np.sqrt(self.alpha + np.maximum(self.weights, 0.0)) - sqrt_a
            X = X + self.U @ (scale[:, None] * (self.U.T @ Z))

        if orthogonalize and m <= self.dim:
            Q, _ = np.linalg.qr(X, mode="reduced")
            return Q * float(sigma)
        norms = np.linalg.norm(X, axis=0, keepdims=True) + 1e-12
        return X * (float(sigma) / norms)

    def update(
        self,
        V_new: np.ndarray,
        s_new: np.ndarray,
        decay: float = 0.8,
        gain: float = 1.0,
    ) -> None:
        """Merge new right singular vectors V_new (D, r_new) and singular values
        s_new (r_new,) into U @ diag(weights) @ U.T via thin QR + small SVD.
        """
        if self.max_rank == 0:
            return
        V_arr = np.asarray(V_new, dtype=np.float64)
        s_arr = np.asarray(s_new, dtype=np.float64)
        if V_arr.size == 0 or s_arr.size == 0 or s_arr[0] <= 1e-12:
            return
        if V_arr.ndim != 2 or V_arr.shape[0] != self.dim:
            raise ValueError(f"Expected V_new of shape ({self.dim}, r), got {V_arr.shape}")

        s_norm = s_arr / (s_arr[0] + 1e-12)
        w_new = float(gain) * (s_norm ** 2)

        if self.U is None or self.weights is None or self.U.shape[1] == 0:
            r = min(self.max_rank, V_arr.shape[1])
            Q, _ = np.linalg.qr(V_arr[:, :r], mode="reduced")
            self.U = Q.copy()
            self.weights = w_new[: Q.shape[1]].copy()
            return

        B = np.hstack(
            [
                self.U * np.sqrt(np.maximum(float(decay) * self.weights, 0.0))[None, :],
                V_arr * np.sqrt(np.maximum(w_new, 0.0))[None, :],
            ]
        )
        Q, R = np.linalg.qr(B, mode="reduced")
        U_r, S_r, _ = np.linalg.svd(R, full_matrices=False)
        r = min(self.max_rank, len(S_r))
        self.U = Q @ U_r[:, :r]
        self.weights = S_r[:r] ** 2

    def energy_capture(self, vec: np.ndarray) -> float:
        """Fraction of squared L2 norm of ``vec`` captured inside span(U)."""
        v = np.asarray(vec, dtype=np.float64).reshape(-1)
        denom = float(np.dot(v, v))
        if denom <= 1e-24 or self.U is None or self.U.shape[1] == 0:
            return 0.0
        proj = self.U.T @ v
        return float(np.dot(proj, proj) / denom)

    def save(self, path: Union[str, Path]) -> None:
        """Persist prior state to a compressed ``.npz`` file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            dim=np.array(self.dim, dtype=np.int64),
            alpha=np.array(self.alpha, dtype=np.float64),
            max_rank=np.array(self.max_rank, dtype=np.int64),
            has_u=np.array(self.U is not None and self.U.shape[1] > 0, dtype=np.bool_),
            U=np.zeros((self.dim, 0), dtype=np.float64) if self.U is None else self.U,
            weights=np.zeros((0,), dtype=np.float64) if self.weights is None else self.weights,
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "DirectionalPrior":
        """Load a previously saved ``DirectionalPrior`` from ``.npz``."""
        data = np.load(path)
        has_u = bool(data["has_u"])
        return cls(
            dim=int(data["dim"]),
            alpha=float(data["alpha"]),
            max_rank=int(data["max_rank"]),
            U=data["U"].astype(np.float64) if has_u else None,
            weights=data["weights"].astype(np.float64) if has_u else None,
        )


# ---------------------------------------------------------------------------
# Dual Regularized Jacobian Estimate
# ---------------------------------------------------------------------------


@dataclass
class DualJacobianEstimate:
    """Factored regularized Jacobian estimate: J_hat = J0 + A @ B.T.

    ``A`` has shape (K, m) and ``B`` has shape (D, m). ``J0`` may be ``None``, a
    dense (K, D) array, or another factored ``DualJacobianEstimate`` so that prior
    Jacobians can be carried across steps without materializing (K, D).
    """

    A: np.ndarray  # (K, m)
    B: np.ndarray  # (D, m)
    J0: Optional[Union[np.ndarray, "DualJacobianEstimate"]] = None

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self.A.shape[0]), int(self.B.shape[0]))

    def rmatvec(self, grad_s: np.ndarray) -> np.ndarray:
        """Compute J_hat.T @ grad_s in O((K + D) * m) without forming (K, D)."""
        gs = np.asarray(grad_s, dtype=np.float64)
        g = self.B @ (self.A.T @ gs)
        if self.J0 is not None:
            if isinstance(self.J0, DualJacobianEstimate):
                g = g + self.J0.rmatvec(gs)
            else:
                g = g + self.J0.T @ gs
        return g

    def matvec(self, delta: np.ndarray) -> np.ndarray:
        """Predict Delta_s = J_hat @ delta for 1D (D,) or 2D (D, n) delta."""
        d = np.asarray(delta, dtype=np.float64)
        out = self.A @ (self.B.T @ d)
        if self.J0 is not None:
            if isinstance(self.J0, DualJacobianEstimate):
                out = out + self.J0.matvec(d)
            else:
                out = out + self.J0 @ d
        return out

    def scaled(self, factor: float) -> "DualJacobianEstimate":
        """Return a factored copy scaled by ``factor``."""
        f = float(factor)
        j0_scaled: Optional[Union[np.ndarray, DualJacobianEstimate]]
        if self.J0 is None:
            j0_scaled = None
        elif isinstance(self.J0, DualJacobianEstimate):
            j0_scaled = self.J0.scaled(f)
        else:
            j0_scaled = f * self.J0
        return DualJacobianEstimate(A=f * self.A, B=self.B.copy(), J0=j0_scaled)

    def to_dense(self) -> np.ndarray:
        """Materialize full (K, D) Jacobian matrix."""
        J = self.A @ self.B.T
        if self.J0 is None:
            return J
        if isinstance(self.J0, DualJacobianEstimate):
            return J + self.J0.to_dense()
        return J + self.J0

    def _collect_factors(self) -> Tuple[np.ndarray, np.ndarray]:
        """Collect all factored terms into a single pair (A_all, B_all) when J0 is factored."""
        a_list = [self.A]
        b_list = [self.B]
        curr = self.J0
        while curr is not None:
            if isinstance(curr, DualJacobianEstimate):
                a_list.append(curr.A)
                b_list.append(curr.B)
                curr = curr.J0
            else:
                raise TypeError("Cannot collect factors when J0 is a dense matrix.")
        return np.hstack(a_list), np.hstack(b_list)

    def top_input_directions(
        self,
        rank: int,
        include_j0: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract top-``rank`` right singular vectors and singular values via QR + small SVD.

        By default operates on the innovation update ``A @ B.T`` in O(D * m^2 + K * m^2).
        Set ``include_j0=True`` (when ``J0`` is None or factored) to extract directions of
        the full combined Jacobian estimate.
        """
        if rank <= 0:
            return np.zeros((self.B.shape[0], 0), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        if include_j0 and isinstance(self.J0, DualJacobianEstimate):
            A_eff, B_eff = self._collect_factors()
        else:
            A_eff, B_eff = self.A, self.B

        Q, R_B = np.linalg.qr(B_eff, mode="reduced")  # Q: (D, r_b), R_B: (r_b, r_b)
        M = A_eff @ R_B.T  # (K, r_b)
        _, S, Vt = np.linalg.svd(M, full_matrices=False)
        r = min(int(rank), len(S))
        V_r = Q @ Vt[:r, :].T  # (D, r)
        return V_r, S[:r]

    def compress(self, max_rank: int) -> "DualJacobianEstimate":
        """Compress a factored estimate (including any factored J0 chain) to rank <= max_rank."""
        A_all, B_all = self._collect_factors()
        Q, R_B = np.linalg.qr(B_all, mode="reduced")
        M = A_all @ R_B.T
        U_m, S_m, Vt_m = np.linalg.svd(M, full_matrices=False)
        r = min(int(max_rank), len(S_m))
        A_new = U_m[:, :r] * S_m[:r][None, :]
        B_new = Q @ Vt_m[:r, :].T
        return DualJacobianEstimate(A=A_new, B=B_new, J0=None)


# ---------------------------------------------------------------------------
# Probing & Dual Estimator Functions
# ---------------------------------------------------------------------------


def probe_cosine_oracle(
    oracle_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    Delta_X: np.ndarray,
    diff_mode: Literal["forward", "central"] = "central",
    s_x: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Query a sequential black-box oracle returning cosine distances d(x) in R^K.

    Converts distances to cosine similarities s(x) = 1 - d(x) and returns (s_x, Delta_S)
    with Delta_S of shape (K, m).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    DX = np.asarray(Delta_X, dtype=np.float64)
    m = DX.shape[1]
    if s_x is None:
        s_x = 1.0 - np.asarray(oracle_fn(x_arr), dtype=np.float64)
    else:
        s_x = np.asarray(s_x, dtype=np.float64)
    K = s_x.shape[0]
    Delta_S = np.empty((K, m), dtype=np.float64)

    if diff_mode == "forward":
        for i in range(m):
            s_plus = 1.0 - np.asarray(oracle_fn(x_arr + DX[:, i]), dtype=np.float64)
            Delta_S[:, i] = s_plus - s_x
    elif diff_mode == "central":
        for i in range(m):
            d_i = DX[:, i]
            s_plus = 1.0 - np.asarray(oracle_fn(x_arr + d_i), dtype=np.float64)
            s_minus = 1.0 - np.asarray(oracle_fn(x_arr - d_i), dtype=np.float64)
            Delta_S[:, i] = 0.5 * (s_plus - s_minus)
    else:
        raise ValueError(f"Unknown diff_mode: {diff_mode}")
    return s_x, Delta_S


def probe_cosine_oracle_batched(
    batch_oracle_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    Delta_X: np.ndarray,
    diff_mode: Literal["forward", "central"] = "central",
    s_x: Optional[np.ndarray] = None,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Query a batched black-box oracle returning cosine distances D(X) of shape (N, K).

    Stacks probe perturbations into mini-batches of ``batch_size`` to amortize GPU
    inference overhead. Returns (s_x, Delta_S) where Delta_S has shape (K, m).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    DX = np.asarray(Delta_X, dtype=np.float64)
    m = DX.shape[1]

    def _eval_chunks(points: np.ndarray) -> np.ndarray:
        outs = []
        for start in range(0, points.shape[0], max(1, int(batch_size))):
            chunk = points[start : start + batch_size]
            d_chunk = np.asarray(batch_oracle_fn(chunk), dtype=np.float64)
            outs.append(1.0 - d_chunk)
        return np.concatenate(outs, axis=0)

    if diff_mode == "forward":
        plus_pts = x_arr[None, :] + DX.T  # (m, D)
        if s_x is None:
            all_pts = np.vstack([x_arr[None, :], plus_pts])
            all_s = _eval_chunks(all_pts)
            s_x_out = all_s[0]
            s_plus = all_s[1:]
        else:
            s_x_out = np.asarray(s_x, dtype=np.float64)
            s_plus = _eval_chunks(plus_pts)
        Delta_S = (s_plus - s_x_out[None, :]).T  # (K, m)
        return s_x_out, Delta_S

    if diff_mode == "central":
        plus_pts = x_arr[None, :] + DX.T  # (m, D)
        minus_pts = x_arr[None, :] - DX.T  # (m, D)
        if s_x is None:
            all_pts = np.vstack([x_arr[None, :], plus_pts, minus_pts])
            all_s = _eval_chunks(all_pts)
            s_x_out = all_s[0]
            s_plus = all_s[1 : 1 + m]
            s_minus = all_s[1 + m : 1 + 2 * m]
        else:
            s_x_out = np.asarray(s_x, dtype=np.float64)
            all_pts = np.vstack([plus_pts, minus_pts])
            all_s = _eval_chunks(all_pts)
            s_plus = all_s[:m]
            s_minus = all_s[m : 2 * m]
        Delta_S = (0.5 * (s_plus - s_minus)).T  # (K, m)
        return s_x_out, Delta_S

    raise ValueError(f"Unknown diff_mode: {diff_mode}")


def estimate_jacobian_dual(
    Delta_X: np.ndarray,
    Delta_S: np.ndarray,
    lam: float = 1e-4,
    J0: Optional[Union[np.ndarray, DualJacobianEstimate]] = None,
    prior: Optional[DirectionalPrior] = None,
) -> DualJacobianEstimate:
    """Dual regularized multi-class Jacobian estimator.

    Solves:
        min_J  0.5 ||Delta_S - J Delta_X||_F^2
               + 0.5 * lam * tr((J - J0) Sigma^{-1} (J - J0)^T)

    in O(m^3 + D * r * m + K * m^2) via the dual form:
        J_hat = J0 + (Delta_S - J0 Delta_X) (Delta_X^T Sigma Delta_X + lam I_m)^{-1} Delta_X^T Sigma
    """
    DX = np.asarray(Delta_X, dtype=np.float64)
    DS = np.asarray(Delta_S, dtype=np.float64)
    if DX.ndim != 2 or DS.ndim != 2:
        raise ValueError(f"Delta_X and Delta_S must be 2D; got {DX.shape} and {DS.shape}")
    if DX.shape[1] != DS.shape[1]:
        raise ValueError(f"Mismatched probe counts: {DX.shape[1]} vs {DS.shape[1]}")
    if lam <= 0:
        raise ValueError(f"lam must be positive, got {lam}")

    m = DX.shape[1]
    B = prior.matmul(DX) if prior is not None else DX.copy()  # (D, m)
    G = DX.T @ B + float(lam) * np.eye(m, dtype=np.float64)  # (m, m), SPD
    if J0 is None:
        R = DS
    elif isinstance(J0, DualJacobianEstimate):
        R = DS - J0.matvec(DX)
    else:
        R = DS - np.asarray(J0, dtype=np.float64) @ DX

    # Solve A @ G = R  <=>  G.T @ A.T = R.T (G is symmetric positive definite)
    try:
        A = np.linalg.solve(G, R.T).T  # (K, m)
    except np.linalg.LinAlgError:
        A = np.linalg.lstsq(G, R.T, rcond=None)[0].T
    return DualJacobianEstimate(A=A, B=B, J0=J0)


# ---------------------------------------------------------------------------
# Multi-Class Objectives and Gradients in Similarity Space s in R^K
# ---------------------------------------------------------------------------


def targeted_margin_value(s: np.ndarray, target_idx: int) -> float:
    """Exact targeted margin matching ``query_attack.py``'s ``margin_loss``.

    Returns max_{j != target} s[j] - s[target]. Negative values mean the target
    class has strictly higher cosine similarity than every competitor (fooled).
    """
    s_arr = np.asarray(s, dtype=np.float64)
    other = np.ones(s_arr.shape[0], dtype=bool)
    other[target_idx] = False
    return float(np.max(s_arr[other]) - s_arr[target_idx])


def targeted_margin_grad(
    s: np.ndarray,
    target_idx: int,
    temperature: float = 0.05,
) -> np.ndarray:
    """Ascent gradient w.r.t. s of smooth targeted margin:

        L(s) = s[target] - temperature * logsumexp(s[j != target] / temperature)
    """
    s_arr = np.asarray(s, dtype=np.float64)
    grad = np.zeros_like(s_arr)
    grad[target_idx] = 1.0
    other = np.ones(len(s_arr), dtype=bool)
    other[target_idx] = False
    logits = s_arr[other] / float(temperature)
    logits = logits - np.max(logits)
    probs = np.exp(logits)
    probs = probs / np.sum(probs)
    grad[other] = -probs
    return grad


def cross_entropy_ascent_grad(
    s: np.ndarray,
    target_idx: int,
    logit_scale: float = 50.0,
) -> np.ndarray:
    """Ascent gradient w.r.t. s of negative targeted cross-entropy:

        F(s) = log softmax(logit_scale * s)[target]
        grad_s F(s) = logit_scale * (e_target - softmax(logit_scale * s))

    Matches ``query_attack.py``'s temperature-scaled cross-entropy objective.
    """
    s_arr = np.asarray(s, dtype=np.float64)
    scaled = s_arr * float(logit_scale)
    shifted = scaled - np.max(scaled)
    probs = np.exp(shifted)
    probs = probs / np.sum(probs)
    grad = -probs
    grad[target_idx] += 1.0
    return float(logit_scale) * grad


def similarity_objective_value(
    s: np.ndarray,
    target_idx: int,
    loss_mode: Literal["smooth_margin", "cross_entropy"] = "smooth_margin",
    temperature: float = 0.05,
    logit_scale: float = 50.0,
) -> float:
    """Scalar objective to MAXIMIZE in similarity space s."""
    s_arr = np.asarray(s, dtype=np.float64)
    if loss_mode == "smooth_margin":
        other = np.ones(len(s_arr), dtype=bool)
        other[target_idx] = False
        logits = s_arr[other] / float(temperature)
        m = float(np.max(logits))
        lse = m + math.log(float(np.sum(np.exp(logits - m))))
        return float(s_arr[target_idx] - float(temperature) * lse)
    if loss_mode == "cross_entropy":
        scaled = s_arr * float(logit_scale)
        m = float(np.max(scaled))
        log_z = m + math.log(float(np.sum(np.exp(scaled - m))))
        return float(scaled[target_idx] - log_z)
    raise ValueError(f"Unknown loss_mode: {loss_mode}")


def similarity_objective_grad(
    s: np.ndarray,
    target_idx: int,
    loss_mode: Literal["smooth_margin", "cross_entropy"] = "smooth_margin",
    temperature: float = 0.05,
    logit_scale: float = 50.0,
) -> np.ndarray:
    """Ascent gradient of ``similarity_objective_value`` w.r.t. s."""
    if loss_mode == "smooth_margin":
        return targeted_margin_grad(s, target_idx, temperature=temperature)
    if loss_mode == "cross_entropy":
        return cross_entropy_ascent_grad(s, target_idx, logit_scale=logit_scale)
    raise ValueError(f"Unknown loss_mode: {loss_mode}")


# ---------------------------------------------------------------------------
# Orthonormal Image Perturbation Bases
# ---------------------------------------------------------------------------


def _dct_1d_orthonormal(n: int, k: int) -> np.ndarray:
    """Build (n, k) matrix whose columns are the first k orthonormal 1D DCT-II basis vectors."""
    if not (1 <= k <= n):
        raise ValueError(f"k must satisfy 1 <= k <= n, got k={k}, n={n}")
    n_idx = np.arange(n, dtype=np.float64)[:, None]
    u_idx = np.arange(k, dtype=np.float64)[None, :]
    basis = np.cos(math.pi * (2.0 * n_idx + 1.0) * u_idx / (2.0 * n))
    scales = np.full((1, k), math.sqrt(2.0 / n), dtype=np.float64)
    scales[0, 0] = math.sqrt(1.0 / n)
    return basis * scales


class PerturbationBasis:
    """Base interface mapping compressed coordinates u in R^D to image tensors (B, C, H, W)."""

    channels: int
    height: int
    width: int
    dim: int

    def decode_torch(self, u: torch.Tensor) -> torch.Tensor:
        """Map (B, D) or (D,) coordinates to (B, C, H, W) or (C, H, W) pixel perturbations."""
        raise NotImplementedError

    def encode_torch(self, delta_img: torch.Tensor) -> torch.Tensor:
        """Transpose / projection map (B, C, H, W) or (C, H, W) -> (B, D) or (D,)."""
        raise NotImplementedError

    @property
    def num_pixels(self) -> int:
        return int(self.channels * self.height * self.width)

    def rms_to_l2_sigma(self, pixel_rms: float) -> float:
        """Convert desired per-pixel RMS perturbation amplitude to L2 norm sigma in basis space."""
        return float(pixel_rms) * math.sqrt(self.num_pixels)


class DCT2DBasis(PerturbationBasis):
    """Orthonormal low-frequency 2D DCT-II basis per RGB channel.

    Strictly orthonormal (P^T P = I_D): L2 norms and inner products in basis space equal
    pixel-space L2 norms and inner products, and ``encode_torch`` is the exact adjoint of
    ``decode_torch`` so white-box gradients map via ``g_basis = encode_torch(g_pixel)``.
    """

    def __init__(
        self,
        channels: int = 3,
        height: int = 224,
        width: int = 224,
        dct_size: int = 16,
    ) -> None:
        self.channels = int(channels)
        self.height = int(height)
        self.width = int(width)
        self.kh = min(int(dct_size), self.height)
        self.kw = min(int(dct_size), self.width)
        self.dim = self.channels * self.kh * self.kw
        self._ch_np = _dct_1d_orthonormal(self.height, self.kh)
        self._cw_np = _dct_1d_orthonormal(self.width, self.kw)
        self._cache: Dict[Tuple[torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _mats(self, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        if key not in self._cache:
            with torch.inference_mode(False):
                ch = torch.from_numpy(self._ch_np.copy()).to(device=device, dtype=dtype)
                cw = torch.from_numpy(self._cw_np.copy()).to(device=device, dtype=dtype)
            self._cache[key] = (ch, cw)
        return self._cache[key]

    def decode_torch(self, u: torch.Tensor) -> torch.Tensor:
        is_1d = u.ndim == 1
        u_2d = u.unsqueeze(0) if is_1d else u
        bsz = u_2d.shape[0]
        coeffs = u_2d.reshape(bsz, self.channels, self.kh, self.kw)
        ch, cw = self._mats(u_2d.device, u_2d.dtype)
        # (H, kh) @ (B, C, kh, kw) @ (kw, W) -> (B, C, H, W)
        imgs = torch.matmul(torch.matmul(ch, coeffs), cw.T)
        return imgs[0] if is_1d else imgs

    def encode_torch(self, delta_img: torch.Tensor) -> torch.Tensor:
        is_3d = delta_img.ndim == 3
        img_4d = delta_img.unsqueeze(0) if is_3d else delta_img
        bsz = img_4d.shape[0]
        ch, cw = self._mats(img_4d.device, img_4d.dtype)
        coeffs = torch.matmul(torch.matmul(ch.T, img_4d), cw)
        out = coeffs.reshape(bsz, self.dim)
        return out[0] if is_3d else out


class PatchGridBasis(PerturbationBasis):
    """Orthonormal piecewise-constant square-patch grid basis per channel.

    Partitions H x W into ``grid_size x grid_size`` non-overlapping tiles, each normalized
    to unit L2 norm. Closely mirrors Square Attack's spatial block structure.
    """

    def __init__(
        self,
        channels: int = 3,
        height: int = 224,
        width: int = 224,
        grid_size: int = 16,
    ) -> None:
        self.channels = int(channels)
        self.height = int(height)
        self.width = int(width)
        self.gh = min(int(grid_size), self.height)
        self.gw = min(int(grid_size), self.width)
        self.dim = self.channels * self.gh * self.gw

        # Build separable orthonormal block indicator matrices (H, gh) and (W, gw)
        self._bh_np = self._block_matrix(self.height, self.gh)
        self._bw_np = self._block_matrix(self.width, self.gw)
        self._cache: Dict[Tuple[torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def _block_matrix(length: int, n_blocks: int) -> np.ndarray:
        mat = np.zeros((length, n_blocks), dtype=np.float64)
        edges = np.linspace(0, length, n_blocks + 1, dtype=int)
        for b in range(n_blocks):
            start, end = int(edges[b]), int(edges[b + 1])
            width = max(1, end - start)
            mat[start:end, b] = 1.0 / math.sqrt(width)
        return mat

    def _mats(self, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        if key not in self._cache:
            with torch.inference_mode(False):
                bh = torch.from_numpy(self._bh_np.copy()).to(device=device, dtype=dtype)
                bw = torch.from_numpy(self._bw_np.copy()).to(device=device, dtype=dtype)
            self._cache[key] = (bh, bw)
        return self._cache[key]

    def decode_torch(self, u: torch.Tensor) -> torch.Tensor:
        is_1d = u.ndim == 1
        u_2d = u.unsqueeze(0) if is_1d else u
        bsz = u_2d.shape[0]
        grid = u_2d.reshape(bsz, self.channels, self.gh, self.gw)
        bh, bw = self._mats(u_2d.device, u_2d.dtype)
        imgs = torch.matmul(torch.matmul(bh, grid), bw.T)
        return imgs[0] if is_1d else imgs

    def encode_torch(self, delta_img: torch.Tensor) -> torch.Tensor:
        is_3d = delta_img.ndim == 3
        img_4d = delta_img.unsqueeze(0) if is_3d else delta_img
        bsz = img_4d.shape[0]
        bh, bw = self._mats(img_4d.device, img_4d.dtype)
        grid = torch.matmul(torch.matmul(bh.T, img_4d), bw)
        out = grid.reshape(bsz, self.dim)
        return out[0] if is_3d else out


class IdentityBasis(PerturbationBasis):
    """Raw pixel-space identity basis (D = C * H * W)."""

    def __init__(self, channels: int = 3, height: int = 224, width: int = 224) -> None:
        self.channels = int(channels)
        self.height = int(height)
        self.width = int(width)
        self.dim = self.channels * self.height * self.width

    def decode_torch(self, u: torch.Tensor) -> torch.Tensor:
        if u.ndim == 1:
            return u.reshape(self.channels, self.height, self.width)
        return u.reshape(u.shape[0], self.channels, self.height, self.width)

    def encode_torch(self, delta_img: torch.Tensor) -> torch.Tensor:
        if delta_img.ndim == 3:
            return delta_img.reshape(self.dim)
        return delta_img.reshape(delta_img.shape[0], self.dim)


def build_perturbation_basis(
    basis_type: Literal["dct", "patch", "pixel"],
    channels: int = 3,
    height: int = 224,
    width: int = 224,
    basis_size: int = 16,
) -> PerturbationBasis:
    """Factory for orthonormal image perturbation bases."""
    if basis_type == "dct":
        return DCT2DBasis(channels=channels, height=height, width=width, dct_size=basis_size)
    if basis_type == "patch":
        return PatchGridBasis(channels=channels, height=height, width=width, grid_size=basis_size)
    if basis_type == "pixel":
        return IdentityBasis(channels=channels, height=height, width=width)
    raise ValueError(f"Unknown basis_type={basis_type!r}; expected 'dct', 'patch', or 'pixel'")


# ---------------------------------------------------------------------------
# Vision Black-Box Cosine Oracle (AudioCLIP / ImageBind / OpenCLIP)
# ---------------------------------------------------------------------------


class VisionCosineOracle:
    """Black-box vision oracle returning K-dimensional cosine distances d(x) = 1 - C z(x).

    Wraps any model compatible with ``models.forward_model`` (e.g., ``AudioCLIPWrapper``,
    ``ImageBindWrapper``, ``OpenCLIPWrapper``) and evaluates perturbations in a chosen
    ``PerturbationBasis`` around a current base image in [0, 1] space, clamped to
    ``[lower, upper]`` (JND or uniform L_inf bounds).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        label_embeddings: torch.Tensor,
        basis: PerturbationBasis,
        device: Union[str, torch.device],
        *,
        normalize_embeddings: bool = True,
        use_amp: bool = False,
        amp_dtype: torch.dtype = torch.float16,
        modality: str = "vision",
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.basis = basis
        self.normalize_embeddings = bool(normalize_embeddings)
        self.use_amp = bool(use_amp) and self.device.type == "cuda"
        self.amp_dtype = amp_dtype
        self.modality = modality
        self.label_embeddings_norm = F.normalize(
            label_embeddings.to(device=self.device, dtype=torch.float32),
            dim=-1,
            eps=1e-8,
        )
        self.num_classes = int(self.label_embeddings_norm.shape[0])
        self.query_count = 0

    def reset_query_count(self) -> None:
        self.query_count = 0

    def query_images_01(self, imgs_01: torch.Tensor, batch_size: int = 64) -> np.ndarray:
        """Query raw [0, 1] RGB images (B, C, H, W) and return cosine distances (B, K)."""
        if imgs_01.ndim == 3:
            imgs_01 = imgs_01.unsqueeze(0)
        n = int(imgs_01.shape[0])
        dists_chunks = []
        for start in range(0, n, max(1, int(batch_size))):
            chunk = imgs_01[start : start + batch_size].to(device=self.device, dtype=torch.float32)
            x_model = _norm_vision(chunk)
            embeds = _forward_frozen(
                self.model,
                x_model,
                self.modality,
                normalize=self.normalize_embeddings,
                amp_enabled=self.use_amp,
                amp_dtype=self.amp_dtype,
            )
            sims = _cosine_logits(embeds, self.label_embeddings_norm)
            dists_chunks.append(1.0 - sims.astype(np.float64))
        self.query_count += n
        return np.concatenate(dists_chunks, axis=0)

    def make_basis_oracle(
        self,
        x_base_01: torch.Tensor,
        lower_01: torch.Tensor,
        upper_01: torch.Tensor,
        batch_size: int = 64,
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Return a batched oracle ``f(U) -> distances (N, K)`` around ``x_base_01``.

        ``U`` has shape (N, D) in basis coordinates; perturbations are decoded to image
        space, added to ``x_base_01``, and clamped to ``[lower_01, upper_01]``.
        """
        base = x_base_01.detach().to(device=self.device, dtype=torch.float32)
        if base.ndim == 4:
            base = base.squeeze(0)
        low = lower_01.detach().to(device=self.device, dtype=torch.float32)
        high = upper_01.detach().to(device=self.device, dtype=torch.float32)
        if low.ndim == 4:
            low = low.squeeze(0)
        if high.ndim == 4:
            high = high.squeeze(0)

        def _batch_fn(U_np: np.ndarray) -> np.ndarray:
            U_arr = np.asarray(U_np, dtype=np.float32)
            is_1d = U_arr.ndim == 1
            if is_1d:
                U_arr = U_arr[None, :]
            U_t = torch.from_numpy(U_arr).to(device=self.device, dtype=torch.float32)
            deltas = self.basis.decode_torch(U_t)  # (N, C, H, W)
            cand = torch.clamp(base.unsqueeze(0) + deltas, min=low.unsqueeze(0), max=high.unsqueeze(0))
            dists = self.query_images_01(cand, batch_size=batch_size)
            return dists[0] if is_1d else dists

        return _batch_fn

    def true_gradient_in_basis(
        self,
        x_01: torch.Tensor,
        target_idx: int,
        *,
        loss_mode: Literal["smooth_margin", "cross_entropy"] = "smooth_margin",
        temperature: float = 0.05,
        logit_scale: float = 50.0,
    ) -> np.ndarray:
        """Diagnostic-only white-box ascent gradient of the similarity objective in basis space.

        Does NOT increment ``query_count`` and is never fed into the black-box estimator;
        used exclusively to measure cosine alignment ``cos(g_hat, g_true)`` in smoke tests.
        """
        img = x_01.detach().to(device=self.device, dtype=torch.float32)
        if img.ndim == 3:
            img = img.unsqueeze(0)
        img = img.clone().requires_grad_(True)

        with torch.enable_grad():
            x_model = _norm_vision(img)
            embeds = self.model.forward(x_model, self.modality, normalize=self.normalize_embeddings)
            embeds_norm = F.normalize(embeds.float(), dim=-1, eps=1e-8)
            sims = (embeds_norm @ self.label_embeddings_norm.T).squeeze(0)  # (K,)
            if loss_mode == "smooth_margin":
                mask = torch.ones(self.num_classes, dtype=torch.bool, device=self.device)
                mask[target_idx] = False
                obj = sims[target_idx] - float(temperature) * torch.logsumexp(
                    sims[mask] / float(temperature), dim=0
                )
            elif loss_mode == "cross_entropy":
                scaled = sims * float(logit_scale)
                obj = scaled[target_idx] - torch.logsumexp(scaled, dim=0)
            else:
                raise ValueError(f"Unknown loss_mode: {loss_mode}")
            grad_pixel = torch.autograd.grad(obj, img)[0].squeeze(0)  # (C, H, W)

        grad_basis = self.basis.encode_torch(grad_pixel.detach()).cpu().numpy().astype(np.float64)
        return grad_basis


# ---------------------------------------------------------------------------
# JND-Bounded Jacobian-Guided Iterative Black-Box Attack
# ---------------------------------------------------------------------------


def _cosine_similarity_1d(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-18 or nb <= 1e-18:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def jacobian_guided_attack_single(
    oracle: VisionCosineOracle,
    x_clean_01: torch.Tensor,
    target_idx: int,
    lower_01: torch.Tensor,
    upper_01: torch.Tensor,
    *,
    n_steps: int = 25,
    m_probes: int = 16,
    probe_rms: float = 0.01,
    lam_rel: float = 1e-3,
    step_size: float = 0.02,
    step_mode: Literal["sign", "l2"] = "sign",
    diff_mode: Literal["forward", "central"] = "central",
    loss_mode: Literal["smooth_margin", "cross_entropy"] = "smooth_margin",
    temperature: float = 0.05,
    logit_scale: float = 50.0,
    prior: Optional[DirectionalPrior] = None,
    update_prior: bool = True,
    prior_rank: int = 16,
    prior_decay: float = 0.6,
    prior_gain: float = 1.0,
    use_j0: bool = False,
    j0_decay: float = 0.5,
    j0_max_rank: int = 16,
    line_search_scales: Tuple[float, ...] = (1.0, 0.5, 0.25),
    batch_size: int = 64,
    margin_threshold: float = -0.005,
    stop_on_solved: bool = False,
    clamp_probes_to_box: bool = False,
    eval_diagnostics: bool = False,
    val_probes: int = 0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run an iterative black-box targeted attack using the dual Jacobian estimator.

    Every adversarial iterate is strictly clamped to ``[lower_01, upper_01]`` (e.g., the
    JND-calibrated L_inf ball from ``compute_jnd_bounds``). Probe queries default to valid
    ``[0, 1]`` image range (``clamp_probes_to_box=False``) so finite differences stay
    unbiased even when ``x_curr`` sits on the JND box boundary.

    Args:
        oracle: ``VisionCosineOracle`` wrapping the black-box encoder and basis.
        x_clean_01: Clean image tensor in [0, 1], shape (C, H, W) or (1, C, H, W).
        target_idx: Target class index in [0, K).
        lower_01, upper_01: Per-pixel feasible box bounds in [0, 1].
        n_steps: Number of Jacobian estimation + ascent iterations.
        m_probes: Number of probe directions per step (2*m queries for central diff).
        probe_rms: Per-pixel RMS perturbation amplitude for probes (converted to basis L2).
        lam_rel: Relative ridge regularization ``lam = lam_rel * sigma^2``.
        step_size: Per-pixel L_inf step size (if ``step_mode='sign'``) or per-pixel RMS
            step size (if ``step_mode='l2'``).
        prior: Optional ``DirectionalPrior`` (modified in-place when ``update_prior=True``).
        clamp_probes_to_box: If True, also clamp finite-difference probe queries to
            ``[lower_01, upper_01]`` instead of ``[0, 1]``.
        eval_diagnostics: If True, computes white-box ``cos(g_hat, g_true)`` and subspace
            energy capture at each step (never leaked into the black-box estimator).
        val_probes: Optional number of extra held-out probes per step to measure Jacobian
            prediction cosine similarity & R^2 (not counted in attack queries).
    """
    rng = np.random.default_rng(seed)
    device = oracle.device
    basis = oracle.basis

    x_curr = x_clean_01.detach().to(device=device, dtype=torch.float32)
    if x_curr.ndim == 4:
        x_curr = x_curr.squeeze(0)
    low = lower_01.detach().to(device=device, dtype=torch.float32)
    high = upper_01.detach().to(device=device, dtype=torch.float32)
    if low.ndim == 4:
        low = low.squeeze(0)
    if high.ndim == 4:
        high = high.squeeze(0)
    x_curr = torch.clamp(x_curr, min=low, max=high)
    probe_low = low if clamp_probes_to_box else torch.zeros_like(low)
    probe_high = high if clamp_probes_to_box else torch.ones_like(high)

    sigma = basis.rms_to_l2_sigma(probe_rms)
    lam = float(lam_rel) * (sigma ** 2)
    zero_u = np.zeros(basis.dim, dtype=np.float64)

    oracle.reset_query_count()
    s_curr = 1.0 - oracle.query_images_01(x_curr.unsqueeze(0), batch_size=batch_size)[0]
    obj_curr = similarity_objective_value(
        s_curr, target_idx, loss_mode=loss_mode, temperature=temperature, logit_scale=logit_scale
    )
    margin_curr = targeted_margin_value(s_curr, target_idx)
    rank_curr = int(np.sum(s_curr > s_curr[target_idx]) + 1)

    history: List[Dict[str, Any]] = [
        {
            "step": 0,
            "queries": int(oracle.query_count),
            "target_sim": float(s_curr[target_idx]),
            "margin": float(margin_curr),
            "objective": float(obj_curr),
            "target_rank": int(rank_curr),
            "accepted": True,
            "grad_cos": None,
            "prior_energy_capture": None,
            "val_pred_cos": None,
            "val_r2": None,
        }
    ]

    j0_est: Optional[DualJacobianEstimate] = None

    for step_idx in range(1, int(n_steps) + 1):
        if stop_on_solved and margin_curr <= margin_threshold:
            break

        # 1. Sample m probes (anisotropically from prior if provided, else isotropic orthonormal)
        if prior is not None:
            DX = prior.sample_probes(m=m_probes, sigma=sigma, rng=rng, orthogonalize=True)
        else:
            Z = rng.standard_normal((basis.dim, m_probes))
            if m_probes <= basis.dim:
                Q, _ = np.linalg.qr(Z, mode="reduced")
                DX = Q * sigma
            else:
                DX = Z * (sigma / (np.linalg.norm(Z, axis=0, keepdims=True) + 1e-12))

        # 2. Query black-box oracle around current x_curr
        batch_oracle = oracle.make_basis_oracle(x_curr, probe_low, probe_high, batch_size=batch_size)
        _, DS = probe_cosine_oracle_batched(
            batch_oracle,
            zero_u,
            DX,
            diff_mode=diff_mode,
            s_x=s_curr,
            batch_size=batch_size,
        )

        # 3. Estimate local multi-class Jacobian in dual form
        j0_in = j0_est.scaled(j0_decay) if (use_j0 and j0_est is not None) else None
        est = estimate_jacobian_dual(DX, DS, lam=lam, J0=j0_in, prior=prior)

        # 4. Compute zero-extra-query multi-class ascent direction in basis space
        grad_s = similarity_objective_grad(
            s_curr,
            target_idx,
            loss_mode=loss_mode,
            temperature=temperature,
            logit_scale=logit_scale,
        )
        g_basis = est.rmatvec(grad_s)

        # Optional diagnostic evaluation (does NOT affect black-box queries or updates)
        grad_cos: Optional[float] = None
        prior_capture: Optional[float] = None
        val_pred_cos: Optional[float] = None
        val_r2: Optional[float] = None

        if eval_diagnostics:
            g_true = oracle.true_gradient_in_basis(
                x_curr,
                target_idx,
                loss_mode=loss_mode,
                temperature=temperature,
                logit_scale=logit_scale,
            )
            grad_cos = _cosine_similarity_1d(g_basis, g_true)
            if prior is not None and prior.rank > 0:
                prior_capture = prior.energy_capture(g_true)

        if val_probes > 0:
            saved_q = oracle.query_count
            Zv = rng.standard_normal((basis.dim, int(val_probes)))
            Qv, _ = np.linalg.qr(Zv, mode="reduced") if val_probes <= basis.dim else (
                Zv / (np.linalg.norm(Zv, axis=0, keepdims=True) + 1e-12),
                None,
            )
            DX_val = Qv * sigma
            _, DS_val = probe_cosine_oracle_batched(
                batch_oracle,
                zero_u,
                DX_val,
                diff_mode=diff_mode,
                s_x=s_curr,
                batch_size=batch_size,
            )
            oracle.query_count = saved_q  # Validation probes are diagnostic only
            DS_pred = est.matvec(DX_val)
            val_pred_cos = _cosine_similarity_1d(DS_pred.ravel(), DS_val.ravel())
            ss_res = float(np.sum((DS_val - DS_pred) ** 2))
            ss_tot = float(np.sum((DS_val - np.mean(DS_val)) ** 2)) + 1e-18
            val_r2 = 1.0 - ss_res / ss_tot

        # 5. Decode estimated direction to image space & evaluate candidate step(s)
        g_t = torch.from_numpy(g_basis.astype(np.float32)).to(device=device)
        g_img = basis.decode_torch(g_t)  # (C, H, W)
        if step_mode == "sign":
            base_delta = g_img.sign() * float(step_size)
        elif step_mode == "l2":
            g_norm = float(g_img.norm().item()) + 1e-12
            target_l2 = basis.rms_to_l2_sigma(step_size)
            base_delta = g_img * (target_l2 / g_norm)
        else:
            raise ValueError(f"Unknown step_mode: {step_mode}")

        scales = tuple(line_search_scales) if len(line_search_scales) > 0 else (1.0,)
        cand_imgs = torch.stack(
            [torch.clamp(x_curr + float(sc) * base_delta, min=low, max=high) for sc in scales],
            dim=0,
        )
        cand_sims = 1.0 - oracle.query_images_01(cand_imgs, batch_size=batch_size)
        cand_objs = [
            similarity_objective_value(
                cand_sims[k],
                target_idx,
                loss_mode=loss_mode,
                temperature=temperature,
                logit_scale=logit_scale,
            )
            for k in range(len(scales))
        ]
        best_k = int(np.argmax(cand_objs))
        accepted = cand_objs[best_k] > obj_curr
        if accepted:
            x_curr = cand_imgs[best_k].detach()
            s_curr = cand_sims[best_k]
            obj_curr = cand_objs[best_k]
            margin_curr = targeted_margin_value(s_curr, target_idx)
            rank_curr = int(np.sum(s_curr > s_curr[target_idx]) + 1)

        # 6. Update cross-step / cross-run directional prior and optional compressed J0
        if prior is not None and update_prior:
            V_r, S_r = est.top_input_directions(rank=prior_rank)
            prior.update(V_r, S_r, decay=prior_decay, gain=prior_gain)
        if use_j0:
            j0_est = est.compress(max_rank=j0_max_rank)

        history.append(
            {
                "step": step_idx,
                "queries": int(oracle.query_count),
                "target_sim": float(s_curr[target_idx]),
                "margin": float(margin_curr),
                "objective": float(obj_curr),
                "target_rank": int(rank_curr),
                "accepted": bool(accepted),
                "grad_cos": grad_cos,
                "prior_energy_capture": prior_capture,
                "val_pred_cos": val_pred_cos,
                "val_r2": val_r2,
            }
        )

    return {
        "x_adv_01": x_curr.detach().cpu(),
        "final_sims": s_curr,
        "final_target_sim": float(s_curr[target_idx]),
        "final_margin": float(margin_curr),
        "final_rank": int(rank_curr),
        "queries": int(oracle.query_count),
        "history": history,
        "prior": prior,
    }


def warmup_directional_prior(
    oracle: VisionCosineOracle,
    warmup_images_01: List[torch.Tensor],
    lower_bounds_01: List[torch.Tensor],
    upper_bounds_01: List[torch.Tensor],
    *,
    prior: Optional[DirectionalPrior] = None,
    alpha: float = 0.05,
    max_rank: int = 16,
    m_probes: int = 24,
    probe_rms: float = 0.01,
    lam_rel: float = 1e-3,
    diff_mode: Literal["forward", "central"] = "central",
    decay: float = 0.6,
    gain: float = 1.0,
    batch_size: int = 64,
    seed: int = 0,
) -> Tuple[DirectionalPrior, int]:
    """Warm up a cross-run ``DirectionalPrior`` by probing a set of images.

    Uses full K-class similarity shifts ``Delta_S`` across all classes (no target label
    required) to isolate the dominant input-space directions that move embeddings inside
    ``span(C)``. Returns ``(prior, total_queries_used)``.
    """
    rng = np.random.default_rng(seed)
    basis = oracle.basis
    if prior is None:
        prior = DirectionalPrior(dim=basis.dim, alpha=alpha, max_rank=max_rank)

    sigma = basis.rms_to_l2_sigma(probe_rms)
    lam = float(lam_rel) * (sigma ** 2)
    zero_u = np.zeros(basis.dim, dtype=np.float64)

    q_before = oracle.query_count
    for x_img, low, high in zip(warmup_images_01, lower_bounds_01, upper_bounds_01):
        DX = prior.sample_probes(m=m_probes, sigma=sigma, rng=rng, orthogonalize=True)
        batch_oracle = oracle.make_basis_oracle(x_img, low, high, batch_size=batch_size)
        _, DS = probe_cosine_oracle_batched(
            batch_oracle,
            zero_u,
            DX,
            diff_mode=diff_mode,
            s_x=None,
            batch_size=batch_size,
        )
        est = estimate_jacobian_dual(DX, DS, lam=lam, prior=prior)
        V_r, S_r = est.top_input_directions(rank=max_rank)
        prior.update(V_r, S_r, decay=decay, gain=gain)

    return prior, int(oracle.query_count - q_before)
