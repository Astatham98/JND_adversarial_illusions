#!/usr/bin/env python3
"""Colab smoke test for Dual Regularized Multi-Class Jacobian estimation on AudioCLIP images.

Directly tests whether full K-class cosine-distance Jacobian estimation + cross-step and
cross-run directional priors improve perturbation direction estimation over isotropic probing
and the repository's existing JND-guided Square Attack baseline.

Quick Colab usage:
    !git clone -b feat/jacobian-direction-estimation https://github.com/Astatham98/JND_adversarial_illusions.git
    %cd JND_adversarial_illusions
    !pip install -q -r colab/requirements_colab.txt
    !python colab/jacobian_audioclip_smoke_test.py --download-weights

Offline mock verification (no GPU or AudioCLIP weights required):
    python colab/jacobian_audioclip_smoke_test.py --mock
"""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure repository root is importable regardless of current working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from Generate_JND_Matrix import CalculateJND, compute_jnd_bounds
except ImportError:
    CalculateJND = None  # type: ignore[assignment]
    compute_jnd_bounds = None  # type: ignore[assignment]

from jacobian_estimator import (
    DirectionalPrior,
    VisionCosineOracle,
    _cosine_logits,
    _norm_vision,
    build_perturbation_basis,
    jacobian_guided_attack_single,
    targeted_margin_value,
    warmup_directional_prior,
)


def _resolve_amp_local(device: torch.device, use_amp: bool) -> Tuple[bool, torch.dtype]:
    if use_amp and device.type == "cuda" and torch.cuda.is_available():
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        if torch.cuda.get_device_capability(dev_idx)[0] >= 8:
            return True, torch.bfloat16
        return True, torch.float16
    return False, torch.float32


class _StandaloneAudioCLIPWrapper(nn.Module):
    """Exact equivalent of models.AudioCLIPWrapper without requiring imagebind/open_clip imports."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.flag = "audioclip"

    def forward(self, X: Any, modality: str, normalize: bool = True) -> torch.Tensor:
        if modality == "vision":
            modality = "image"
        if modality == "text":
            if isinstance(X, str):
                X = [X]
            X = [[i] for i in X]
        features = self.model.forward(**{modality: X}, normalize=normalize)[0][0]
        if modality == "audio":
            return features[0]
        if modality == "image":
            return features[1]
        if modality == "text":
            return features[2]
        raise NotImplementedError(f"Unsupported modality: {modality}")


AUDIOCLIP_FULL_URL = (
    "https://github.com/AndreyGuzhov/AudioCLIP/releases/download/v0.1/"
    "AudioCLIP-Full-Training.pt"
)
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "bpe" / "AudioCLIP-Full-Training.pt"
DRIVE_WEIGHTS_PATH = Path(
    "/content/drive/MyDrive/jnd_illusions/bpe/AudioCLIP-Full-Training.pt"
)

# 64 diverse ImageNet-style classes for zero-dataset smoke testing
BUILTIN_CLASSES: List[str] = [
    "tench", "goldfish", "great white shark", "bald eagle", "tree frog",
    "loggerhead turtle", "king penguin", "killer whale", "golden retriever", "beagle",
    "tabby cat", "lion", "tiger", "giant panda", "african elephant",
    "zebra", "gorilla", "airliner", "aircraft carrier", "ambulance",
    "backpack", "banana", "barn", "basketball", "beach wagon",
    "bicycle", "bookcase", "cannon", "canoe", "castle",
    "cello", "cheeseburger", "coffee mug", "convertible", "coral reef",
    "daisy", "electric guitar", "espresso", "fire engine", "fountain",
    "grand piano", "hamburger", "hot air balloon", "ice cream", "jeep",
    "lighthouse", "mountain bike", "mushroom", "orange", "parachute",
    "pizza", "police van", "school bus", "schooner", "ski mask",
    "soccer ball", "space shuttle", "sports car", "steam locomotive", "strawberry",
    "sunglasses", "suspension bridge", "tractor", "volcano",
]


class _MockLowRankVisionEncoder(nn.Module):
    """Differentiable synthetic encoder whose sensitivity concentrates in a low-rank DCT subspace.

    Used strictly for ``--mock`` offline verification of the full smoke-test pipeline.
    """

    def __init__(self, basis, embed_dim: int = 64, true_rank: int = 8, seed: int = 7) -> None:
        super().__init__()
        self.flag = "mock_audioclip"
        self.basis = basis
        rng = np.random.default_rng(seed)
        U_true, _ = np.linalg.qr(rng.standard_normal((basis.dim, true_rank)), mode="reduced")
        W_sub = rng.standard_normal((embed_dim, true_rank)) @ U_true.T
        W_bg = 0.03 * rng.standard_normal((embed_dim, basis.dim))
        self.register_buffer("W_proj", torch.from_numpy((W_sub + W_bg).astype(np.float32)))
        self.register_buffer("bias", torch.from_numpy((0.1 * rng.standard_normal(embed_dim)).astype(np.float32)))

    def forward(self, x: torch.Tensor, modality: str = "vision", normalize: bool = True) -> torch.Tensor:
        if modality != "vision":
            raise NotImplementedError(f"Mock encoder only supports vision, got {modality}")
        u = self.basis.encode_torch(x.float()) / math.sqrt(self.basis.num_pixels)  # (B, D)
        h = torch.tanh(F.linear(u, self.W_proj, self.bias))
        if normalize:
            h = F.normalize(h, dim=-1, eps=1e-8)
        return h


def ensure_audioclip_weights(weights_path: Path, download: bool) -> Path:
    """Locate AudioCLIP-Full-Training.pt locally, in Drive, or download if requested."""
    if weights_path.is_file():
        return weights_path
    if DRIVE_WEIGHTS_PATH.is_file():
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        weights_path.symlink_to(DRIVE_WEIGHTS_PATH)
        print(f"Symlinked AudioCLIP weights from Drive: {DRIVE_WEIGHTS_PATH} -> {weights_path}")
        return weights_path
    if download:
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading AudioCLIP weights to {weights_path} ...")
        urllib.request.urlretrieve(AUDIOCLIP_FULL_URL, str(weights_path))
        print(f"Downloaded {weights_path} ({weights_path.stat().st_size / 1e6:.1f} MB)")
        return weights_path
    raise FileNotFoundError(
        f"AudioCLIP weights not found at {weights_path}.\n"
        f"Re-run with `--download-weights` or download manually via:\n"
        f"  wget {AUDIOCLIP_FULL_URL} -P bpe/"
    )


def load_image_01(path: Path, size: int = 224) -> torch.Tensor:
    """Load an RGB image, resize+center-crop to size x size, and return [3, H, W] float32 in [0, 1]."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = size / min(w, h)
        new_w, new_h = max(size, int(round(w * scale))), max(size, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.BICUBIC)
        left = (new_w - size) // 2
        top = (new_h - size) // 2
        img = img.crop((left, top, left + size, top + size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous().clamp(0.0, 1.0)


def make_synthetic_textured_image(idx: int, size: int = 224) -> torch.Tensor:
    """Deterministic smooth natural-like RGB image for extra warm-up probes when no dataset is mounted."""
    rng = np.random.default_rng(1000 + idx)
    yy, xx = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size), indexing="ij")
    img = np.zeros((3, size, size), dtype=np.float32)
    for c in range(3):
        acc = np.full((size, size), rng.uniform(0.35, 0.65), dtype=np.float32)
        for _ in range(6):
            fx = rng.uniform(1.0, 6.0)
            fy = rng.uniform(1.0, 6.0)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            amp = rng.uniform(0.04, 0.14)
            acc += amp * np.sin(2.0 * math.pi * (fx * xx + fy * yy) + phase).astype(np.float32)
        img[c] = np.clip(acc, 0.05, 0.95)
    return torch.from_numpy(img)


DRIVE_IMAGENET_CANDIDATES: Tuple[Path, ...] = (
    REPO_ROOT / "data" / "imagenet",
    Path("/content/drive/MyDrive/jnd_illusions/data/imagenet"),
    Path("/content/drive/MyDrive/imagenet"),
)


def resolve_imagenet_root(explicit_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate an ImageNet directory locally or on mounted Google Drive."""
    candidates: List[Path] = []
    if explicit_dir is not None:
        candidates.append(explicit_dir)
    candidates.extend(DRIVE_IMAGENET_CANDIDATES)
    for path in candidates:
        if path.is_dir():
            return path
    return None


def save_tensor_png(img_01: torch.Tensor, path: Path) -> None:
    """Save a [3, H, W] (or [1, 3, H, W]) float tensor in [0, 1] as an RGB PNG."""
    t = img_01.detach().cpu().float()
    if t.ndim == 4:
        t = t.squeeze(0)
    arr = (t.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


def _find_images_in_dir(root: Path, n_needed: int) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)
    if not paths:
        return []
    # Stride across sorted files so multi-class trees (like ImageNet val/n0*) span diverse classes
    stride = max(1, len(paths) // max(1, n_needed))
    return paths[::stride][:n_needed]


def load_smoke_test_images(
    *,
    n_warmup: int,
    n_test: int,
    image_dir: Optional[Path],
    imagenet_root: Optional[Path],
    use_imagenet: bool,
    size: int = 224,
) -> Tuple[List[Tuple[str, torch.Tensor]], List[Tuple[str, torch.Tensor]], str, int]:
    """Load (warmup_images, test_images, source_description, n_synthetic_padded)."""
    candidates: List[Tuple[str, torch.Tensor]] = []
    n_needed = n_warmup + n_test
    source_desc = "built-in repo images"

    if image_dir is not None and image_dir.is_dir():
        chosen = _find_images_in_dir(image_dir, n_needed)
        for p in chosen:
            rel = str(p.relative_to(image_dir))
            candidates.append((rel, load_image_01(p, size=size)))
        if candidates:
            source_desc = str(image_dir)
    elif use_imagenet and imagenet_root is not None:
        search_root = (imagenet_root / "val") if (imagenet_root / "val").is_dir() else imagenet_root
        chosen = _find_images_in_dir(search_root, n_needed)
        for p in chosen:
            rel = str(p.relative_to(search_root))
            candidates.append((rel, load_image_01(p, size=size)))
        if candidates:
            source_desc = str(search_root)

    if not candidates:
        repo_imgs = [
            REPO_ROOT / "image" / "street.png",
            REPO_ROOT / "image" / "illusion.png",
            REPO_ROOT / "image" / "perturbed_street.png",
        ]
        for p in repo_imgs:
            if p.is_file():
                candidates.append((p.name, load_image_01(p, size=size)))

    # Pad with deterministic textured synthetic images if more warm-up/test samples are needed
    synth_idx = 0
    while len(candidates) < n_needed:
        candidates.append((f"synthetic_{synth_idx:02d}", make_synthetic_textured_image(synth_idx, size=size)))
        synth_idx += 1

    # Put real repo/dataset images into the test split first so the evaluated target is a real photo
    test_items = candidates[:n_test]
    warmup_items = candidates[n_test : n_test + n_warmup]
    return warmup_items, test_items, source_desc, synth_idx


def encode_class_labels(
    model: nn.Module,
    device: torch.device,
    *,
    use_imagenet: bool,
    imagenet_root: Optional[Path],
    is_mock: bool,
    mock_embed_dim: int = 64,
    seed: int = 0,
) -> Tuple[List[str], torch.Tensor]:
    """Return (class_names, label_embeddings [K, d]) on ``device``."""
    if is_mock:
        rng = np.random.default_rng(seed + 42)
        embs = rng.standard_normal((len(BUILTIN_CLASSES), mock_embed_dim)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12
        return list(BUILTIN_CLASSES), torch.from_numpy(embs).to(device)

    label_txt_candidates = [
        p
        for p in (
            imagenet_root / "imagenet1000_clsidx_to_labels.txt" if imagenet_root is not None else None,
            REPO_ROOT / "data" / "imagenet" / "imagenet1000_clsidx_to_labels.txt",
        )
        if p is not None and p.is_file()
    ]
    if use_imagenet and label_txt_candidates:
        label_txt = label_txt_candidates[0]
        with open(label_txt, "r") as f:
            label_dict = ast.literal_eval(f.read().replace("\n", ""))
        names = [label_dict[i].split(",")[0] for i in range(len(label_dict))]

        embs_cache = REPO_ROOT / "outputs" / "embeddings" / "imagenet_audioclip_embeddings.npy"
        drive_cache = Path(
            "/content/drive/MyDrive/jnd_illusions/outputs/embeddings/imagenet_audioclip_embeddings.npy"
        )
        cache_hit = embs_cache if embs_cache.is_file() else (drive_cache if drive_cache.is_file() else None)
        if cache_hit is not None:
            print(f"Loading cached 1000 ImageNet AudioCLIP label embeddings from {cache_hit} ...")
            embs_np = np.load(cache_hit)
            return names, torch.from_numpy(embs_np).to(device=device, dtype=torch.float32)

        print(f"Encoding 1000 ImageNet class prompts from {label_txt} with AudioCLIP text tower...")
        prompts = [f"A photo of a {name}." for name in names]
        embs_list = []
        bs = 64
        with torch.inference_mode():
            for start in range(0, len(prompts), bs):
                chunk = prompts[start : start + bs]
                out = model.forward(chunk, "text", normalize=True)
                embs_list.append(out.detach().float().cpu())
        embs = torch.cat(embs_list, dim=0)
        embs_cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(embs_cache, embs.numpy())
        print(f"Cached ImageNet label embeddings to {embs_cache}")
        return names, embs.to(device=device, dtype=torch.float32)

    if use_imagenet:
        print(
            "Note: imagenet1000_clsidx_to_labels.txt not found; using built-in 64 class prompts "
            "with your ImageNet images."
        )

    # Zero-dataset fallback: encode BUILTIN_CLASSES directly with AudioCLIP's text tower
    prompts = [f"A photo of a {name}." for name in BUILTIN_CLASSES]
    embs_list = []
    bs = 32
    with torch.inference_mode():
        for start in range(0, len(prompts), bs):
            chunk = prompts[start : start + bs]
            out = model.forward(chunk, "text", normalize=True)
            embs_list.append(out.detach().float().cpu())
    embs = torch.cat(embs_list, dim=0).to(device)
    return list(BUILTIN_CLASSES), embs


def compute_image_bounds(
    x_01: torch.Tensor,
    *,
    eps: float,
    use_jnd: bool,
    gamma: float,
    jnd_estimator: Optional[CalculateJND],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Compute per-pixel [lower, upper] bounds in [0, 1], optionally JND-calibrated."""
    if use_jnd and jnd_estimator is not None:
        with torch.inference_mode():
            jnd = jnd_estimator(x_01)
        lower, upper = compute_jnd_bounds(x_01, jnd, eps=eps, gamma=gamma, value_range=1.0)
        return lower, upper, jnd
    lower = (x_01 - eps).clamp(0.0, 1.0)
    upper = (x_01 + eps).clamp(0.0, 1.0)
    return lower, upper, None


def run_square_attack_baseline(
    model: nn.Module,
    x_01: torch.Tensor,
    target_idx: int,
    label_embeddings: torch.Tensor,
    *,
    eps: float,
    n_queries_budget: int,
    jnd_matrix: Optional[torch.Tensor],
    gamma: float,
    temperature: float,
    logit_scale: float,
    device: torch.device,
    use_amp: bool,
    tmp_dir: Path,
) -> Optional[Dict[str, Any]]:
    """Run the repo's existing JND-guided Square Attack for an apples-to-apples query baseline."""
    try:
        from query_attack import dense_to_onehot, square_attack_linf
    except ImportError as exc:
        print(
            f"    Skipping square_attack_baseline (optional dependency missing: {exc}). "
            "Install colab/requirements_colab.txt to enable it."
        )
        return None

    num_classes = int(label_embeddings.shape[0])
    y_onehot = dense_to_onehot(np.array([target_idx]), n_cls=num_classes)
    x_norm = _norm_vision(x_01.unsqueeze(0).to(device))
    jnd_4d = jnd_matrix.unsqueeze(0).to(device) if jnd_matrix is not None else None
    metrics_path = tmp_dir / "square_baseline_metrics.npy"

    t0 = time.time()
    n_q, x_best_01 = square_attack_linf(
        model,
        x_norm,
        y_onehot,
        eps=eps,
        n_iters=max(2, int(n_queries_budget)),
        p_init=0.05,
        metrics_path=str(metrics_path),
        targeted=True,
        loss_type="cross_entropy",
        modality="vision",
        device=str(device),
        label_embeddings=label_embeddings,
        gamma=gamma,
        temperature=temperature,
        full_flag=True,
        normalize_embeddings=True,
        JND_matrix=jnd_4d,
        use_amp=use_amp,
        metrics_save_every=max(50, int(n_queries_budget)),
        logit_scale=logit_scale,
        margin_threshold=-0.005,
    )
    elapsed = time.time() - t0

    label_norm = F.normalize(label_embeddings.to(device=device, dtype=torch.float32), dim=-1, eps=1e-8)
    with torch.inference_mode():
        embeds = model.forward(_norm_vision(x_best_01.to(device)), "vision", normalize=True)
    sims = _cosine_logits(embeds, label_norm)[0].astype(np.float64)
    return {
        "queries": int(n_q[0]),
        "final_target_sim": float(sims[target_idx]),
        "final_margin": float(targeted_margin_value(sims, target_idx)),
        "final_rank": int(np.sum(sims > sims[target_idx]) + 1),
        "final_top1_idx": int(np.argmax(sims)),
        "elapsed_s": float(elapsed),
        "x_adv_01": x_best_01.squeeze(0).detach().cpu(),
    }


def _mean_non_null(history: List[Dict[str, Any]], key: str) -> Optional[float]:
    vals = [h[key] for h in history if h.get(key) is not None]
    if not vals:
        return None
    return float(np.mean(vals))


def _save_curves_plot(
    out_path: Path,
    results_by_method: Dict[str, Dict[str, Any]],
    square_baseline: Optional[Dict[str, Any]],
    clean_sim: float,
    clean_margin: float,
    random_capture: float,
) -> bool:
    """Save a 3-panel matplotlib plot of similarity, margin, and gradient alignment."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    colors = {
        "isotropic_jacobian": "#6c757d",
        "online_prior_jacobian": "#1f77b4",
        "cross_run_prior_jacobian": "#d62728",
    }

    for name, res in results_by_method.items():
        hist = res["history"]
        qs = [h["queries"] for h in hist]
        sims = [h["target_sim"] for h in hist]
        margins = [h["margin"] for h in hist]
        steps = [h["step"] for h in hist if h["grad_cos"] is not None]
        gcos = [h["grad_cos"] for h in hist if h["grad_cos"] is not None]
        c = colors.get(name, None)
        axes[0].plot(qs, sims, marker="o", markersize=3, label=name, color=c)
        axes[1].plot(qs, margins, marker="o", markersize=3, label=name, color=c)
        if steps:
            axes[2].plot(steps, gcos, marker="o", markersize=3, label=name, color=c)

    if square_baseline is not None:
        axes[0].scatter(
            [square_baseline["queries"]],
            [square_baseline["final_target_sim"]],
            marker="*",
            s=140,
            color="#2ca02c",
            zorder=5,
            label="square_attack_baseline (final)",
        )
        axes[1].scatter(
            [square_baseline["queries"]],
            [square_baseline["final_margin"]],
            marker="*",
            s=140,
            color="#2ca02c",
            zorder=5,
            label="square_attack_baseline (final)",
        )

    axes[0].axhline(clean_sim, linestyle="--", color="black", alpha=0.35, label="clean")
    axes[0].set_title("Target Cosine Similarity vs Queries")
    axes[0].set_xlabel("Black-Box Queries")
    axes[0].set_ylabel("Cosine Similarity s[target]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].axhline(0.0, linestyle="--", color="black", alpha=0.5, label="decision boundary (0)")
    axes[1].axhline(clean_margin, linestyle=":", color="gray", alpha=0.4)
    axes[1].set_title("Targeted Margin vs Queries (lower = better)")
    axes[1].set_xlabel("Black-Box Queries")
    axes[1].set_ylabel("max_{j!=t} s[j] - s[t]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].set_title(f"Direction Alignment cos(g_hat, g_true)\n(random r/D={random_capture:.3f})")
    axes[2].set_xlabel("Iteration")
    axes[2].set_ylabel("Cosine Similarity to True Gradient")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def _save_adversarial_comparison_grid(
    out_path: Path,
    clean_01: torch.Tensor,
    method_entries: List[Dict[str, Any]],
    *,
    clean_title: str,
    target_name: str,
    jnd_map: Optional[torch.Tensor] = None,
    amp_factor: float = 10.0,
) -> bool:
    """Save a 2-row visual grid: (top) clean & adversarial images, (bottom) JND map & 10x |delta|."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    clean_np = clean_01.detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    n_cols = 1 + len(method_entries)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.4 * n_cols, 7.2))
    if n_cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    axes[0, 0].imshow(clean_np)
    axes[0, 0].set_title(clean_title, fontsize=9)
    axes[0, 0].axis("off")

    if jnd_map is not None:
        jnd_np = jnd_map.detach().cpu().float().mean(dim=0).numpy()
        axes[1, 0].imshow(jnd_np, cmap="viridis")
        axes[1, 0].set_title("JND Sensitivity Map\n(brighter = larger budget)", fontsize=9)
    else:
        axes[1, 0].imshow(np.zeros_like(clean_np))
        axes[1, 0].set_title("Uniform L_inf Budget\n(JND disabled)", fontsize=9)
    axes[1, 0].axis("off")

    for col, entry in enumerate(method_entries, start=1):
        adv_np = entry["x_adv_01"].detach().cpu().float().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        diff = np.abs(adv_np - clean_np)
        linf_255 = float(diff.max() * 255.0)
        rms_255 = float(np.sqrt(np.mean(diff ** 2)) * 255.0)
        diff_vis = np.clip(diff * float(amp_factor), 0.0, 1.0)

        axes[0, col].imshow(adv_np)
        axes[0, col].set_title(
            f"{entry['label']}\npred: {entry['top1_name']}\n"
            f"rank={entry['rank']}/{entry['K']} | sim={entry['sim']:.3f}",
            fontsize=9,
        )
        axes[0, col].axis("off")

        axes[1, col].imshow(diff_vis)
        axes[1, col].set_title(
            f"{int(amp_factor)}x |x_adv - x_clean|\n"
            f"L_inf={linf_255:.1f}/255 | RMS={rms_255:.1f}/255",
            fontsize=9,
        )
        axes[1, col].axis("off")

    fig.suptitle(f"Target class: '{target_name}'", fontsize=11, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Colab smoke test: Dual Jacobian estimation + DirectionalPrior on AudioCLIP images."
    )
    parser.add_argument("--device", default=None, help="Device (default: cuda:0 if available else cpu).")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH, help="Path to AudioCLIP-Full-Training.pt.")
    parser.add_argument("--download-weights", action="store_true", help="Auto-download AudioCLIP weights if missing.")
    parser.add_argument("--image-dir", type=Path, default=None, help="Optional directory of images to test on.")
    parser.add_argument(
        "--imagenet-dir",
        type=Path,
        default=None,
        help="Explicit path to ImageNet directory (e.g. /content/drive/MyDrive/jnd_illusions/data/imagenet). Implies --use-imagenet.",
    )
    parser.add_argument(
        "--use-imagenet",
        action="store_true",
        help="Use ImageNet images & 1000 ImageNet classes (auto-checks data/imagenet and Google Drive).",
    )
    parser.add_argument("--builtin-demo", action="store_true", help="Force built-in images + 64-class text prompts.")
    parser.add_argument("--mock", action="store_true", help="Run offline with a synthetic low-rank vision encoder (no weights/GPU needed).")

    # Perturbation basis & JND constraints
    parser.add_argument("--basis", choices=["dct", "patch", "pixel"], default="dct", help="Orthonormal perturbation basis (default: dct).")
    parser.add_argument("--basis-size", type=int, default=16, help="Frequency/grid size k -> D = 3*k*k (default: 16 => D=768).")
    parser.add_argument("--image-size", type=int, default=224, help="Image resolution (224 for AudioCLIP; smaller allowed in --mock).")
    parser.add_argument("--eps", type=float, default=16.0, help="L_inf perturbation budget in 0..255 scale (default: 16).")
    parser.add_argument("--gamma", type=float, default=0.5, help="JND interpolation weight in [0, 1] (default: 0.5).")
    parser.add_argument("--jnd-temp", type=float, default=0.5, help="JND patch sampling temperature for Square Attack baseline.")
    parser.add_argument("--no-jnd", action="store_true", help="Disable JND bounds and use uniform L_inf eps.")

    # Jacobian & prior hyperparameters
    parser.add_argument("--n-warmup", type=int, default=4, help="Number of warm-up images for cross-run DirectionalPrior (default: 4).")
    parser.add_argument("--n-steps", type=int, default=15, help="Number of Jacobian ascent steps per test run (default: 15).")
    parser.add_argument("--m-probes", type=int, default=16, help="Probes per step (2*m queries for central diff; default: 16).")
    parser.add_argument("--warmup-probes", type=int, default=24, help="Probes per warm-up image (default: 24).")
    parser.add_argument("--prior-rank", type=int, default=16, help="Max rank r of DirectionalPrior U (default: 16).")
    parser.add_argument("--prior-alpha", type=float, default=0.05, help="Isotropic floor alpha in Sigma = alpha I + U diag(w) U^T.")
    parser.add_argument("--prior-decay", type=float, default=0.6, help="Exponential decay factor when merging singular vectors.")
    parser.add_argument("--probe-rms", type=float, default=0.01, help="Per-pixel RMS probe amplitude in [0, 1] units (default: 0.01).")
    parser.add_argument("--lam-rel", type=float, default=1e-3, help="Relative ridge penalty lam = lam_rel * sigma^2 (default: 1e-3).")
    parser.add_argument("--step-size", type=float, default=0.015, help="Per-pixel step size (default: 0.015 ~= 3.8/255).")
    parser.add_argument("--step-mode", choices=["sign", "l2"], default="sign", help="Ascent step projection mode (default: sign).")
    parser.add_argument("--diff-mode", choices=["central", "forward"], default="central", help="Finite difference mode (default: central).")
    parser.add_argument("--loss-mode", choices=["smooth_margin", "cross_entropy"], default="smooth_margin")
    parser.add_argument("--temperature", type=float, default=0.05, help="Smooth margin temperature (default: 0.05).")
    parser.add_argument("--logit-scale", type=float, default=50.0, help="Cross-entropy logit scale (default: 50.0).")
    parser.add_argument("--use-j0", action="store_true", help="Also carry compressed previous-step J0 across steps.")
    parser.add_argument("--val-probes", type=int, default=8, help="Held-out diagnostic probes per step for Jacobian R^2 (default: 8).")
    parser.add_argument("--no-diagnostics", action="store_true", help="Skip white-box gradient alignment diagnostic.")
    parser.add_argument("--no-square-baseline", action="store_true", help="Skip Square Attack baseline comparison.")
    parser.add_argument("--use-amp", action="store_true", help="Enable CUDA autocast (default FP32 for clean finite differences).")
    parser.add_argument("--batch-size", type=int, default=64, help="GPU batch size for oracle probing (default: 64).")
    parser.add_argument("--target-idx", type=int, default=None, help="Explicit target class index (default: mid-ranked class).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "jacobian_smoke_test")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        args.device if args.device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    img_size = args.image_size
    if not args.mock and img_size != 224:
        print(f"Warning: AudioCLIP expects 224x224 images; overriding --image-size {img_size} -> 224.")
        img_size = 224

    eps = float(args.eps) / 255.0
    use_jnd = not args.no_jnd
    want_imagenet = (args.use_imagenet or args.imagenet_dir is not None) and not args.builtin_demo
    imagenet_root = resolve_imagenet_root(args.imagenet_dir) if want_imagenet else None
    if want_imagenet and imagenet_root is None:
        print(
            "Warning: --use-imagenet requested, but no ImageNet folder was found at "
            f"{args.imagenet_dir or [str(p) for p in DRIVE_IMAGENET_CANDIDATES]}. "
            "Pass --imagenet-dir /content/drive/MyDrive/<path-to-imagenet> to point directly to your Drive folder."
        )
    use_imagenet = want_imagenet and imagenet_root is not None

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    basis = build_perturbation_basis(
        args.basis, channels=3, height=img_size, width=img_size, basis_size=args.basis_size
    )
    print(
        f"=== Dual Jacobian Smoke Test ===\n"
        f"Device: {device} | Mode: {'MOCK' if args.mock else 'AudioCLIP'} | "
        f"Basis: {args.basis}(size={args.basis_size}, D={basis.dim}) | "
        f"JND: {use_jnd} (eps={args.eps:.1f}/255, gamma={args.gamma})"
    )

    # 1. Load model
    if args.mock:
        model: nn.Module = _MockLowRankVisionEncoder(
            basis=basis, embed_dim=64, true_rank=min(8, args.prior_rank), seed=args.seed
        ).to(device).eval()
    else:
        weights_path = ensure_audioclip_weights(args.weights, download=args.download_weights)
        from AudioCLIP import AudioCLIP

        try:
            from models import AudioCLIPWrapper as _WrapperCls
        except ImportError:
            _WrapperCls = _StandaloneAudioCLIPWrapper

        print(f"Loading AudioCLIP from {weights_path} ...")
        model = _WrapperCls(AudioCLIP(pretrained=str(weights_path))).to(device).eval()

    # 2. Encode class text embeddings (anchor matrix C in R^{K x d})
    class_names, label_embeddings = encode_class_labels(
        model,
        device,
        use_imagenet=use_imagenet,
        imagenet_root=imagenet_root,
        is_mock=args.mock,
        seed=args.seed,
    )
    K = len(class_names)
    print(f"Loaded K={K} class text embeddings (dim={label_embeddings.shape[1]}).")

    # 3. Load warm-up + test images and compute JND bounds
    warmup_items, test_items, img_source, n_synth = load_smoke_test_images(
        n_warmup=args.n_warmup,
        n_test=1,
        image_dir=args.image_dir,
        imagenet_root=imagenet_root,
        use_imagenet=use_imagenet,
        size=img_size,
    )
    print(
        f"Loaded {len(test_items)} test + {len(warmup_items)} warm-up images from {img_source} "
        f"({n_synth} synthetic fallback)."
    )
    if use_jnd and CalculateJND is None:
        print("Warning: Generate_JND_Matrix unavailable (missing torchvision/matplotlib); using uniform L_inf bounds.")
        use_jnd = False
    jnd_est = CalculateJND(value_range=1.0, c_lt=0.3, pool_size=3).to(device) if use_jnd else None

    test_name, x_test_01 = test_items[0]
    x_test_01 = x_test_01.to(device)
    low_test, high_test, jnd_test = compute_image_bounds(
        x_test_01, eps=eps, use_jnd=use_jnd, gamma=args.gamma, jnd_estimator=jnd_est
    )

    amp_enabled, amp_dtype = _resolve_amp_local(device, args.use_amp)
    oracle = VisionCosineOracle(
        model=model,
        label_embeddings=label_embeddings,
        basis=basis,
        device=device,
        normalize_embeddings=True,
        use_amp=amp_enabled,
        amp_dtype=amp_dtype,
    )

    # Evaluate clean test image and pick a challenging target class
    clean_sims = 1.0 - oracle.query_images_01(x_test_01.unsqueeze(0), batch_size=args.batch_size)[0]
    order_desc = np.argsort(-clean_sims)
    orig_top1 = int(order_desc[0])
    if args.target_idx is not None:
        target_idx = int(args.target_idx)
    else:
        # Pick a class near rank K//3 so targeted attack has clear room to climb
        target_idx = int(order_desc[min(K - 1, max(1, K // 3))])
    clean_target_sim = float(clean_sims[target_idx])
    clean_margin = targeted_margin_value(clean_sims, target_idx)
    clean_rank = int(np.sum(clean_sims > clean_target_sim) + 1)
    print(
        f"Test image: {test_name} | Clean top-1: [{orig_top1}] {class_names[orig_top1]} "
        f"(sim={clean_sims[orig_top1]:.4f})\n"
        f"Target class: [{target_idx}] {class_names[target_idx]} "
        f"(clean sim={clean_target_sim:.4f}, margin={clean_margin:.4f}, rank={clean_rank}/{K})"
    )

    common_attack_kwargs = dict(
        n_steps=args.n_steps,
        m_probes=args.m_probes,
        probe_rms=args.probe_rms,
        lam_rel=args.lam_rel,
        step_size=args.step_size,
        step_mode=args.step_mode,
        diff_mode=args.diff_mode,
        loss_mode=args.loss_mode,
        temperature=args.temperature,
        logit_scale=args.logit_scale,
        prior_rank=args.prior_rank,
        prior_decay=args.prior_decay,
        use_j0=args.use_j0,
        batch_size=args.batch_size,
        eval_diagnostics=not args.no_diagnostics,
        val_probes=args.val_probes,
        seed=args.seed,
    )

    results_by_method: Dict[str, Dict[str, Any]] = {}

    # --- Method A: Isotropic Dual Jacobian (no directional prior) ---
    print("\n[1/4] Running isotropic_jacobian (no prior)...")
    t0 = time.time()
    res_iso = jacobian_guided_attack_single(
        oracle,
        x_test_01,
        target_idx,
        low_test,
        high_test,
        prior=None,
        update_prior=False,
        **common_attack_kwargs,
    )
    res_iso["elapsed_s"] = time.time() - t0
    results_by_method["isotropic_jacobian"] = res_iso

    # --- Method B: Online Within-Run DirectionalPrior ---
    print("[2/4] Running online_prior_jacobian (within-run DirectionalPrior)...")
    t0 = time.time()
    online_prior = DirectionalPrior(
        dim=basis.dim, alpha=args.prior_alpha, max_rank=args.prior_rank
    )
    res_online = jacobian_guided_attack_single(
        oracle,
        x_test_01,
        target_idx,
        low_test,
        high_test,
        prior=online_prior,
        update_prior=True,
        **common_attack_kwargs,
    )
    res_online["elapsed_s"] = time.time() - t0
    results_by_method["online_prior_jacobian"] = res_online

    # --- Method C: Cross-Run Warmed DirectionalPrior ---
    print(f"[3/4] Warming cross-run DirectionalPrior over {len(warmup_items)} images...")
    t_warm = time.time()
    warm_imgs, warm_lows, warm_highs = [], [], []
    for _, w_img in warmup_items:
        w_img_dev = w_img.to(device)
        wl, wh, _ = compute_image_bounds(
            w_img_dev, eps=eps, use_jnd=use_jnd, gamma=args.gamma, jnd_estimator=jnd_est
        )
        warm_imgs.append(w_img_dev)
        warm_lows.append(wl)
        warm_highs.append(wh)

    oracle.reset_query_count()
    warmed_prior, warmup_queries = warmup_directional_prior(
        oracle,
        warm_imgs,
        warm_lows,
        warm_highs,
        alpha=args.prior_alpha,
        max_rank=args.prior_rank,
        m_probes=args.warmup_probes,
        probe_rms=args.probe_rms,
        lam_rel=args.lam_rel,
        diff_mode=args.diff_mode,
        decay=args.prior_decay,
        batch_size=args.batch_size,
        seed=args.seed + 101,
    )
    warmed_prior_path = out_dir / "warmed_prior.npz"
    warmed_prior.save(warmed_prior_path)
    warmup_elapsed = time.time() - t_warm
    print(
        f"    Warmed prior rank={warmed_prior.rank}/{args.prior_rank} in "
        f"{warmup_queries} queries ({warmup_elapsed:.2f}s); saved -> {warmed_prior_path}"
    )

    # Check how much of the clean test image's true gradient lies inside the warmed cross-run subspace
    random_capture = float(warmed_prior.rank) / float(basis.dim)
    warmed_step0_capture: Optional[float] = None
    if not args.no_diagnostics:
        g_clean_true = oracle.true_gradient_in_basis(
            x_test_01,
            target_idx,
            loss_mode=args.loss_mode,
            temperature=args.temperature,
            logit_scale=args.logit_scale,
        )
        warmed_step0_capture = warmed_prior.energy_capture(g_clean_true)
        print(
            f"    Cross-run prior subspace energy capture on unseen test image: "
            f"{warmed_step0_capture:.4f} (random r/D baseline = {random_capture:.4f}, "
            f"enrichment = {warmed_step0_capture / max(random_capture, 1e-9):.2f}x)"
        )

    print("    Evaluating cross_run_prior_jacobian on held-out test image...")
    t0 = time.time()
    res_cross = jacobian_guided_attack_single(
        oracle,
        x_test_01,
        target_idx,
        low_test,
        high_test,
        prior=warmed_prior.copy(),
        update_prior=True,
        **common_attack_kwargs,
    )
    res_cross["elapsed_s"] = time.time() - t0
    results_by_method["cross_run_prior_jacobian"] = res_cross

    # --- Method D: Existing JND Square Attack Baseline (matched query budget) ---
    square_baseline: Optional[Dict[str, Any]] = None
    if not args.no_square_baseline:
        matched_queries = int(res_iso["queries"])
        print(f"[4/4] Running square_attack_baseline for {matched_queries} queries...")
        square_baseline = run_square_attack_baseline(
            model,
            x_test_01,
            target_idx,
            label_embeddings,
            eps=eps,
            n_queries_budget=matched_queries,
            jnd_matrix=jnd_test,
            gamma=args.gamma,
            temperature=args.jnd_temp,
            logit_scale=args.logit_scale,
            device=device,
            use_amp=amp_enabled,
            tmp_dir=out_dir,
        )

    # 4. Print concise comparison table
    print("\n" + "=" * 96)
    print(
        f"{'Method':<26} {'Queries':>7} {'Sim (Δ)':>15} {'Margin':>9} {'Rank':>7} "
        f"{'cos(ĝ,g)':>9} {'Val R²':>8} {'Time':>7}"
    )
    print("-" * 96)
    summary_rows: Dict[str, Any] = {}
    for name, res in results_by_method.items():
        hist = res["history"]
        gcos_mean = _mean_non_null(hist, "grad_cos")
        val_r2_mean = _mean_non_null(hist, "val_r2")
        val_cos_mean = _mean_non_null(hist, "val_pred_cos")
        cap_mean = _mean_non_null(hist, "prior_energy_capture")
        step1_gcos = hist[1]["grad_cos"] if len(hist) > 1 else None
        delta_sim = res["final_target_sim"] - clean_target_sim
        gcos_str = f"{gcos_mean:.4f}" if gcos_mean is not None else "n/a"
        r2_str = f"{val_r2_mean:.4f}" if val_r2_mean is not None else "n/a"
        print(
            f"{name:<26} {res['queries']:>7d} {res['final_target_sim']:>7.4f} ({delta_sim:+.4f}) "
            f"{res['final_margin']:>9.4f} {res['final_rank']:>4d}/{K:<3d} "
            f"{gcos_str:>9} {r2_str:>8} {res['elapsed_s']:>6.2f}s"
        )
        summary_rows[name] = {
            "queries": int(res["queries"]),
            "final_target_sim": float(res["final_target_sim"]),
            "delta_target_sim": float(delta_sim),
            "final_margin": float(res["final_margin"]),
            "final_rank": int(res["final_rank"]),
            "step1_grad_cos": step1_gcos,
            "mean_grad_cos": gcos_mean,
            "mean_prior_energy_capture": cap_mean,
            "mean_val_pred_cos": val_cos_mean,
            "mean_val_r2": val_r2_mean,
            "elapsed_s": float(res["elapsed_s"]),
            "history": hist,
        }

    if square_baseline is not None:
        delta_sq = square_baseline["final_target_sim"] - clean_target_sim
        print(
            f"{'square_attack_baseline':<26} {square_baseline['queries']:>7d} "
            f"{square_baseline['final_target_sim']:>7.4f} ({delta_sq:+.4f}) "
            f"{square_baseline['final_margin']:>9.4f} {square_baseline['final_rank']:>4d}/{K:<3d} "
            f"{'n/a':>9} {'n/a':>8} {square_baseline['elapsed_s']:>6.2f}s"
        )
        summary_rows["square_attack_baseline"] = {
            k: v for k, v in square_baseline.items() if k != "x_adv_01"
        }
    print("=" * 96)

    # Save individual clean + adversarial PNG images and a side-by-side visual comparison grid
    images_dir = out_dir / "images"
    save_tensor_png(x_test_01, images_dir / "clean.png")
    grid_entries: List[Dict[str, Any]] = []
    for name, res in results_by_method.items():
        save_tensor_png(res["x_adv_01"], images_dir / f"{name}.png")
        top1_idx = int(np.argmax(res["final_sims"]))
        grid_entries.append(
            {
                "label": name,
                "x_adv_01": res["x_adv_01"],
                "top1_name": class_names[top1_idx],
                "rank": int(res["final_rank"]),
                "K": K,
                "sim": float(res["final_target_sim"]),
            }
        )
    if square_baseline is not None and "x_adv_01" in square_baseline:
        save_tensor_png(square_baseline["x_adv_01"], images_dir / "square_attack_baseline.png")
        grid_entries.append(
            {
                "label": "square_attack_baseline",
                "x_adv_01": square_baseline["x_adv_01"],
                "top1_name": class_names[int(square_baseline["final_top1_idx"])],
                "rank": int(square_baseline["final_rank"]),
                "K": K,
                "sim": float(square_baseline["final_target_sim"]),
            }
        )
    print(f"Saved clean & adversarial PNGs to {images_dir}/")

    # Save JSON summary and optional matplotlib plots
    payload = {
        "config": {
            "mode": "mock" if args.mock else "audioclip",
            "device": str(device),
            "basis": args.basis,
            "basis_size": args.basis_size,
            "basis_dim": basis.dim,
            "image_size": img_size,
            "image_source": img_source,
            "num_classes": K,
            "eps_255": args.eps,
            "use_jnd": use_jnd,
            "gamma": args.gamma,
            "n_warmup": len(warmup_items),
            "n_synthetic_warmup": n_synth,
            "warmup_queries": warmup_queries,
            "n_steps": args.n_steps,
            "m_probes": args.m_probes,
            "prior_rank": args.prior_rank,
            "prior_alpha": args.prior_alpha,
            "probe_rms": args.probe_rms,
            "lam_rel": args.lam_rel,
            "step_size": args.step_size,
            "step_mode": args.step_mode,
            "diff_mode": args.diff_mode,
            "loss_mode": args.loss_mode,
            "use_j0": args.use_j0,
        },
        "test_image": test_name,
        "orig_top1_class": {"idx": orig_top1, "name": class_names[orig_top1], "sim": float(clean_sims[orig_top1])},
        "target_class": {
            "idx": target_idx,
            "name": class_names[target_idx],
            "clean_sim": clean_target_sim,
            "clean_margin": clean_margin,
            "clean_rank": clean_rank,
        },
        "cross_run_diagnostics": {
            "warmed_prior_rank": warmed_prior.rank,
            "random_subspace_capture": random_capture,
            "unseen_test_image_capture": warmed_step0_capture,
        },
        "methods": summary_rows,
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved summary JSON to {summary_path}")

    plot_path = out_dir / "smoke_test_curves.png"
    if _save_curves_plot(
        plot_path,
        results_by_method,
        square_baseline,
        clean_target_sim,
        clean_margin,
        random_capture,
    ):
        print(f"Saved comparison curves plot to {plot_path}")

    grid_path = out_dir / "adversarial_comparison.png"
    clean_title = (
        f"Clean ({Path(test_name).name})\n"
        f"pred: {class_names[orig_top1]}\n"
        f"target rank={clean_rank}/{K} | sim={clean_target_sim:.3f}"
    )
    if _save_adversarial_comparison_grid(
        grid_path,
        x_test_01,
        grid_entries,
        clean_title=clean_title,
        target_name=class_names[target_idx],
        jnd_map=jnd_test,
    ):
        print(f"Saved adversarial image comparison grid to {grid_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
