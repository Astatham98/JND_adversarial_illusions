"""Lightweight MLP embedding projectors for cross-space downstream bridging.

Supports both Stage 2 bridges:
- AudioCLIP (RN50, 1024-d) -> ImageBind / OpenCLIP ViT-H/14 (1024-d) for SDXL IP-Adapter.
- ImageBind (1024-d) -> LAION-CLAP (512-d) for fast 1-pass AudioLDM generation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class EmbeddingMLPProjector(nn.Module):
    """Two-layer MLP with LayerNorm, GELU, optional residual connection, and L2 normalization."""

    def __init__(
        self,
        in_dim: int = 1024,
        out_dim: int = 1024,
        hidden_dim: int = 2048,
        dropout: float = 0.1,
        normalize_output: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        self.normalize_output = normalize_output
        self.use_residual = (in_dim == out_dim)

        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        x_n = F.normalize(x.float(), dim=-1)
        out = self.net(x_n)
        if self.use_residual:
            out = out + x_n
        if self.normalize_output:
            out = F.normalize(out, dim=-1)
        return out


def projector_loss(
    pred: Tensor,
    target: Tensor,
    mse_weight: float = 1.0,
    cos_weight: float = 1.0,
) -> Tensor:
    """Combined MSE and cosine-alignment loss for embedding space projection."""
    pred_n = F.normalize(pred, dim=-1)
    tgt_n = F.normalize(target, dim=-1)
    mse = F.mse_loss(pred_n, tgt_n)
    cos = 1.0 - F.cosine_similarity(pred_n, tgt_n, dim=-1).mean()
    return mse_weight * mse + cos_weight * cos


def train_projector(
    src_embs: Tensor,
    tgt_embs: Tensor,
    *,
    hidden_dim: int = 2048,
    dropout: float = 0.1,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    val_fraction: float = 0.1,
    device: str = "cpu",
    seed: int = 0,
) -> Tuple[EmbeddingMLPProjector, Dict[str, float]]:
    """Train an EmbeddingMLPProjector on paired source and target embeddings."""
    torch.manual_seed(seed)
    src = F.normalize(src_embs.float(), dim=-1)
    tgt = F.normalize(tgt_embs.float(), dim=-1)
    n = src.shape[0]
    perm = torch.randperm(n)
    n_val = max(1, int(round(n * val_fraction))) if n >= 10 else 0

    val_idx = perm[:n_val]
    tr_idx = perm[n_val:] if n_val > 0 else perm

    train_loader = DataLoader(
        TensorDataset(src[tr_idx], tgt[tr_idx]),
        batch_size=min(batch_size, len(tr_idx)),
        shuffle=True,
    )

    model = EmbeddingMLPProjector(
        in_dim=src.shape[-1],
        out_dim=tgt.shape[-1],
        hidden_dim=hidden_dim,
        dropout=dropout,
        normalize_output=True,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_cos = -1.0
    best_state = None
    last_train_loss = 0.0

    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        for sb, tb in train_loader:
            sb, tb = sb.to(device), tb.to(device)
            optimizer.zero_grad()
            loss = projector_loss(model(sb), tb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * sb.shape[0]
        scheduler.step()
        last_train_loss = total_loss / max(1, len(tr_idx))

        if n_val > 0:
            model.eval()
            with torch.no_grad():
                pred_val = model(src[val_idx].to(device))
                val_cos = float(F.cosine_similarity(pred_val, tgt[val_idx].to(device), dim=-1).mean().item())
            if val_cos > best_val_cos:
                best_val_cos = val_cos
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        eval_idx = val_idx if n_val > 0 else tr_idx
        pred_eval = model(src[eval_idx].to(device))
        final_cos = float(F.cosine_similarity(pred_eval, tgt[eval_idx].to(device), dim=-1).mean().item())
        final_mse = float(F.mse_loss(pred_eval, tgt[eval_idx].to(device)).item())

    return model, {
        "train_loss": last_train_loss,
        "val_cosine": final_cos,
        "val_mse": final_mse,
    }


def save_projector(model: EmbeddingMLPProjector, path: str | Path, metrics: Optional[Dict[str, float]] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "in_dim": model.in_dim,
            "out_dim": model.out_dim,
            "hidden_dim": model.hidden_dim,
            "normalize_output": model.normalize_output,
            "state_dict": model.state_dict(),
            "metrics": metrics or {},
        },
        path,
    )


def load_projector(path: str | Path, device: str | torch.device = "cpu") -> EmbeddingMLPProjector:
    ckpt = torch.load(path, map_location=device)
    model = EmbeddingMLPProjector(
        in_dim=ckpt["in_dim"],
        out_dim=ckpt["out_dim"],
        hidden_dim=ckpt["hidden_dim"],
        dropout=0.0,
        normalize_output=ckpt.get("normalize_output", True),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Stage 2 embedding MLP projector.")
    parser.add_argument("--src", required=True, help="Path to source embeddings .npy [N, D_in]")
    parser.add_argument("--tgt", required=True, help="Path to target embeddings .npy [N, D_out]")
    parser.add_argument("--out", required=True, help="Output checkpoint .pt path")
    parser.add_argument("--hidden_dim", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    src = torch.from_numpy(np.load(args.src))
    tgt = torch.from_numpy(np.load(args.tgt))
    model, metrics = train_projector(
        src,
        tgt,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        seed=args.seed,
    )
    save_projector(model, args.out, metrics=metrics)
    print(f"Saved projector to {args.out} | metrics={metrics}")


if __name__ == "__main__":
    main()
