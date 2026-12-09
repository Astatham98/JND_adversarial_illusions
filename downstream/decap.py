"""Unified lightweight DeCap captioning decoder for both ImageBind and AudioCLIP.

Implements the DeCap (ICLR 2023) text-only training + support-memory projection paradigm:
1. Precompute a normalized text support memory bank M [N, 1024] using the frozen encoder's
   text tower (COCO captions for vision; AudioCaps captions for audio).
2. Train a lightweight causal Transformer decoder (prefix token projected from 1024-d
   text embedding) to reconstruct captions strictly from text embeddings (no paired media).
3. At cross-modal inference time (ImageBind image/audio or AudioCLIP image/audio), project the
   query embedding onto the convex hull of M via temperature-scaled softmax attention before
   autoregressive decoding.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm


def project_to_memory_bank(query_embs: Tensor, memory_bank: Tensor, tau: float = 0.01) -> Tensor:
    """Bridge cross-modal embedding gap by projecting queries onto a text support memory bank."""
    if tau <= 0:
        raise ValueError("tau must be positive")
    q = F.normalize(query_embs.float(), dim=-1)  # [B, D]
    m = F.normalize(memory_bank.float(), dim=-1)  # [N, D]
    sims = torch.matmul(q, m.T) / float(tau)  # [B, N]
    weights = F.softmax(sims, dim=-1)  # [B, N]
    projected = torch.matmul(weights, m)  # [B, D]
    return F.normalize(projected, dim=-1)


class DeCapDecoder(nn.Module):
    """Lightweight prefix-conditioned causal Transformer decoder (~4 layers, <1.5 GB VRAM)."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 1024,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 2048,
        max_seq_len: int = 64,
        dropout: float = 0.1,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.max_seq_len = max_seq_len
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

        self.prefix_proj = nn.Sequential(
            nn.Linear(embed_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_emb = nn.Embedding(max_seq_len + 1, d_model)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def _causal_mask(self, seq_len: int, device: torch.device) -> Tensor:
        return torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=device), diagonal=1)

    def forward(self, prefix_emb: Tensor, token_ids: Tensor) -> Tensor:
        """Compute next-token logits [B, L, vocab_size] given [B, embed_dim] and [B, L] tokens.

        Position 0 is the projected prefix token, followed by ``token_ids[:, :-1]`` during
        teacher-forced training (so logits at index ``t`` predict ``token_ids[:, t]``).
        """
        B, L = token_ids.shape
        if L > self.max_seq_len:
            raise ValueError(f"Sequence length {L} exceeds max_seq_len={self.max_seq_len}")

        prefix = self.prefix_proj(F.normalize(prefix_emb.float(), dim=-1)).unsqueeze(1)  # [B, 1, d]
        tok = self.token_emb(token_ids)  # [B, L, d]
        x = torch.cat([prefix, tok], dim=1)  # [B, L+1, d]

        pos = torch.arange(L + 1, device=token_ids.device).unsqueeze(0)
        x = x + self.pos_emb(pos)
        mask = self._causal_mask(L + 1, token_ids.device)
        h = self.ln_f(self.transformer(x, mask=mask))
        # Logits aligned to predict token_ids[:, 0..L-1] from positions [0..L-1]
        return self.lm_head(h[:, :-1, :])

    def compute_loss(self, text_embs: Tensor, token_ids: Tensor) -> Tensor:
        """Cross-entropy loss predicting caption tokens from their own text embeddings."""
        logits = self.forward(text_embs, token_ids)  # [B, L, V]
        return F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            token_ids.reshape(-1),
            ignore_index=self.pad_token_id,
        )

    @torch.no_grad()
    def generate_ids(
        self,
        query_embs: Tensor,
        memory_bank: Optional[Tensor] = None,
        *,
        tau: float = 0.01,
        max_new_tokens: int = 30,
    ) -> Tensor:
        """Greedy-decode token IDs [B, <=max_new_tokens] from cross-modal embeddings."""
        self.eval()
        device = next(self.parameters()).device
        q = query_embs.to(device)
        if q.ndim == 1:
            q = q.unsqueeze(0)
        if memory_bank is not None:
            q = project_to_memory_bank(q, memory_bank.to(device), tau=tau)
        else:
            q = F.normalize(q.float(), dim=-1)

        B = q.shape[0]
        generated = torch.full((B, 1), self.bos_token_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        max_steps = min(max_new_tokens, self.max_seq_len - 1)
        for _ in range(max_steps):
            # Build [prefix, generated] and read last-position logits
            prefix = self.prefix_proj(q).unsqueeze(1)
            tok = self.token_emb(generated)
            x = torch.cat([prefix, tok], dim=1)
            pos = torch.arange(x.shape[1], device=device).unsqueeze(0)
            x = x + self.pos_emb(pos)
            mask = self._causal_mask(x.shape[1], device)
            h = self.ln_f(self.transformer(x, mask=mask))
            next_tok = self.lm_head(h[:, -1, :]).argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, self.pad_token_id), next_tok)
            generated = torch.cat([generated, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == self.eos_token_id)
            if finished.all():
                break
        return generated


def train_decap(
    text_embs: Tensor,
    token_ids: Tensor,
    *,
    vocab_size: int,
    pad_token_id: int = 0,
    bos_token_id: int = 1,
    eos_token_id: int = 2,
    d_model: int = 512,
    nhead: int = 8,
    num_layers: int = 4,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 3e-4,
    device: str = "cpu",
    seed: int = 0,
    show_progress: bool = True,
) -> Tuple[DeCapDecoder, Dict[str, float]]:
    """Train a lightweight DeCapDecoder strictly on text embeddings and tokenized captions."""
    torch.manual_seed(seed)
    model = DeCapDecoder(
        vocab_size=vocab_size,
        embed_dim=text_embs.shape[-1],
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        max_seq_len=max(64, int(token_ids.shape[1])),
        pad_token_id=pad_token_id,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
    ).to(device)

    loader = DataLoader(
        TensorDataset(text_embs.float(), token_ids.long()),
        batch_size=min(batch_size, text_embs.shape[0]),
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    last_loss = 0.0

    epoch_bar = tqdm(range(1, epochs + 1), desc="Training DeCap", unit="epoch", disable=not show_progress)
    for epoch in epoch_bar:
        model.train()
        running = 0.0
        batch_bar = tqdm(
            loader,
            desc=f"Epoch {epoch}/{epochs}",
            leave=False,
            unit="batch",
            disable=not show_progress,
        )
        for emb_b, tok_b in batch_bar:
            emb_b, tok_b = emb_b.to(device), tok_b.to(device)
            optimizer.zero_grad()
            loss = model.compute_loss(emb_b, tok_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_val = float(loss.item())
            running += loss_val * emb_b.shape[0]
            batch_bar.set_postfix(loss=f"{loss_val:.4f}")
        last_loss = running / max(1, text_embs.shape[0])
        epoch_bar.set_postfix(train_loss=f"{last_loss:.4f}")

    model.eval()
    return model, {"train_loss": last_loss}


def save_decap(model: DeCapDecoder, path: str | Path, tokenizer_name: str = "gpt2") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": {
                "vocab_size": model.vocab_size,
                "embed_dim": model.embed_dim,
                "d_model": model.d_model,
                "nhead": model.nhead,
                "num_layers": model.num_layers,
                "dim_feedforward": model.dim_feedforward,
                "max_seq_len": model.max_seq_len,
                "pad_token_id": model.pad_token_id,
                "bos_token_id": model.bos_token_id,
                "eos_token_id": model.eos_token_id,
            },
            "tokenizer_name": tokenizer_name,
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_decap(path: str | Path, device: str | torch.device = "cpu") -> Tuple[DeCapDecoder, str]:
    ckpt = torch.load(path, map_location=device)
    model = DeCapDecoder(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("tokenizer_name", "gpt2")

def _load_tokenizer(tokenizer_name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    special_to_add = {}
    if tok.pad_token is None or tok.pad_token_id == tok.eos_token_id:
        special_to_add["pad_token"] = "[PAD]"
    if tok.bos_token is None or tok.bos_token_id == tok.eos_token_id:
        special_to_add["bos_token"] = "[BOS]"
    if special_to_add:
        tok.add_special_tokens(special_to_add)
    return tok


def _tokenize_captions(captions: Sequence[str], tokenizer_name: str, max_len: int = 40):
    tok = _load_tokenizer(tokenizer_name)
    bos = tok.bos_token_id
    eos = tok.eos_token_id

    rows = []
    for cap in captions:
        ids = [bos] + tok.encode(cap, add_special_tokens=False, truncation=True, max_length=max_len - 2) + [eos]
        ids = ids + [tok.pad_token_id] * (max_len - len(ids))
        rows.append(ids[:max_len])
    return torch.tensor(rows, dtype=torch.long), tok


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or run unified DeCap captioning.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train", help="Train DeCap decoder strictly on text embeddings + captions.")
    p_tr.add_argument("--text_embs", required=True, help="Precomputed text embeddings .npy [N, 1024]")
    p_tr.add_argument("--captions_json", required=True, help="JSON list of N caption strings")
    p_tr.add_argument("--out", required=True, help="Output DeCap checkpoint .pt")
    p_tr.add_argument("--tokenizer", default="gpt2")
    p_tr.add_argument("--epochs", type=int, default=10)
    p_tr.add_argument("--batch_size", type=int, default=128)
    p_tr.add_argument("--lr", type=float, default=3e-4)

    p_inf = sub.add_parser("infer", help="Decode cross-modal embeddings via support memory bank.")
    p_inf.add_argument("--ckpt", required=True, help="Trained DeCap checkpoint .pt")
    p_inf.add_argument("--embeddings", required=True, help="Query embeddings .npy [N, 1024]")
    p_inf.add_argument("--memory_bank", required=True, help="Support memory bank .npy [M, 1024]")
    p_inf.add_argument("--out_json", required=True, help="Output captions JSON path")
    p_inf.add_argument("--tau", type=float, default=0.01)
    p_inf.add_argument("--max_new_tokens", type=int, default=30)

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.cmd == "train":
        with open(args.captions_json) as f:
            captions = json.load(f)
        token_ids, tok = _tokenize_captions(captions, args.tokenizer)
        text_embs = torch.from_numpy(np.load(args.text_embs))
        model, stats = train_decap(
            text_embs,
            token_ids,
            vocab_size=len(tok),
            pad_token_id=tok.pad_token_id,
            bos_token_id=tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
        )
        save_decap(model, args.out, tokenizer_name=args.tokenizer)
        print(f"Saved DeCap checkpoint to {args.out} | stats={stats}")
    else:
        model, tok_name = load_decap(args.ckpt, device=device)
        tok = _load_tokenizer(tok_name)
        embs = torch.from_numpy(np.load(args.embeddings)).float()
        mem = torch.from_numpy(np.load(args.memory_bank)).float()
        ids = model.generate_ids(embs, memory_bank=mem, tau=args.tau, max_new_tokens=args.max_new_tokens)
        decoded = [tok.decode(row.tolist(), skip_special_tokens=True).strip() for row in ids]
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump([{"index": i, "caption": c} for i, c in enumerate(decoded)], f, indent=2)
        print(f"Saved {len(decoded)} DeCap captions to {out_path}")


if __name__ == "__main__":
    main()
