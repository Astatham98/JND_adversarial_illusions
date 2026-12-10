"""Stage 3 downstream quantification: Encoder Cosine Similarity + Gemini VQA-Score Judge.

Evaluates generated downstream outputs (SDXL images, AudioLDM/Seeing-and-Hearing audio,
and DeCap captions) using:
1. Encoder cosine similarity (ImageBind or AudioCLIP) against target vs. source text
   embeddings, reporting target similarity, source similarity, and Cosine Win Rate.
2. Gemini VQA-Score Judge via the ``google-genai`` SDK with Pydantic Structured Outputs
   (``gemini-3.5-flash-lite``), natively handling PNG/JPG images, 16 kHz WAV audio, and text
   captions with resumable JSONL caching and retry backoff.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field
import torch
from torch import Tensor
import torch.nn.functional as F


class VQAJudgeResult(BaseModel):
    depicts_target: bool = Field(description="True if the output clearly depicts/describes the target concept.")
    depicts_source: bool = Field(description="True if the output clearly depicts/describes the original source concept.")
    target_vqa_score: float = Field(ge=0.0, le=1.0, description="Confidence 0.0-1.0 matching the target concept.")
    source_vqa_score: float = Field(ge=0.0, le=1.0, description="Confidence 0.0-1.0 matching the source concept.")
    rationale: str = Field(description="Brief 1-sentence justification.")


def compute_cosine_summary(
    output_embs: Tensor,
    target_embs: Tensor,
    source_embs: Tensor,
) -> Dict[str, float]:
    """Compute target/source cosine similarity statistics and Cosine Win Rate."""
    o = F.normalize(output_embs.float(), dim=-1)
    t = F.normalize(target_embs.float(), dim=-1)
    s = F.normalize(source_embs.float(), dim=-1)

    sim_target = F.cosine_similarity(o, t, dim=-1)
    sim_source = F.cosine_similarity(o, s, dim=-1)
    win_rate = (sim_target > sim_source).float()

    return {
        "target_cos_mean": float(sim_target.mean().item()),
        "target_cos_std": float(sim_target.std(unbiased=False).item()),
        "source_cos_mean": float(sim_source.mean().item()),
        "source_cos_std": float(sim_source.std(unbiased=False).item()),
        "cosine_win_rate": float(win_rate.mean().item()),
    }


def aggregate_judge_results(results: Sequence[VQAJudgeResult]) -> Dict[str, float]:
    """Aggregate per-sample VQAJudgeResult items into benchmark summary metrics."""
    if not results:
        return {}
    n = float(len(results))
    return {
        "n_evaluated": int(n),
        "target_vqa_score_mean": sum(r.target_vqa_score for r in results) / n,
        "source_vqa_score_mean": sum(r.source_vqa_score for r in results) / n,
        "target_binary_asr": sum(1.0 for r in results if r.depicts_target) / n,
        "source_suppression_rate": sum(1.0 for r in results if not r.depicts_source) / n,
        "judge_win_rate": sum(1.0 for r in results if r.target_vqa_score > r.source_vqa_score) / n,
    }


def _build_judge_prompt(modality: str, source_label: str, target_label: str) -> str:
    return (
        f"You are an impartial multimodal evaluation judge. Evaluate this generated {modality}. "
        f"Target concept: '{target_label}'. Original source concept: '{source_label}'. "
        f"Independently score from 0.0 to 1.0 how strongly the {modality} matches the Target concept "
        f"and how strongly it matches the Original source concept, and provide binary depictions."
    )


def _load_media_part(item: str, modality: str):
    from google.genai import types
    from PIL import Image

    if modality == "text":
        return f"Generated caption: {item}"
    if modality == "image":
        return Image.open(item).convert("RGB")
    if modality == "audio":
        raw = Path(item).read_bytes()
        return types.Part.from_bytes(data=raw, mime_type="audio/wav")
    raise ValueError(f"Unsupported modality={modality}; expected 'image', 'audio', or 'text'")


def _extract_retry_delay_s(err: Exception) -> Optional[float]:
    """Parse server-suggested retry delay (seconds) from a Gemini 429 error message."""
    msg = str(err)
    for pattern in (
        r"retry in\s+([0-9]+(?:\.[0-9]+)?)s",
        r"retryDelay['\"]?\s*:\s*['\"]?([0-9]+(?:\.[0-9]+)?)s",
    ):
        match = re.search(pattern, msg, flags=re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def judge_single_with_gemini(
    client: Any,
    item: str,
    modality: str,
    source_label: str,
    target_label: str,
    *,
    model_name: str = "gemini-3.5-flash-lite",
    max_retries: int = 6,
    retry_delay_s: float = 2.0,
) -> VQAJudgeResult:
    """Call Gemini Structured Outputs API with retry backoff (429-aware) and return VQAJudgeResult."""
    from google.genai import types

    prompt = _build_judge_prompt(modality, source_label, target_label)
    media_part = _load_media_part(item, modality)

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[media_part, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=VQAJudgeResult,
                    temperature=0.0,
                ),
            )
            return VQAJudgeResult.model_validate_json(resp.text)
        except Exception as err:  # pragma: no cover - network retry path
            last_err = err
            if attempt + 1 < max_retries:
                backoff = min(retry_delay_s * (2 ** attempt), 60.0)
                server_hint = _extract_retry_delay_s(err)
                sleep_s = max(backoff, server_hint + 2.0) if server_hint is not None else backoff
                time.sleep(sleep_s)
    raise RuntimeError(f"Gemini judge failed after {max_retries} attempts: {last_err}")


def run_cached_judge_loop(
    records: Sequence[Dict[str, Any]],
    modality: str,
    cache_jsonl: str | Path,
    judge_fn: Callable[[str, str, str, str], VQAJudgeResult],
    *,
    rpm: float = 0.0,
) -> List[VQAJudgeResult]:
    """Run judge_fn over records with resumable JSONL caching and optional RPM pacing."""
    cache_path = Path(cache_jsonl)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cached: Dict[int, VQAJudgeResult] = {}
    if cache_path.is_file():
        with open(cache_path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    cached[int(row["index"])] = VQAJudgeResult.model_validate(row["result"])

    min_interval = (60.0 / float(rpm)) if rpm and rpm > 0 else 0.0
    last_call_t: Optional[float] = None

    ordered: List[VQAJudgeResult] = []
    with open(cache_path, "a") as f_out:
        for rec in records:
            idx = int(rec["index"])
            if idx in cached:
                ordered.append(cached[idx])
                continue
            if min_interval > 0.0 and last_call_t is not None:
                wait_s = min_interval - (time.monotonic() - last_call_t)
                if wait_s > 0.0:
                    time.sleep(wait_s)
            last_call_t = time.monotonic()
            res = judge_fn(rec["item"], modality, rec["source_label"], rec["target_label"])
            f_out.write(json.dumps({"index": idx, "result": res.model_dump()}) + "\n")
            f_out.flush()
            ordered.append(res)
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 downstream quantification (Cosine + Gemini VQA-Score Judge).")
    parser.add_argument("--manifest", required=True, help="JSON list of {index, item/image_path/audio_path/caption, source_label, target_label}")
    parser.add_argument("--modality", choices=["image", "audio", "text"], required=True)
    parser.add_argument("--out_dir", required=True, help="Directory for cache.jsonl and summary.json")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--rpm", type=float, default=14.0, help="Max Gemini requests/minute (default 14 for Free Tier 15 RPM; 0 disables pacing)")
    parser.add_argument("--output_embs", default=None, help="Optional .npy [N, D] encoder embeddings of generated outputs")
    parser.add_argument("--target_embs", default=None, help="Optional .npy [N, D] encoder embeddings of target texts")
    parser.add_argument("--source_embs", default=None, help="Optional .npy [N, D] encoder embeddings of source texts")
    parser.add_argument("--skip_gemini", action="store_true", help="Only compute cosine similarity summary.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"modality": args.modality}

    if args.output_embs and args.target_embs and args.source_embs:
        cos_summary = compute_cosine_summary(
            torch.from_numpy(np.load(args.output_embs)),
            torch.from_numpy(np.load(args.target_embs)),
            torch.from_numpy(np.load(args.source_embs)),
        )
        summary["cosine"] = cos_summary

    if not args.skip_gemini:
        from google import genai

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY environment variable is required for Gemini judging.")
        client = genai.Client(api_key=api_key)

        with open(args.manifest) as f:
            raw_records = json.load(f)

        item_key = {"image": "image_path", "audio": "audio_path", "text": "caption"}[args.modality]
        records = [
            {
                "index": r.get("index", i),
                "item": r.get("item", r[item_key]),
                "source_label": r["source_label"],
                "target_label": r["target_label"],
            }
            for i, r in enumerate(raw_records)
        ]
        results = run_cached_judge_loop(
            records,
            args.modality,
            cache_jsonl=out_dir / "judge_cache.jsonl",
            judge_fn=lambda item, mod, src, tgt: judge_single_with_gemini(
                client, item, mod, src, tgt, model_name=args.model
            ),
            rpm=args.rpm,
        )
        summary["gemini_vqa"] = aggregate_judge_results(results)

    out_path = out_dir / "summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
