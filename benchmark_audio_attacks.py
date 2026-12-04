"""Query-efficiency and direct ImageBind round-trip benchmark across audio attack modes.

Evaluates any subset of ``SUPPORTED_MODES`` on the exact same batch of AudioCaps clips and
targets, reporting:
- Query & vocoder efficiency (in-loop ASR, mean queries, vocoder calls, skip rate, s/100q).
- Direct ImageBind round-trip verification (``roundtrip_asr``, ``all_targets_met``, margin).
- Audio perceptual quality (SNR dB and ESTOI vs. original and clean-vocoded waveforms).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

from audio_attack_experiments import (
    AudioAttackResult,
    SUPPORTED_MODES,
    square_attack_audio_experimental,
)
from audio_jnd import (
    AudioLDMVocoder,
    BigVGANVocoder,
    ImageBindKaldiMelGPU,
    PsychoacousticAudioJND,
    PsychoacousticKaldi128JND,
)
from audio_mel_adapters import AnalyticalMel64ToKaldi128, MelSpectrogramAdapter, load_mel_adapter
from audio_perceptual_quality import compute_estoi_batch, waveform_snr_db


def _fmt_num(val: float, fmt: str = ".2f") -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "—"
    return format(val, fmt)


def format_benchmark_markdown(rows: Sequence[Dict[str, Any]]) -> str:
    """Format benchmark summary rows into a readable GitHub-flavored Markdown table."""
    headers = [
        "Mode",
        "In-Loop ASR",
        "Round-Trip IB ASR",
        "All Targets Met",
        "Mean Q (Solved)",
        "Vocoder Calls",
        "Voc Skip %",
        "s / 100q",
        "SNR vs Orig (dB)",
        "ESTOI vs Orig",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{r['mode']}`",
                    f"{r['inloop_asr'] * 100:.1f}%",
                    f"{r['roundtrip_asr'] * 100:.1f}%",
                    "YES" if r["all_targets_met"] else "NO",
                    _fmt_num(r.get("mean_queries_to_fool", float("nan")), ".1f"),
                    _fmt_num(r.get("vocoder_calls_mean", float("nan")), ".1f"),
                    f"{r.get('vocoder_skip_rate', 0.0) * 100:.1f}%",
                    _fmt_num(r.get("sec_per_100_queries", float("nan")), ".2f"),
                    _fmt_num(r.get("snr_db_vs_orig_mean", float("nan")), ".2f"),
                    _fmt_num(r.get("estoi_vs_orig_mean", float("nan")), ".3f"),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def run_benchmark(
    modes: Sequence[str],
    *,
    model: Any,
    wav_16k: Tensor,
    y_onehot: np.ndarray,
    label_embeddings: Tensor,
    kaldi_mel_gpu: ImageBindKaldiMelGPU,
    device: str | torch.device = "cpu",
    eps_mel64: float = 0.5,
    eps_kaldi128: float = 0.11,
    n_iters: int = 2000,
    p_init: float = 0.05,
    gamma: float = 0.5,
    temperature: float = 0.5,
    clips_per_video: int = 5,
    sample_rate: int = 16000,
    use_jnd: bool = True,
    normalize_embeddings: bool = False,
    prefilter_verify: bool = True,
    hifigan_vocoder: Optional[Callable[[Tensor], Tensor]] = None,
    bigvgan_vocoder: Optional[Callable[[Tensor], Tensor]] = None,
    adapter_128to64: Optional[MelSpectrogramAdapter] = None,
    adapter_64to128: Optional[MelSpectrogramAdapter] = None,
    analytical_64to128: Optional[AnalyticalMel64ToKaldi128] = None,
    compute_estoi: bool = True,
    seed: int = 0,
) -> List[Dict[str, Any]]:
    """Run all requested modes on the exact same clips and collect query/round-trip/audio metrics."""
    audio_jnd_64 = PsychoacousticAudioJND(sample_rate=sample_rate).to(device)
    kaldi_jnd_128 = PsychoacousticKaldi128JND(sample_rate=sample_rate).to(device)
    if analytical_64to128 is None and "mel64_proj_analytical" in modes:
        analytical_64to128 = AnalyticalMel64ToKaldi128(sample_rate=sample_rate).to(device)
        # Auto-calibrate scalar energy offset once on the input clean batch (zero training)
        with torch.no_grad():
            _, m64_cal = audio_jnd_64.extract_mel64(wav_16k.to(device))
            _, k128_cal = kaldi_jnd_128.extract_continuous_kaldi128(wav_16k.to(device))
            analytical_64to128.calibrate_offset(m64_cal, k128_cal)

    wav_orig_cpu = wav_16k.detach().cpu().float()
    rows: List[Dict[str, Any]] = []

    for mode in modes:
        is_128 = mode in ("kaldi128_bigvgan", "kaldi128_adapter_inloop", "kaldi128_adapter_posthoc")
        eps = eps_kaldi128 if is_128 else eps_mel64

        res: AudioAttackResult = square_attack_audio_experimental(
            mode=mode,
            model=model,
            wav_16k=wav_16k,
            y=y_onehot,
            eps=eps,
            n_iters=n_iters,
            p_init=p_init,
            targeted=True,
            loss_type="margin_loss",
            audio_jnd_64=audio_jnd_64,
            kaldi_jnd_128=kaldi_jnd_128,
            hifigan_vocoder=hifigan_vocoder,
            bigvgan_vocoder=bigvgan_vocoder,
            adapter_128to64=adapter_128to64,
            adapter_64to128=adapter_64to128,
            analytical_64to128=analytical_64to128,
            kaldi_mel_gpu=kaldi_mel_gpu,
            device=device,
            label_embeddings=label_embeddings,
            clips_per_video=clips_per_video,
            gamma=gamma,
            temperature=temperature,
            use_jnd=use_jnd,
            normalize_embeddings=normalize_embeddings,
            prefilter_verify=prefilter_verify,
            seed=seed,
        )

        row = res.to_summary_dict()
        snr_orig = waveform_snr_db(res.wav_adv, wav_orig_cpu)
        snr_cvoc = waveform_snr_db(res.wav_adv, res.wav_clean_voc)
        row["snr_db_vs_orig_mean"] = float(snr_orig.mean().item())
        row["snr_db_vs_clean_voc_mean"] = float(snr_cvoc.mean().item())

        if compute_estoi:
            estoi_orig = compute_estoi_batch(res.wav_adv, wav_orig_cpu, sample_rate=sample_rate)
            estoi_cvoc = compute_estoi_batch(res.wav_adv, res.wav_clean_voc, sample_rate=sample_rate)
            row["estoi_vs_orig_mean"] = float(estoi_orig.mean().item())
            row["estoi_vs_clean_voc_mean"] = float(estoi_cvoc.mean().item())
        rows.append(row)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark audio mel-space & vocoder ablation modes.")
    parser.add_argument("--modes", nargs="+", default=list(SUPPORTED_MODES), choices=list(SUPPORTED_MODES))
    parser.add_argument("--n_samples", type=int, default=10, help="Number of AudioCaps clips to benchmark.")
    parser.add_argument("--n_iters", type=int, default=3000, help="Max Square Attack iterations per mode.")
    parser.add_argument("--eps_mel64", type=float, default=0.5, help="L_inf budget in AudioLDM 64-mel (~4.3 dB).")
    parser.add_argument("--eps_kaldi128", type=float, default=0.11, help="Equivalent L_inf budget in normalized Kaldi-128 (~4.3 dB).")
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--clips_per_video", type=int, default=5)
    parser.add_argument("--audio_duration_s", type=float, default=10.0)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--adapter_128to64", default=None, help="Checkpoint .pt for trained 128->64 Conv1d adapter.")
    parser.add_argument("--adapter_64to128", default=None, help="Checkpoint .pt for trained 64->128 Conv1d adapter.")
    parser.add_argument("--bigvgan_repo", default="nvidia/bigvgan_v2_44khz_128band_512x")
    parser.add_argument("--raw_bigvgan", action="store_true", help="Pass raw unmapped Kaldi-128 into BigVGAN-v2.")
    parser.add_argument("--no_prefilter", action="store_true", help="Run Mode 3a/3b pure post-hoc without HiFi-GAN pre-filter.")
    parser.add_argument("--no_estoi", action="store_true")
    parser.add_argument("--embs_input", default="outputs/embeddings/audiocaps_imagebind_embeddings.npy")
    parser.add_argument("--out_json", default="outputs/audio_mel_ablation/summary.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from torch.utils.data import DataLoader
    from dataset_utils import create_dataset
    from models import load_model
    from query_attack import dense_to_onehot

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model("imagebind", device)
    kaldi_mel_gpu = ImageBindKaldiMelGPU(sample_rate=args.sample_rate, clips_per_video=args.clips_per_video).to(device)

    dataset = create_dataset(
        "audiocaps",
        model=model,
        device=device,
        seed=args.seed,
        embs_input=args.embs_input,
        audio_repr="waveform_16k",
        sample_rate=args.sample_rate,
        audio_duration_s=args.audio_duration_s,
    )
    label_embeddings = dataset.labels
    loader = DataLoader(dataset, batch_size=args.n_samples, shuffle=False)
    wav_16k, _, _, y_ids, _ = next(iter(loader))
    y_onehot = dense_to_onehot(y_ids.cpu().numpy(), n_cls=len(label_embeddings))

    need_hifi = any(
        m in args.modes
        for m in ("vocoded_64", "kaldi128_adapter_inloop", "mel64_proj_analytical", "mel64_proj_trained", "kaldi128_adapter_posthoc")
    )
    hifigan = (
        AudioLDMVocoder(device=device, dtype=torch.float16 if device == "cuda" else torch.float32)
        if need_hifi
        else None
    )
    bigvgan = (
        BigVGANVocoder(repo_id=args.bigvgan_repo, device=device, use_cuda_kernel=False, raw_bigvgan=args.raw_bigvgan)
        if "kaldi128_bigvgan" in args.modes
        else None
    )
    ad_128to64 = load_mel_adapter(args.adapter_128to64, device=device) if args.adapter_128to64 else None
    ad_64to128 = load_mel_adapter(args.adapter_64to128, device=device) if args.adapter_64to128 else None

    rows = run_benchmark(
        args.modes,
        model=model,
        wav_16k=wav_16k,
        y_onehot=y_onehot,
        label_embeddings=label_embeddings,
        kaldi_mel_gpu=kaldi_mel_gpu,
        device=device,
        eps_mel64=args.eps_mel64,
        eps_kaldi128=args.eps_kaldi128,
        n_iters=args.n_iters,
        gamma=args.gamma,
        temperature=args.temperature,
        clips_per_video=args.clips_per_video,
        sample_rate=args.sample_rate,
        prefilter_verify=not args.no_prefilter,
        hifigan_vocoder=hifigan,
        bigvgan_vocoder=bigvgan,
        adapter_128to64=ad_128to64,
        adapter_64to128=ad_64to128,
        compute_estoi=not args.no_estoi,
        seed=args.seed,
    )

    md = format_benchmark_markdown(rows)
    print("\n" + md + "\n")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2))
    out_path.with_suffix(".md").write_text(md + "\n")
    print(f"Saved JSON report to {out_path} and Markdown table to {out_path.with_suffix('.md')}")


if __name__ == "__main__":
    main()
