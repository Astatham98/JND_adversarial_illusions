"""Profile speedup, VRAM savings, and numerical equivalence for vocoded audio ImageBind attacks.

Compares the baseline full-clip pipeline against:
1. SDPA attention for ImageBind's ``add_bias_kv=True`` audio transformer, and
2. Local/delta HiFi-GAN vocoding + per-clip ImageBind embedding caching.

Usage (on Colab T4 / L4 or local GPU):
    python tests/profile_audio_vocoded_speedup.py --batch_size 50 --iters 20
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audio_jnd import AudioLDMVocoder, ImageBindKaldiMelGPU, PsychoacousticAudioJND
from imagebind.models.transformer import MultiheadAttention
from models import forward_model, load_model, optimize_model_for_attack
from query_attack import dense_to_onehot, square_attack_audio_vocoded
from utils import resolve_amp


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _set_imagebind_sdpa(model: torch.nn.Module, enabled: bool) -> int:
    count = 0
    for mod in model.modules():
        if isinstance(mod, MultiheadAttention):
            mod.use_sdpa = enabled
            count += 1
    return count


def _make_synthetic_waveforms(batch_size: int, sample_rate: int, duration_s: float, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    n_samples = int(round(sample_rate * duration_s))
    t = torch.linspace(0.0, duration_s, n_samples, dtype=torch.float32)
    wavs = []
    for _ in range(batch_size):
        f1 = float(torch.empty(1).uniform_(220.0, 1200.0, generator=gen))
        f2 = float(torch.empty(1).uniform_(1200.0, 3500.0, generator=gen))
        env = 0.5 + 0.5 * torch.sin(2.0 * np.pi * 0.4 * t)
        sig = 0.25 * env * (torch.sin(2.0 * np.pi * f1 * t) + 0.5 * torch.sin(2.0 * np.pi * f2 * t))
        sig = sig + 0.03 * torch.randn(n_samples, generator=gen)
        wavs.append(sig.clamp(-1.0, 1.0))
    return torch.stack(wavs, dim=0)


def _check_component_equivalence(
    *,
    model,
    vocoder: AudioLDMVocoder,
    audio_jnd: PsychoacousticAudioJND,
    preprocessor: ImageBindKaldiMelGPU,
    wav_16k: torch.Tensor,
    device: str,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    patch_width: int = 16,
) -> dict:
    print("\n=== 1. Component-Level Numerical Equivalence ===")
    wav_gpu = wav_16k.to(device)
    B = wav_gpu.shape[0]
    with torch.inference_mode():
        mel_clean, _ = audio_jnd(wav_gpu)  # [B, 1, 64, T]
        T = mel_clean.shape[-1]
        wav_base = vocoder(mel_clean)

        # Mutate a patch per item, explicitly testing left edge (0), right edge (T-s), and interior
        mel_cand = mel_clean.clone()
        t0s = []
        for i in range(B):
            if i == 0:
                t0 = 0
            elif i == 1:
                t0 = T - patch_width
            elif i == 2:
                # Straddle the 2s clip boundary (frame 200)
                t0 = max(0, min(T - patch_width, 200 - patch_width // 2))
            else:
                t0 = int((i * 137) % (T - patch_width + 1))
            f0 = int((i * 19) % (mel_clean.shape[2] - patch_width + 1))
            mel_cand[i, :, f0 : f0 + patch_width, t0 : t0 + patch_width] += 0.35
            t0s.append(t0)

        # (a) Delta vocoding vs full vocoding
        wav_full = vocoder(mel_cand)
        wav_delta, wav_starts, wav_ends = vocoder.vocode_delta(mel_cand, wav_base, t0s, patch_width)
        wav_max_diff = float((wav_full - wav_delta).abs().max())
        wav_mean_diff = float((wav_full - wav_delta).abs().mean())

        # (b) SDPA vs original nn.MultiheadAttention on ImageBind Audio
        fbanks_full = preprocessor(wav_full)  # [B, S, 1, 128, 204]
        _set_imagebind_sdpa(model, False)
        emb_ref_no_sdpa = forward_model(
            model, fbanks_full, "audio", normalize=False, amp_enabled=amp_enabled, amp_dtype=amp_dtype
        ).float()
        _set_imagebind_sdpa(model, True)
        emb_sdpa = forward_model(
            model, fbanks_full, "audio", normalize=False, amp_enabled=amp_enabled, amp_dtype=amp_dtype
        ).float()
        sdpa_max_diff = float((emb_ref_no_sdpa - emb_sdpa).abs().max())
        sdpa_min_cos = float(F.cosine_similarity(emb_ref_no_sdpa, emb_sdpa, dim=-1).min())

        # (c) Selective per-clip caching + delta vocoding vs full-clip SDPA forward
        fbanks_base = preprocessor(wav_base)  # [B, S, 1, 128, 204]
        B_sub, S = fbanks_base.shape[:2]
        clip_embeds_base = forward_model(
            model,
            fbanks_base.reshape(B_sub * S, *fbanks_base.shape[2:]),
            "audio",
            normalize=False,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        ).reshape(B_sub, S, -1)

        dirty_mask = preprocessor.dirty_clips_mask(wav_delta.shape[-1], wav_starts, wav_ends)
        dirty_ex_idx, dirty_clip_idx = dirty_mask.nonzero(as_tuple=True)
        dirty_fbanks = preprocessor.encode_selected_clips(wav_delta, dirty_ex_idx, dirty_clip_idx)
        dirty_embeds = forward_model(
            model, dirty_fbanks, "audio", normalize=False, amp_enabled=amp_enabled, amp_dtype=amp_dtype
        )
        clip_embeds_cached = clip_embeds_base.clone()
        clip_embeds_cached[dirty_ex_idx, dirty_clip_idx] = dirty_embeds.to(dtype=clip_embeds_cached.dtype)
        emb_cached = clip_embeds_cached.mean(dim=1).float()

        emb_max_diff = float((emb_ref_no_sdpa - emb_cached).abs().max())
        emb_min_cos = float(F.cosine_similarity(emb_ref_no_sdpa, emb_cached, dim=-1).min())
        avg_dirty_clips = float(dirty_mask.float().sum(dim=1).mean())

    print(f"  Vocoder receptive_field_frames = {vocoder.receptive_field_frames}, hop_length = {vocoder.hop_length}")
    print(f"  Delta vocoding vs full:  max_abs_diff={wav_max_diff:.6e}, mean_abs_diff={wav_mean_diff:.6e}")
    print(f"  SDPA vs original MHA:    max_abs_diff={sdpa_max_diff:.6e}, min_cos_sim={sdpa_min_cos:.6f}")
    print(
        f"  Combined (Delta+Cache+SDPA) vs full Baseline: "
        f"max_abs_diff={emb_max_diff:.6e}, min_cos_sim={emb_min_cos:.6f}, "
        f"avg_dirty_clips={avg_dirty_clips:.2f}/{S}"
    )

    return {
        "wav_max_diff": wav_max_diff,
        "sdpa_max_diff": sdpa_max_diff,
        "sdpa_min_cos": sdpa_min_cos,
        "emb_max_diff": emb_max_diff,
        "emb_min_cos": emb_min_cos,
        "avg_dirty_clips": avg_dirty_clips,
    }


def _benchmark_attack_mode(
    name: str,
    *,
    model,
    vocoder: AudioLDMVocoder,
    audio_jnd: PsychoacousticAudioJND,
    preprocessor: ImageBindKaldiMelGPU,
    wav_16k: torch.Tensor,
    y_onehot: np.ndarray,
    labels: torch.Tensor,
    device: str,
    n_iters: int,
    seed: int,
    use_sdpa: bool,
    use_delta_vocoding: bool,
    use_clip_cache: bool,
) -> dict:
    _set_imagebind_sdpa(model, use_sdpa)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    with tempfile.TemporaryDirectory() as tmpdir:
        metrics_path = str(Path(tmpdir) / "metrics.npy")
        torch.manual_seed(seed)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        _sync(device)
        t0 = time.perf_counter()
        n_q, mel_clean, mel_best, wav_clean_voc, wav_adv, final_embeds = square_attack_audio_vocoded(
            model,
            wav_16k,
            y_onehot,
            eps=0.5,
            n_iters=n_iters + 1,  # loop runs range(0, n_iters - 1), so n_iters + 1 -> n_iters steps
            p_init=0.01,
            metrics_path=metrics_path,
            targeted=True,
            loss_type="cross_entropy",
            audio_jnd=audio_jnd,
            vocoder=vocoder,
            audio_preprocessor=preprocessor,
            device=device,
            label_embeddings=labels,
            gamma=0.5,
            temperature=0.5,
            use_jnd=True,
            full_flag=True,
            normalize_embeddings=False,
            checkpoint_path=None,
            checkpoint_every=0,
            use_amp=True,
            metrics_save_every=0,
            use_delta_vocoding=use_delta_vocoding,
            use_clip_cache=use_clip_cache,
        )
        _sync(device)
        elapsed_s = time.perf_counter() - t0

    peak_alloc_gb = (
        torch.cuda.max_memory_allocated() / (1024**3)
        if device.startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )
    peak_res_gb = (
        torch.cuda.max_memory_reserved() / (1024**3)
        if device.startswith("cuda") and torch.cuda.is_available()
        else 0.0
    )

    return {
        "name": name,
        "elapsed_s": elapsed_s,
        "ms_per_iter": 1000.0 * elapsed_s / max(1, n_iters),
        "iters_per_sec": n_iters / max(1e-9, elapsed_s),
        "peak_alloc_gb": peak_alloc_gb,
        "peak_res_gb": peak_res_gb,
        "n_q": n_q,
        "mel_best": mel_best.detach().cpu(),
        "wav_adv": wav_adv.detach().cpu(),
        "final_embeds": final_embeds.detach().float().cpu(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile vocoded ImageBind audio attack speedup & equivalence.")
    parser.add_argument("--batch_size", type=int, default=50, help="Batch size (default: 50).")
    parser.add_argument("--iters", type=int, default=20, help="Measured Square Attack iterations (default: 20).")
    parser.add_argument("--clips_per_video", type=int, default=5, help="ImageBind clips per audio (default: 5).")
    parser.add_argument("--duration_s", type=float, default=10.0, help="Audio duration in seconds (default: 10.0).")
    parser.add_argument("--sample_rate", type=int, default=16000, help="Sample rate in Hz (default: 16000).")
    parser.add_argument("--n_classes", type=int, default=500, help="Number of mock target text classes (default: 500).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip_sdpa_only", action="store_true", help="Skip the intermediate SDPA-only row.")
    args = parser.parse_args()

    device = args.device
    gpu_name = torch.cuda.get_device_name(device) if device.startswith("cuda") and torch.cuda.is_available() else "CPU"
    amp_enabled, amp_dtype = resolve_amp(device, True)
    print(f"Device: {device} ({gpu_name}), AMP={amp_enabled} ({amp_dtype})")
    print(f"Config: batch_size={args.batch_size}, iters={args.iters}, clips={args.clips_per_video}, duration={args.duration_s}s")

    print("Loading ImageBind + AudioLDM vocoder...")
    model = load_model("imagebind", device)
    optimize_model_for_attack(model, "audio", device, use_amp=True)

    audio_jnd = PsychoacousticAudioJND(sample_rate=args.sample_rate).to(device)
    vocoder_dtype = torch.float16 if device.startswith("cuda") else torch.float32
    vocoder = AudioLDMVocoder(device=device, dtype=vocoder_dtype)
    preprocessor = ImageBindKaldiMelGPU(
        sample_rate=args.sample_rate,
        clips_per_video=args.clips_per_video,
    ).to(device)

    wav_16k = _make_synthetic_waveforms(args.batch_size, args.sample_rate, args.duration_s, args.seed)
    gen = torch.Generator().manual_seed(args.seed + 1)
    labels = F.normalize(torch.randn(args.n_classes, 1024, generator=gen), dim=-1)
    target_ids = np.arange(args.batch_size) % args.n_classes
    y_onehot = dense_to_onehot(target_ids, n_cls=args.n_classes)

    # 1. Component equivalence check on a small subset (also warms up CUDA kernels)
    eq_n = min(args.batch_size, 8)
    comp_stats = _check_component_equivalence(
        model=model,
        vocoder=vocoder,
        audio_jnd=audio_jnd,
        preprocessor=preprocessor,
        wav_16k=wav_16k[:eq_n],
        device=device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
    )

    # 2. End-to-end attack benchmarks
    print("\n=== 2. End-to-End square_attack_audio_vocoded Benchmark ===")
    results = []
    baseline = _benchmark_attack_mode(
        "Baseline (full vocode + 5 clips + old MHA)",
        model=model,
        vocoder=vocoder,
        audio_jnd=audio_jnd,
        preprocessor=preprocessor,
        wav_16k=wav_16k,
        y_onehot=y_onehot,
        labels=labels,
        device=device,
        n_iters=args.iters,
        seed=args.seed,
        use_sdpa=False,
        use_delta_vocoding=False,
        use_clip_cache=False,
    )
    results.append(baseline)

    if not args.skip_sdpa_only:
        sdpa_only = _benchmark_attack_mode(
            "SDPA only (full vocode + 5 clips)",
            model=model,
            vocoder=vocoder,
            audio_jnd=audio_jnd,
            preprocessor=preprocessor,
            wav_16k=wav_16k,
            y_onehot=y_onehot,
            labels=labels,
            device=device,
            n_iters=args.iters,
            seed=args.seed,
            use_sdpa=True,
            use_delta_vocoding=False,
            use_clip_cache=False,
        )
        results.append(sdpa_only)

    optimized = _benchmark_attack_mode(
        "Optimized (SDPA + Delta Vocode + Clip Cache)",
        model=model,
        vocoder=vocoder,
        audio_jnd=audio_jnd,
        preprocessor=preprocessor,
        wav_16k=wav_16k,
        y_onehot=y_onehot,
        labels=labels,
        device=device,
        n_iters=args.iters,
        seed=args.seed,
        use_sdpa=True,
        use_delta_vocoding=True,
        use_clip_cache=True,
    )
    results.append(optimized)

    print("\n=== Summary Table ===")
    header = f"{'Mode':<46} | {'ms/iter':>8} | {'it/s':>6} | {'Speedup':>7} | {'Peak Alloc':>10} | {'Peak Res':>9}"
    print(header)
    print("-" * len(header))
    for r in results:
        speedup = baseline["elapsed_s"] / max(1e-9, r["elapsed_s"])
        print(
            f"{r['name']:<46} | {r['ms_per_iter']:8.1f} | {r['iters_per_sec']:6.2f} | "
            f"{speedup:6.2f}x | {r['peak_alloc_gb']:8.2f} GB | {r['peak_res_gb']:7.2f} GB"
        )

    # 3. End-to-end equivalence comparison (Baseline vs Optimized)
    mel_max_diff = float((baseline["mel_best"] - optimized["mel_best"]).abs().max())
    mel_exact_frac = float((baseline["mel_best"] == optimized["mel_best"]).float().mean())
    wav_adv_max_diff = float((baseline["wav_adv"] - optimized["wav_adv"]).abs().max())
    emb_cos_min = float(F.cosine_similarity(baseline["final_embeds"], optimized["final_embeds"], dim=-1).min())
    emb_diff_max = float((baseline["final_embeds"] - optimized["final_embeds"]).abs().max())
    nq_match = bool(np.array_equal(baseline["n_q"], optimized["n_q"]))

    print("\n=== 3. End-to-End Output Equivalence (Baseline vs. Optimized) ===")
    print(f"  mel_best:     max_abs_diff={mel_max_diff:.6e}, exact_match={mel_exact_frac:.2%}")
    print(f"  wav_adv:      max_abs_diff={wav_adv_max_diff:.6e}")
    print(f"  final_embeds: max_abs_diff={emb_diff_max:.6e}, min_cos_sim={emb_cos_min:.6f}")
    print(f"  n_queries:    exact_match={nq_match}")

    # Sanity assertions (tight tolerance for FP16/BF16 GPU arithmetic)
    assert comp_stats["wav_max_diff"] < 1e-2, f"Delta vocoding drifted: {comp_stats['wav_max_diff']}"
    assert comp_stats["sdpa_min_cos"] > 0.9999, f"SDPA cosine sim too low: {comp_stats['sdpa_min_cos']}"
    assert comp_stats["emb_min_cos"] > 0.9999, f"Combined cosine sim too low: {comp_stats['emb_min_cos']}"
    assert emb_cos_min > 0.999, f"End-to-end final_embeds drifted: min_cos={emb_cos_min}"
    print("\nALL EQUIVALENCE CHECKS PASSED.")


if __name__ == "__main__":
    main()
