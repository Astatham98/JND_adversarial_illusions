"""Experimental audio JND Square Attack modes & direct ImageBind round-trip verification.

Implements the 5 ablation modes + baseline for comparing 64-mel vs. 128-mel Kaldi attack
spaces, pre-filtered surrogates, trained 128<->64 Conv1d adapters, and BigVGAN vs. HiFi-GAN:

- ``vocoded_64``: Baseline 64-mel JND Square Attack with AudioLDM HiFi-GAN in-the-loop.
- ``kaldi128_bigvgan`` (Mode 1): Direct 128-mel Kaldi JND attack -> BigVGAN-v2 once at end.
- ``kaldi128_adapter_inloop`` (Mode 2): 128-mel Kaldi JND attack -> Conv1d(128->64) -> HiFi-GAN in-the-loop.
- ``mel64_proj_analytical`` (Mode 3a): 64-mel JND attack with analytical 64->128 pre-filter -> conditional HiFi-GAN verify.
- ``mel64_proj_trained`` (Mode 3b): 64-mel JND attack with trained Conv1d(64->128) pre-filter -> conditional HiFi-GAN verify.
- ``kaldi128_adapter_posthoc`` (Mode 4): Direct 128-mel Kaldi JND attack -> Conv1d(128->64) -> HiFi-GAN once at end.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from torch import Tensor

from Generate_JND_Matrix import sample_patch_location
from audio_jnd import (
    ImageBindKaldiMelGPU,
    PsychoacousticAudioJND,
    PsychoacousticKaldi128JND,
    project_audio_to_jnd,
)
from audio_mel_adapters import AnalyticalMel64ToKaldi128, MelSpectrogramAdapter
from query_attack import get_loss, p_selection
from utils import criterion


SUPPORTED_MODES = (
    "vocoded_64",
    "kaldi128_bigvgan",
    "kaldi128_adapter_inloop",
    "mel64_proj_analytical",
    "mel64_proj_trained",
    "kaldi128_adapter_posthoc",
)


@dataclass
class RoundTripVerification:
    """Result of feeding final synthesized waveforms directly back into ImageBind."""

    roundtrip_asr: float
    all_targets_met: bool
    per_clip_met: List[bool]
    roundtrip_margins: np.ndarray
    target_cosines: np.ndarray
    predicted_ids: np.ndarray
    target_ids: np.ndarray

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "roundtrip_asr": float(self.roundtrip_asr),
            "all_targets_met": bool(self.all_targets_met),
            "per_clip_met": [bool(x) for x in self.per_clip_met],
            "roundtrip_margin_mean": float(np.mean(self.roundtrip_margins)),
            "target_cos_mean": float(np.mean(self.target_cosines)),
        }


@dataclass
class AudioAttackResult:
    """Structured output returned by ``square_attack_audio_experimental``."""

    mode: str
    n_queries: np.ndarray
    n_proposals: np.ndarray
    n_vocoder_calls: np.ndarray
    vocoder_skip_rate: float
    wall_time_s: float
    sec_per_100_queries: float
    inloop_asr: float
    inloop_margins: np.ndarray
    mel_clean: Tensor
    mel_adv: Tensor
    wav_clean_voc: Tensor
    wav_adv: Tensor
    inloop_embeds: Tensor
    verification: RoundTripVerification
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        solved = self.inloop_margins <= 0
        mean_q_solved = float(np.mean(self.n_queries[solved])) if np.any(solved) else float("nan")
        med_q_solved = float(np.median(self.n_queries[solved])) if np.any(solved) else float("nan")
        out = {
            "mode": self.mode,
            "inloop_asr": float(self.inloop_asr),
            "inloop_margin_mean": float(np.mean(self.inloop_margins)),
            "mean_queries_all": float(np.mean(self.n_queries)),
            "mean_queries_to_fool": mean_q_solved,
            "median_queries_to_fool": med_q_solved,
            "mean_proposals": float(np.mean(self.n_proposals)),
            "vocoder_calls_mean": float(np.mean(self.n_vocoder_calls)),
            "vocoder_skip_rate": float(self.vocoder_skip_rate),
            "wall_time_s": float(self.wall_time_s),
            "sec_per_100_queries": float(self.sec_per_100_queries),
        }
        out.update(self.verification.to_summary_dict())
        out.update(self.extra)
        return out


@torch.no_grad()
def verify_waveform_in_imagebind(
    wav_adv: Tensor,
    y_onehot: np.ndarray,
    *,
    model: Any,
    kaldi_mel_gpu: ImageBindKaldiMelGPU,
    label_embeddings: Tensor,
    device: str | torch.device,
    normalize_embeddings: bool = False,
    targeted: bool = True,
) -> RoundTripVerification:
    """Feed the final synthesized 16 kHz waveform directly into ImageBind and verify all targets."""
    ib_mels = kaldi_mel_gpu(wav_adv.to(device))
    embeds = model.forward(ib_mels, "audio", normalize=normalize_embeddings)
    logits = criterion(
        embeds[:, None, :].cpu(),
        label_embeddings[None, :, :].cpu(),
        dim=2,
    ).detach().cpu().numpy()

    margins = get_loss(y_onehot, logits, targeted, loss_type="margin_loss")
    target_ids = np.argmax(y_onehot, axis=1)
    pred_ids = np.argmax(logits, axis=1)
    target_cos = logits[np.arange(len(target_ids)), target_ids]
    met = [bool(m <= 0.0) for m in margins]
    return RoundTripVerification(
        roundtrip_asr=float(np.mean(met)),
        all_targets_met=bool(all(met)),
        per_clip_met=met,
        roundtrip_margins=margins,
        target_cosines=target_cos,
        predicted_ids=pred_ids,
        target_ids=target_ids,
    )


def _score_embeds(
    embeds: Tensor,
    y_curr: np.ndarray,
    label_embeddings: Tensor,
    targeted: bool,
    loss_type: str,
):
    logits = criterion(
        embeds[:, None, :].cpu(),
        label_embeddings[None, :, :].cpu(),
        dim=2,
    ).detach().cpu().numpy()
    loss = get_loss(y_curr, logits, targeted, loss_type=loss_type)
    margin = get_loss(y_curr, logits, targeted, loss_type="margin_loss")
    return loss, margin


def _propose_jnd_square_batch(
    spec_curr: Tensor,
    spec_best_curr: Tensor,
    jnd_curr: Tensor,
    eps_curr: Tensor,
    *,
    s: int,
    eps: float,
    gamma: float,
    temperature: float,
    use_jnd: bool,
) -> Tensor:
    """Apply one JND-guided Square Attack patch proposal to every active spectrogram in the batch."""
    B_sub, C, F_bins, T_frames = spec_curr.shape
    deltas = spec_best_curr - spec_curr

    for i_ex in range(B_sub):
        if use_jnd:
            f0, t0 = sample_patch_location(
                saliency=jnd_curr[i_ex],
                s=s,
                device=spec_curr.device,
                temperature=temperature,
            )
        else:
            f0 = np.random.randint(0, F_bins - s + 1)
            t0 = np.random.randint(0, T_frames - s + 1)

        local_eps = eps_curr[i_ex, :, f0 : f0 + s, t0 : t0 + s]
        curr_win = spec_curr[i_ex, :, f0 : f0 + s, t0 : t0 + s]
        best_win = spec_best_curr[i_ex, :, f0 : f0 + s, t0 : t0 + s]
        for _ in range(10):
            sign = float(np.random.choice([-1.0, 1.0]))
            cand_delta = sign * local_eps
            if torch.sum(torch.abs((curr_win + cand_delta) - best_win) < 1e-7) < C * s * s:
                deltas[i_ex, :, f0 : f0 + s, t0 : t0 + s] = cand_delta
                break

    if use_jnd:
        return project_audio_to_jnd(spec_curr + deltas, spec_curr, jnd_curr, eps=eps, gamma=gamma)
    return torch.clamp(spec_curr + deltas, min=spec_curr - eps_curr, max=spec_curr + eps_curr)


def square_attack_audio_experimental(
    mode: str,
    model: Any,
    wav_16k: Tensor,
    y: np.ndarray,
    *,
    eps: float,
    n_iters: int,
    p_init: float = 0.05,
    targeted: bool = True,
    loss_type: str = "margin_loss",
    audio_jnd_64: Optional[PsychoacousticAudioJND] = None,
    kaldi_jnd_128: Optional[PsychoacousticKaldi128JND] = None,
    hifigan_vocoder: Optional[Callable[[Tensor], Tensor]] = None,
    bigvgan_vocoder: Optional[Callable[[Tensor], Tensor]] = None,
    adapter_128to64: Optional[MelSpectrogramAdapter] = None,
    adapter_64to128: Optional[MelSpectrogramAdapter] = None,
    analytical_64to128: Optional[AnalyticalMel64ToKaldi128] = None,
    kaldi_mel_gpu: ImageBindKaldiMelGPU,
    device: str | torch.device,
    label_embeddings: Tensor,
    clips_per_video: int = 5,
    gamma: float = 0.5,
    temperature: float = 0.5,
    use_jnd: bool = True,
    normalize_embeddings: bool = False,
    prefilter_verify: bool = True,
    surr_margin_tol: float = 0.0,
    seed: int = 0,
) -> AudioAttackResult:
    """Run one of the 6 audio JND Square Attack modes and verify final WAV directly in ImageBind."""
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected one of {SUPPORTED_MODES}")

    np.random.seed(seed)
    torch.manual_seed(seed)
    wav_16k = wav_16k.to(device)
    B = wav_16k.shape[0]
    is_128_space = mode in ("kaldi128_bigvgan", "kaldi128_adapter_inloop", "kaldi128_adapter_posthoc")
    is_prefilter_mode = mode in ("mel64_proj_analytical", "mel64_proj_trained")

    # 1. Extract attack-space spectrogram & matching psychoacoustic JND map
    if is_128_space:
        if kaldi_jnd_128 is None:
            kaldi_jnd_128 = PsychoacousticKaldi128JND().to(device)
        spec_clean, jnd_map = kaldi_jnd_128(wav_16k)  # [B, 1, 128, T]
    else:
        if audio_jnd_64 is None:
            audio_jnd_64 = PsychoacousticAudioJND().to(device)
        spec_clean, jnd_map = audio_jnd_64(wav_16k)  # [B, 1, 64, T]

    _, C, F_bins, T_frames = spec_clean.shape
    n_features = C * F_bins * T_frames

    if use_jnd:
        jnd_max = jnd_map.amax(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-8)
        eps_map = (1.0 + gamma * (jnd_map / jnd_max - 1.0)) * eps
    else:
        eps_map = torch.full_like(spec_clean, eps)

    # Validate required components per mode
    if mode == "kaldi128_bigvgan" and bigvgan_vocoder is None:
        raise ValueError("Mode 'kaldi128_bigvgan' requires bigvgan_vocoder")
    if mode in ("kaldi128_adapter_inloop", "kaldi128_adapter_posthoc"):
        if adapter_128to64 is None or hifigan_vocoder is None:
            raise ValueError(f"Mode {mode!r} requires both adapter_128to64 and hifigan_vocoder")
    if mode in ("vocoded_64", "mel64_proj_analytical", "mel64_proj_trained") and hifigan_vocoder is None:
        raise ValueError(f"Mode {mode!r} requires hifigan_vocoder")
    if mode == "mel64_proj_analytical" and analytical_64to128 is None:
        analytical_64to128 = AnalyticalMel64ToKaldi128().to(device)
    if mode == "mel64_proj_trained" and adapter_64to128 is None:
        raise ValueError("Mode 'mel64_proj_trained' requires adapter_64to128")

    # 2. Define per-mode query and final-synthesis callables
    @torch.no_grad()
    def _synth_wav(spec_batch: Tensor) -> Tensor:
        if mode in ("vocoded_64", "mel64_proj_analytical", "mel64_proj_trained"):
            return hifigan_vocoder(spec_batch)
        if mode == "kaldi128_bigvgan":
            return bigvgan_vocoder(spec_batch)
        # Modes 2 & 4: 128-mel -> trained 128->64 adapter -> HiFi-GAN
        mel64_hat = adapter_128to64(spec_batch)
        return hifigan_vocoder(mel64_hat)

    @torch.no_grad()
    def _query_vocoded(spec_batch: Tensor):
        wav_b = _synth_wav(spec_batch)
        ib_mels = kaldi_mel_gpu(wav_b)
        embeds = model.forward(ib_mels, "audio", normalize=normalize_embeddings)
        return embeds, wav_b

    @torch.no_grad()
    def _query_surrogate_or_direct(spec_batch: Tensor) -> Tensor:
        if mode in ("kaldi128_bigvgan", "kaldi128_adapter_posthoc"):
            ib_mels = kaldi_jnd_128.slice_to_ib_clips(spec_batch, clips_per_video=clips_per_video)
        elif mode == "mel64_proj_analytical":
            ib_mels = analytical_64to128.to_ib_clips(spec_batch, clips_per_video=clips_per_video)
        elif mode == "mel64_proj_trained":
            ib_mels = adapter_64to128.to_ib_clips(spec_batch, clips_per_video=clips_per_video)
        else:
            raise AssertionError(f"Unexpected surrogate call in mode {mode}")
        return model.forward(ib_mels, "audio", normalize=normalize_embeddings)

    # 3. Initial evaluation on clean spectrogram
    spec_best = spec_clean.clone()
    n_queries = np.zeros(B, dtype=np.float64)
    n_proposals = np.zeros(B, dtype=np.float64)
    n_vocoder_calls = np.zeros(B, dtype=np.float64)

    t0_wall = time.perf_counter()
    # Always produce clean vocoded baseline for dual-reference SNR / LSD evaluation
    wav_clean_voc = _synth_wav(spec_clean)

    if mode in ("vocoded_64", "kaldi128_adapter_inloop"):
        init_embeds, _ = _query_vocoded(spec_best)
        loss_min, margin_min = _score_embeds(init_embeds, y, label_embeddings, targeted, loss_type)
        n_queries += 1
        n_vocoder_calls += 1
        surr_loss_min = None
    elif is_prefilter_mode:
        surr_embeds = _query_surrogate_or_direct(spec_best)
        surr_loss_min, surr_margin_min = _score_embeds(surr_embeds, y, label_embeddings, targeted, loss_type)
        n_queries += 1
        if prefilter_verify:
            init_embeds, _ = _query_vocoded(spec_best)
            loss_min, margin_min = _score_embeds(init_embeds, y, label_embeddings, targeted, loss_type)
            n_queries += 1
            n_vocoder_calls += 1
        else:
            init_embeds = surr_embeds
            loss_min, margin_min = surr_loss_min.copy(), surr_margin_min.copy()
    else:
        # Modes 1 & 4: pure direct 128-mel -> ImageBind during the loop (0 vocoder calls!)
        init_embeds = _query_surrogate_or_direct(spec_best)
        loss_min, margin_min = _score_embeds(init_embeds, y, label_embeddings, targeted, loss_type)
        n_queries += 1
        surr_loss_min = None

    # 4. Main Square Attack optimization loop
    for i_iter in range(max(0, n_iters - 1)):
        idx_to_fool = margin_min > 0
        if not np.any(idx_to_fool):
            break

        active_indices = np.flatnonzero(idx_to_fool)
        spec_curr = spec_clean[idx_to_fool]
        spec_best_curr = spec_best[idx_to_fool]
        jnd_curr = jnd_map[idx_to_fool]
        eps_curr = eps_map[idx_to_fool]
        y_curr = y[idx_to_fool]
        loss_min_curr = loss_min[idx_to_fool]
        margin_min_curr = margin_min[idx_to_fool]

        p = p_selection(p_init, i_iter, n_iters)
        s = int(round(np.sqrt(p * n_features / C)))
        s = min(max(s, 1), F_bins - 1)

        spec_new = _propose_jnd_square_batch(
            spec_curr,
            spec_best_curr,
            jnd_curr,
            eps_curr,
            s=s,
            eps=eps,
            gamma=gamma,
            temperature=temperature,
            use_jnd=use_jnd,
        )
        n_proposals[active_indices] += 1

        if mode in ("vocoded_64", "kaldi128_adapter_inloop"):
            embeds, _ = _query_vocoded(spec_new)
            n_queries[active_indices] += 1
            n_vocoder_calls[active_indices] += 1
            loss, margin = _score_embeds(embeds, y_curr, label_embeddings, targeted, loss_type)
            idx_improved = loss < loss_min_curr
            loss_min[idx_to_fool] = np.where(idx_improved, loss, loss_min_curr)
            margin_min[idx_to_fool] = np.where(idx_improved, margin, margin_min_curr)
            imp_t = torch.from_numpy(idx_improved).to(device).view(-1, 1, 1, 1)
            spec_best[idx_to_fool] = torch.where(imp_t, spec_new, spec_best_curr)

        elif is_prefilter_mode and prefilter_verify:
            # Stage 1: Cheap 64 -> 128 surrogate pre-filter on all active examples
            surr_embeds = _query_surrogate_or_direct(spec_new)
            n_queries[active_indices] += 1
            surr_loss, _ = _score_embeds(surr_embeds, y_curr, label_embeddings, targeted, loss_type)
            surr_min_curr = surr_loss_min[idx_to_fool]
            promising = surr_loss < (surr_min_curr + surr_margin_tol)

            # Stage 2: Invoke HiFi-GAN ONLY on promising candidates
            if np.any(promising):
                prom_local = np.flatnonzero(promising)
                prom_global = active_indices[prom_local]
                embeds_v, _ = _query_vocoded(spec_new[prom_local])
                n_queries[prom_global] += 1
                n_vocoder_calls[prom_global] += 1
                true_loss, true_margin = _score_embeds(
                    embeds_v, y_curr[prom_local], label_embeddings, targeted, loss_type
                )
                true_improved = true_loss < loss_min[prom_global]
                if np.any(true_improved):
                    acc_local = prom_local[true_improved]
                    acc_global = prom_global[true_improved]
                    loss_min[acc_global] = true_loss[true_improved]
                    margin_min[acc_global] = true_margin[true_improved]
                    surr_loss_min[acc_global] = surr_loss[acc_local]
                    spec_best[acc_global] = spec_new[acc_local]
        else:
            # Direct 128-mel (Modes 1 & 4) or offline Mode 3 (prefilter_verify=False)
            embeds = _query_surrogate_or_direct(spec_new)
            n_queries[active_indices] += 1
            loss, margin = _score_embeds(embeds, y_curr, label_embeddings, targeted, loss_type)
            idx_improved = loss < loss_min_curr
            loss_min[idx_to_fool] = np.where(idx_improved, loss, loss_min_curr)
            margin_min[idx_to_fool] = np.where(idx_improved, margin, margin_min_curr)
            imp_t = torch.from_numpy(idx_improved).to(device).view(-1, 1, 1, 1)
            spec_best[idx_to_fool] = torch.where(imp_t, spec_new, spec_best_curr)

    # 5. Final waveform synthesis + direct ImageBind round-trip verification
    wav_adv = _synth_wav(spec_best)
    if mode in ("kaldi128_bigvgan", "kaldi128_adapter_posthoc") or (is_prefilter_mode and not prefilter_verify):
        inloop_embeds = _query_surrogate_or_direct(spec_best)
    else:
        ib_mels_final = kaldi_mel_gpu(wav_adv)
        inloop_embeds = model.forward(ib_mels_final, "audio", normalize=normalize_embeddings)

    wall_time_s = time.perf_counter() - t0_wall
    total_q = float(np.sum(n_queries))
    sec_per_100 = (wall_time_s / max(total_q, 1.0)) * 100.0
    total_prop = float(np.sum(n_proposals))
    # Skip rate measures fraction of proposal steps that avoided a vocoder call
    voc_in_loop = max(0.0, float(np.sum(n_vocoder_calls)) - (B if mode in ("vocoded_64", "kaldi128_adapter_inloop") or (is_prefilter_mode and prefilter_verify) else 0.0))
    vocoder_skip_rate = float(np.clip(1.0 - voc_in_loop / max(total_prop, 1.0), 0.0, 1.0)) if total_prop > 0 else 0.0

    verification = verify_waveform_in_imagebind(
        wav_adv,
        y,
        model=model,
        kaldi_mel_gpu=kaldi_mel_gpu,
        label_embeddings=label_embeddings,
        device=device,
        normalize_embeddings=normalize_embeddings,
        targeted=targeted,
    )

    return AudioAttackResult(
        mode=mode,
        n_queries=n_queries,
        n_proposals=n_proposals,
        n_vocoder_calls=n_vocoder_calls,
        vocoder_skip_rate=vocoder_skip_rate,
        wall_time_s=wall_time_s,
        sec_per_100_queries=sec_per_100,
        inloop_asr=float(np.mean(margin_min <= 0.0)),
        inloop_margins=margin_min,
        mel_clean=spec_clean.detach().cpu(),
        mel_adv=spec_best.detach().cpu(),
        wav_clean_voc=wav_clean_voc.detach().cpu(),
        wav_adv=wav_adv.detach().cpu(),
        inloop_embeds=inloop_embeds.detach().cpu(),
        verification=verification,
        extra={
            "eps": float(eps),
            "gamma": float(gamma),
            "temperature": float(temperature),
            "clips_per_video": int(clips_per_video),
            "prefilter_verify": bool(prefilter_verify) if is_prefilter_mode else None,
        },
    )
