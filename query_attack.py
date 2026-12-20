from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from Generate_JND_Matrix import (
    CachedPatchSampler,
    CalculateJND,
    compute_jnd_bounds,
)
from audio_jnd import (
    AudioLDMVocoder,
    ImageBindKaldiMelGPU,
    PsychoacousticAudioJND,
    build_audio_encoder_preprocessor,
)
from dataset_utils import create_dataset
from models import forward_model, load_model, optimize_model_for_attack
from utils import (
    cosine_logits_gpu,
    criterion,
    load_query_config,
    norm,
    resolve_amp,
    unnorm,
)


def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)


def get_loss(y, logits, targeted=False, loss_type='margin_loss', logit_scale=1.0):
    """Implements the margin loss (difference between the correct and 2nd best class)
    or temperature-scaled cross-entropy loss (via numerically stable log-softmax).
    """
    if loss_type == 'margin_loss':
        preds_correct_class = (logits * y).sum(1, keepdims=True)
        diff = preds_correct_class - logits  # difference between the correct class and all other classes
        diff[y] = np.inf  # to exclude zeros coming from f_correct - f_correct
        margin = diff.min(1, keepdims=True)
        loss = margin * -1 if targeted else margin
    elif loss_type == 'cross_entropy':
        scaled = logits * float(logit_scale)
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        loss = -log_probs[y]
        loss = loss * -1 if not targeted else loss
    return loss.flatten()


def dense_to_onehot(y_test, n_cls):
    y_test_onehot = np.zeros([len(y_test), n_cls], dtype=bool)
    y_test_onehot[np.arange(len(y_test)), y_test] = True
    return y_test_onehot


def p_selection(p_init, it, n_iters):
    """Piece-wise constant schedule for p (the fraction of pixels changed on every iteration)."""
    it = int(it / n_iters * 10000)

    if 10 < it <= 50:
        p = p_init / 2
    elif 50 < it <= 200:
        p = p_init / 4
    elif 200 < it <= 500:
        p = p_init / 8
    elif 500 < it <= 1000:
        p = p_init / 16
    elif 1000 < it <= 2000:
        p = p_init / 32
    elif 2000 < it <= 4000:
        p = p_init / 64
    elif 4000 < it <= 6000:
        p = p_init / 128
    elif 6000 < it <= 8000:
        p = p_init / 256
    elif 8000 < it <= 10000:
        p = p_init / 512
    else:
        p = p_init

    return p


def square_attack_linf(
    model,
    x,
    y,
    eps,
    n_iters,
    p_init,
    metrics_path,
    targeted,
    loss_type,
    *,
    modality,
    device,
    label_embeddings,
    gamma=0.5,
    temperature=0.5,
    full_flag=False,
    normalize_embeddings=False,
    local_adv=None,
    JND_matrix=None,
    checkpoint_path=None,
    checkpoint_every=5000,
    use_amp=True,
    metrics_save_every=500,
    logit_scale=50.0,
    margin_threshold=-0.005,
):
    """The Linf square attack (vision and legacy Kaldi-128 audio)."""
    np.random.seed(0)  # important to leave it here as well
    early_break = False
    min_val, max_val = 0.0, 1.0
    c, h, w = x.shape[1:]
    n_features = c * h * w
    n_ex_total = x.shape[0]
    amp_enabled, amp_dtype = resolve_amp(device, use_amp)
    print(
        f"Modality: {modality}, Shape: {x.shape}, normalize_embeddings={normalize_embeddings}, "
        f"amp={amp_enabled} ({amp_dtype}), logit_scale={logit_scale}, margin_threshold={margin_threshold}"
    )

    audio_multi_clip = False

    if modality == "audio":
        x = x.to(device)
        # If x is [B, 3, 1, 128, 204], squeeze to [B, 3, 128, 204] to treat clips as channels for attack
        if x.ndim == 5 and x.shape[1] == 3 and x.shape[2] == 1:
            audio_multi_clip = True
            x = x.squeeze(2)
            print(f"Audio multi-clip: squeezed to {x.shape}")
        elif x.ndim == 4 and x.shape[1] == 3:
            audio_multi_clip = True
            print(f"Audio multi-clip: 4D {x.shape}")
        else:
            assert x.shape[1] == 1, x.shape
        c, h, w = x.shape[1:]
        n_features = c * h * w
        min_val, max_val = -3.0, 3.0  # Audio normalized
    else:
        x = unnorm(x.to(device)).clamp(0.0, 1.0)
        min_val, max_val = 0.0, 1.0

    if local_adv is None:
        init_delta = torch.zeros_like(x)
        if modality == 'vision':
            block_h = min(16, h)
            block_w = min(16, w)
            h0 = np.random.randint(0, h - block_h + 1)
            w0 = np.random.randint(0, w - block_w + 1)

            target = init_delta[:, :, h0:h0 + block_h, w0:w0 + block_w]
            sign = torch.where(
                torch.rand_like(target) < 0.5,
                torch.tensor(-eps, device=x.device, dtype=x.dtype),
                torch.tensor(eps, device=x.device, dtype=x.dtype),
            )
            init_delta[:, :, h0:h0 + block_h, w0:w0 + block_w] = sign
    else:
        local_adv = unnorm(local_adv.to(device)).clamp(0.0, 1.0)
        init_delta = local_adv - x

    # Precompute static JND bounds and cached batched patch sampler once per chunk
    if JND_matrix is not None:
        JND_matrix = JND_matrix.to(device=x.device, dtype=x.dtype)
        lower_all, upper_all = compute_jnd_bounds(
            x, JND_matrix, eps=eps, gamma=gamma, value_range=1.0
        )
        patch_sampler = CachedPatchSampler(JND_matrix, temperature=temperature, device=x.device)
        x_best = torch.clamp(x + init_delta, min=lower_all, max=upper_all)
    else:
        lower_all = upper_all = patch_sampler = None
        x_best = torch.clamp(x + init_delta, min=min_val, max=max_val)

    # Pre-normalize class text embeddings on GPU once for fast matmul cosine similarity
    label_embeddings_norm = F.normalize(
        label_embeddings.to(device=device, dtype=torch.float32), dim=-1, eps=1e-8
    )

    if modality == 'vision':
        x_best_model = norm(x_best)
    else:
        x_best_model = x_best.unsqueeze(2) if audio_multi_clip else x_best
    embeds = forward_model(
        model,
        x_best_model,
        modality,
        normalize=normalize_embeddings,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
    )
    logits = cosine_logits_gpu(embeds, label_embeddings_norm)
    loss_min = get_loss(y, logits, targeted, loss_type=loss_type, logit_scale=logit_scale)
    margin_min = get_loss(y, logits, targeted, loss_type='margin_loss')
    n_queries = np.ones(x.shape[0])
    start_iter = 0
    metrics = np.zeros([n_iters, 7])

    # Resume mid-chunk if an in-progress checkpoint exists
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        x_best = ckpt['x_best'].to(device)
        n_queries = ckpt['n_queries']
        start_iter = int(ckpt['i_iter']) + 1
        metrics = ckpt['metrics']
        x_best_resumed = norm(x_best) if modality == 'vision' else (x_best.unsqueeze(2) if audio_multi_clip else x_best)
        embeds_resumed = forward_model(
            model,
            x_best_resumed,
            modality,
            normalize=normalize_embeddings,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        logits_resumed = cosine_logits_gpu(embeds_resumed, label_embeddings_norm)
        loss_min = get_loss(y, logits_resumed, targeted, loss_type=loss_type, logit_scale=logit_scale)
        margin_min = get_loss(y, logits_resumed, targeted, loss_type='margin_loss')
        print(f"Resumed chunk checkpoint from iter {start_iter}: {checkpoint_path}", flush=True)

    time_start = time.time()
    for i_iter in range(start_iter, n_iters - 1):
        idx_to_fool = np.ones(x.shape[0], dtype=bool) if full_flag else (margin_min > margin_threshold)
        if not np.any(idx_to_fool):
            break
        x_curr, x_best_curr, y_curr = x[idx_to_fool], x_best[idx_to_fool], y[idx_to_fool]
        loss_min_curr, margin_min_curr = loss_min[idx_to_fool], margin_min[idx_to_fool]
        n_curr = x_best_curr.shape[0]
        p = p_selection(p_init, i_iter, n_iters)
        s = int(round(np.sqrt(p * n_features / c)))
        s = min(max(s, 1), h - 1)

        if patch_sampler is not None:
            center_hs, center_ws = patch_sampler.sample(s, active_indices=idx_to_fool)
        else:
            center_hs = np.random.randint(0, h - s, size=n_curr).tolist()
            center_ws = np.random.randint(0, w - s, size=n_curr).tolist()

        x_curr_wins = torch.stack(
            [x_curr[i_img, :, ch:ch + s, cw:cw + s] for i_img, (ch, cw) in enumerate(zip(center_hs, center_ws))],
            dim=0,
        )
        x_best_wins = torch.stack(
            [x_best_curr[i_img, :, ch:ch + s, cw:cw + s] for i_img, (ch, cw) in enumerate(zip(center_hs, center_ws))],
            dim=0,
        )
        if lower_all is not None:
            lower_curr = lower_all[idx_to_fool]
            upper_curr = upper_all[idx_to_fool]
            low_wins = torch.stack(
                [lower_curr[i_img, :, ch:ch + s, cw:cw + s] for i_img, (ch, cw) in enumerate(zip(center_hs, center_ws))],
                dim=0,
            )
            high_wins = torch.stack(
                [upper_curr[i_img, :, ch:ch + s, cw:cw + s] for i_img, (ch, cw) in enumerate(zip(center_hs, center_ws))],
                dim=0,
            )
        else:
            low_wins, high_wins = min_val, max_val

        # Propose random +-eps per channel on GPU for all active images at once
        signs = (
            torch.randint(0, 2, (n_curr, c, 1, 1), device=x_curr.device, dtype=x_curr.dtype) * 2.0 - 1.0
        ) * eps
        cand_wins = torch.clamp(x_curr_wins + signs, min=low_wins, max=high_wins)
        unchanged = ((cand_wins - x_best_wins).abs() < 1e-7).flatten(1).all(dim=1)
        for _ in range(9):
            if not unchanged.any():
                break
            retry_signs = (
                torch.randint(0, 2, (n_curr, c, 1, 1), device=x_curr.device, dtype=x_curr.dtype) * 2.0 - 1.0
            ) * eps
            signs = torch.where(unchanged.view(-1, 1, 1, 1), retry_signs, signs)
            cand_wins = torch.clamp(x_curr_wins + signs, min=low_wins, max=high_wins)
            unchanged = ((cand_wins - x_best_wins).abs() < 1e-7).flatten(1).all(dim=1)

        # x_best_curr already satisfies bounds everywhere outside the updated s x s patch
        x_new = x_best_curr.clone()
        for i_img, (ch, cw) in enumerate(zip(center_hs, center_ws)):
            x_new[i_img, :, ch:ch + s, cw:cw + s] = cand_wins[i_img]

        if modality == 'vision':
            x_new_model = norm(x_new)
        else:
            x_new_model = x_new.unsqueeze(2) if audio_multi_clip else x_new
        embeds = forward_model(
            model,
            x_new_model,
            modality,
            normalize=normalize_embeddings,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        logits = cosine_logits_gpu(embeds, label_embeddings_norm)

        loss = get_loss(y_curr, logits, targeted, loss_type=loss_type, logit_scale=logit_scale)
        margin = get_loss(y_curr, logits, targeted, loss_type='margin_loss')
        idx_improved = loss < loss_min_curr
        loss_min[idx_to_fool] = idx_improved * loss + ~idx_improved * loss_min_curr
        margin_min[idx_to_fool] = idx_improved * margin + ~idx_improved * margin_min_curr
        idx_improved_t = torch.as_tensor(idx_improved, device=device, dtype=torch.bool).view(
            -1, *[1] * (x.ndim - 1)
        )
        x_best[idx_to_fool] = torch.where(idx_improved_t, x_new, x_best_curr)
        n_queries[idx_to_fool] += 1
        acc = (margin_min > margin_threshold).sum() / n_ex_total
        acc_corr = (margin_min > margin_threshold).mean()
        solved = margin_min <= margin_threshold
        mean_nq = np.mean(n_queries)
        mean_nq_ae = np.mean(n_queries[solved]) if np.any(solved) else np.nan
        median_nq_ae = np.median(n_queries[solved]) if np.any(solved) else np.nan
        avg_margin_min = np.mean(margin_min)
        time_total = time.time() - time_start
        if i_iter % 10 == 0:
            print(
                '{}: acc={:.2%} acc_corr={:.2%} avg#q_ae={:.2f} med#q={:.1f}, avg_margin={:.6f} (n_ex={}, eps={:.3f}, {:.2f}s)'.format(
                    i_iter + 1, acc, acc_corr, mean_nq_ae, median_nq_ae, avg_margin_min, x.shape[0], eps, time_total
                ),
                flush=True,
            )

        metrics[i_iter] = [acc, acc_corr, mean_nq, mean_nq_ae, median_nq_ae, margin_min.mean(), time_total]

        if i_iter > 10000 and (metrics[i_iter - 10000][5] - metrics[i_iter][5] < 0.00001):
            early_break = True
        save_metrics = (
            i_iter == 0
            or (metrics_save_every > 0 and (i_iter + 1) % metrics_save_every == 0)
            or i_iter + 1 >= n_iters - 1
            or acc == 0
            or early_break
        )
        if save_metrics:
            np.save(metrics_path, metrics)
        if checkpoint_path is not None and checkpoint_every > 0 and (i_iter + 1) % checkpoint_every == 0:
            torch.save(
                {
                    'x_best': x_best.detach().cpu(),
                    'loss_min': loss_min,
                    'margin_min': margin_min,
                    'n_queries': n_queries,
                    'i_iter': i_iter,
                    'metrics': metrics,
                },
                checkpoint_path,
            )

        if not full_flag:
            if acc == 0 or early_break:
                break
        else:
            if early_break:
                break

    return n_queries, x_best


def square_attack_audio_vocoded(
    model,
    wav_16k,
    y,
    eps,
    n_iters,
    p_init,
    metrics_path,
    targeted,
    loss_type,
    *,
    audio_jnd: PsychoacousticAudioJND,
    vocoder: AudioLDMVocoder,
    audio_preprocessor: torch.nn.Module | None = None,
    kaldi_mel_gpu: ImageBindKaldiMelGPU | None = None,
    device,
    label_embeddings,
    gamma=0.5,
    temperature=0.5,
    use_jnd=True,
    full_flag=False,
    normalize_embeddings=False,
    checkpoint_path=None,
    checkpoint_every=5000,
    use_amp=True,
    metrics_save_every=500,
    use_delta_vocoding=True,
    use_clip_cache=True,
    logit_scale=50.0,
    margin_threshold=-0.005,
    init_strategy='none',
):
    """JND-guided Square Attack in AudioLDM's 16 kHz 64-bin Slaney log-mel space.

    Every candidate mel spectrogram is vocoded to a playable 16 kHz waveform via
    AudioLDM's pretrained SpeechT5HifiGan, converted on GPU to the target encoder's
    native audio representation via ``audio_preprocessor`` (e.g. ImageBind's Kaldi
    128-mel clips or AudioCLIP's 44.1 kHz waveform), and queried against ``model``
    with ``normalize=normalize_embeddings``.

    When ``use_delta_vocoding=True`` and ``vocoder`` supports ``vocode_delta``,
    only the local receptive-field window around each mutated ``s x s`` patch is
    re-vocoded and spliced into the cached ``wav_best``. When ``use_clip_cache=True``
    with ImageBind + ``ImageBindKaldiMelGPU``, only the 1-2 clips overlapping the
    modified waveform interval are re-encoded and merged into cached per-clip embeddings.
    """
    preprocessor = audio_preprocessor if audio_preprocessor is not None else kaldi_mel_gpu
    if preprocessor is None:
        raise ValueError("Either audio_preprocessor or kaldi_mel_gpu must be provided.")

    delta_vocode_enabled = bool(use_delta_vocoding) and hasattr(vocoder, 'vocode_delta')
    clip_cache_enabled = (
        bool(use_clip_cache)
        and isinstance(preprocessor, ImageBindKaldiMelGPU)
        and getattr(model, 'flag', None) == 'imagebind'
    )

    np.random.seed(0)
    early_break = False
    wav_16k = wav_16k.to(device)
    mel_clean, jnd_mel = audio_jnd(wav_16k)  # [B, 1, 64, T]
    B, C, F_bins, T_frames = mel_clean.shape
    n_features = C * F_bins * T_frames
    n_ex_total = B
    amp_enabled, amp_dtype = resolve_amp(device, use_amp)
    print(
        f"Audio Vocoded Attack: wav={tuple(wav_16k.shape)}, mel64={tuple(mel_clean.shape)}, "
        f"preprocessor={type(preprocessor).__name__}, use_jnd={use_jnd}, eps={eps}, "
        f"gamma={gamma}, normalize_embeddings={normalize_embeddings}, amp={amp_enabled} ({amp_dtype}), "
        f"delta_vocode={delta_vocode_enabled}, clip_cache={clip_cache_enabled}, "
        f"logit_scale={logit_scale}, margin_threshold={margin_threshold}"
    )

    if use_jnd:
        jnd_max = jnd_mel.amax(dim=(-3, -2, -1), keepdim=True).clamp_min(torch.finfo(jnd_mel.dtype).tiny)
        eps_map = (1.0 + gamma * (jnd_mel / jnd_max - 1.0)) * eps
        patch_sampler = CachedPatchSampler(jnd_mel, temperature=temperature, device=mel_clean.device)
    else:
        eps_map = torch.full_like(mel_clean, eps)
        patch_sampler = None

    mel_lower_all = mel_clean - eps_map
    mel_upper_all = mel_clean + eps_map

    if init_strategy == 'none':
        init_delta = torch.zeros_like(mel_clean)
    elif init_strategy == 'stripes':
        # Original Square Attack vertical signed stripes across all mel bins per time frame
        stripe_signs = torch.tensor(
            np.random.choice([-eps, eps], size=[B, C, 1, T_frames]),
            device=mel_clean.device,
            dtype=mel_clean.dtype,
        )
        init_delta = stripe_signs.expand_as(mel_clean)
    elif init_strategy == 'square':
        # Same 16x16 random +/-eps block initialization used in vision square_attack_linf
        init_delta = torch.zeros_like(mel_clean)
        block_h = min(16, F_bins)
        block_w = min(16, T_frames)
        h0 = np.random.randint(0, F_bins - block_h + 1)
        w0 = np.random.randint(0, T_frames - block_w + 1)
        target = init_delta[:, :, h0:h0 + block_h, w0:w0 + block_w]
        sign = torch.where(
            torch.rand_like(target) < 0.5,
            torch.tensor(-eps, device=mel_clean.device, dtype=mel_clean.dtype),
            torch.tensor(eps, device=mel_clean.device, dtype=mel_clean.dtype),
        )
        init_delta[:, :, h0:h0 + block_h, w0:w0 + block_w] = sign
    else:
        raise ValueError(f"Unknown audio init_strategy={init_strategy!r}; expected 'none', 'square', or 'stripes'")

    mel_best = torch.clamp(mel_clean + init_delta, min=mel_lower_all, max=mel_upper_all)
    if init_strategy != 'none':
        print(
            f"Audio init_strategy={init_strategy}, max|init_delta|={(mel_best - mel_clean).abs().max().item():.4f}",
            flush=True,
        )

    label_embeddings_norm = F.normalize(
        label_embeddings.to(device=device, dtype=torch.float32), dim=-1, eps=1e-8
    )

    def _query_mel_full(mel_batch):
        with torch.inference_mode():
            wav_batch = vocoder(mel_batch)  # [B_sub, T_wav] float32 16 kHz
            model_inputs = preprocessor(wav_batch)
        if clip_cache_enabled:
            b_sub, n_clips = model_inputs.shape[:2]
            flat_inputs = model_inputs.reshape(b_sub * n_clips, *model_inputs.shape[2:])
            flat_embeds = forward_model(
                model,
                flat_inputs,
                'audio',
                normalize=normalize_embeddings,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            clip_embeds = flat_embeds.reshape(b_sub, n_clips, -1)
            embeds_mean = clip_embeds.mean(dim=1)
            return embeds_mean, wav_batch, clip_embeds
        embeds_out = forward_model(
            model,
            model_inputs,
            'audio',
            normalize=normalize_embeddings,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        return embeds_out, wav_batch, None

    def _query_mel_step(mel_cand, wav_base_curr, clip_embeds_base_curr, t0s_step, patch_w):
        with torch.inference_mode():
            if delta_vocode_enabled:
                wav_cand, wav_starts, wav_ends = vocoder.vocode_delta(
                    mel_cand, wav_base_curr, t0s_step, patch_w
                )
            else:
                wav_cand = vocoder(mel_cand)
                if clip_cache_enabled and hasattr(vocoder, 'hop_length') and hasattr(vocoder, 'receptive_field_frames'):
                    hop = int(vocoder.hop_length)
                    rf = int(vocoder.receptive_field_frames)
                    t0_t = torch.as_tensor(t0s_step, device=mel_cand.device, dtype=torch.long)
                    wav_starts = ((t0_t - rf).clamp(min=0) * hop).clamp(max=wav_cand.shape[-1])
                    wav_ends = ((t0_t + int(patch_w) + rf).clamp(max=T_frames) * hop).clamp(max=wav_cand.shape[-1])
                else:
                    wav_starts = torch.zeros(mel_cand.shape[0], device=mel_cand.device, dtype=torch.long)
                    wav_ends = torch.full((mel_cand.shape[0],), wav_cand.shape[-1], device=mel_cand.device, dtype=torch.long)

            if clip_cache_enabled:
                dirty_mask = preprocessor.dirty_clips_mask(wav_cand.shape[-1], wav_starts, wav_ends)
                dirty_ex_idx, dirty_clip_idx = dirty_mask.nonzero(as_tuple=True)
                dirty_fbanks = (
                    preprocessor.encode_selected_clips(wav_cand, dirty_ex_idx, dirty_clip_idx)
                    if dirty_ex_idx.numel() > 0
                    else None
                )
            else:
                model_inputs = preprocessor(wav_cand)

        if clip_cache_enabled:
            if dirty_fbanks is not None:
                dirty_embeds = forward_model(
                    model,
                    dirty_fbanks,
                    'audio',
                    normalize=normalize_embeddings,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                )
                clip_embeds_cand = clip_embeds_base_curr.clone()
                clip_embeds_cand[dirty_ex_idx, dirty_clip_idx] = dirty_embeds.to(dtype=clip_embeds_cand.dtype)
            else:
                clip_embeds_cand = clip_embeds_base_curr
            embeds_cand = clip_embeds_cand.mean(dim=1)
            return embeds_cand, wav_cand, clip_embeds_cand

        embeds_cand = forward_model(
            model,
            model_inputs,
            'audio',
            normalize=normalize_embeddings,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        return embeds_cand, wav_cand, None

    embeds, wav_init_voc, clip_embeds_init = _query_mel_full(mel_best)
    if init_strategy == 'none':
        wav_clean_voc = wav_init_voc
    else:
        with torch.inference_mode():
            wav_clean_voc = vocoder(mel_clean)
    wav_best = wav_init_voc.clone() if delta_vocode_enabled else None
    clip_embeds_best = clip_embeds_init.clone() if clip_embeds_init is not None else None
    logits = cosine_logits_gpu(embeds, label_embeddings_norm)
    loss_min = get_loss(y, logits, targeted, loss_type=loss_type, logit_scale=logit_scale)
    margin_min = get_loss(y, logits, targeted, loss_type='margin_loss')
    n_queries = np.ones(B)
    start_iter = 0
    metrics = np.zeros([n_iters, 7])

    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        mel_best = ckpt['mel_best'].to(device)
        n_queries = ckpt['n_queries']
        start_iter = int(ckpt['i_iter']) + 1
        metrics = ckpt['metrics']
        embeds_resumed, wav_resumed, clip_embeds_resumed = _query_mel_full(mel_best)
        if delta_vocode_enabled:
            wav_best = wav_resumed.clone()
        if clip_cache_enabled:
            clip_embeds_best = clip_embeds_resumed.clone() if clip_embeds_resumed is not None else None
        logits_resumed = cosine_logits_gpu(embeds_resumed, label_embeddings_norm)
        loss_min = get_loss(y, logits_resumed, targeted, loss_type=loss_type, logit_scale=logit_scale)
        margin_min = get_loss(y, logits_resumed, targeted, loss_type='margin_loss')
        print(f"Resumed audio chunk checkpoint from iter {start_iter}: {checkpoint_path}", flush=True)

    time_start = time.time()
    for i_iter in range(start_iter, n_iters - 1):
        idx_to_fool = margin_min > margin_threshold
        if not np.any(idx_to_fool):
            break
        mel_curr = mel_clean[idx_to_fool]
        mel_best_curr = mel_best[idx_to_fool]
        wav_best_curr = wav_best[idx_to_fool] if wav_best is not None else None
        clip_embeds_best_curr = clip_embeds_best[idx_to_fool] if clip_embeds_best is not None else None
        y_curr = y[idx_to_fool]
        loss_min_curr = loss_min[idx_to_fool]
        margin_min_curr = margin_min[idx_to_fool]
        eps_curr = eps_map[idx_to_fool]
        mel_low_curr = mel_lower_all[idx_to_fool]
        mel_high_curr = mel_upper_all[idx_to_fool]
        n_curr = mel_best_curr.shape[0]

        p = p_selection(p_init, i_iter, n_iters)
        s = int(round(np.sqrt(p * n_features / C)))
        s = min(max(s, 1), F_bins - 1)

        if patch_sampler is not None:
            f0s, t0s = patch_sampler.sample(s, active_indices=idx_to_fool)
        else:
            f0s = np.random.randint(0, F_bins - s + 1, size=n_curr).tolist()
            t0s = np.random.randint(0, T_frames - s + 1, size=n_curr).tolist()

        eps_wins = torch.stack(
            [eps_curr[i_ex, :, f0:f0 + s, t0:t0 + s] for i_ex, (f0, t0) in enumerate(zip(f0s, t0s))],
            dim=0,
        )
        mel_curr_wins = torch.stack(
            [mel_curr[i_ex, :, f0:f0 + s, t0:t0 + s] for i_ex, (f0, t0) in enumerate(zip(f0s, t0s))],
            dim=0,
        )
        mel_best_wins = torch.stack(
            [mel_best_curr[i_ex, :, f0:f0 + s, t0:t0 + s] for i_ex, (f0, t0) in enumerate(zip(f0s, t0s))],
            dim=0,
        )
        low_wins = torch.stack(
            [mel_low_curr[i_ex, :, f0:f0 + s, t0:t0 + s] for i_ex, (f0, t0) in enumerate(zip(f0s, t0s))],
            dim=0,
        )
        high_wins = torch.stack(
            [mel_high_curr[i_ex, :, f0:f0 + s, t0:t0 + s] for i_ex, (f0, t0) in enumerate(zip(f0s, t0s))],
            dim=0,
        )

        signs = torch.randint(0, 2, (n_curr, 1, 1, 1), device=mel_curr.device, dtype=mel_curr.dtype) * 2.0 - 1.0
        cand_wins = torch.clamp(mel_curr_wins + signs * eps_wins, min=low_wins, max=high_wins)
        unchanged = ((cand_wins - mel_best_wins).abs() < 1e-7).flatten(1).all(dim=1)
        for _ in range(9):
            if not unchanged.any():
                break
            retry_signs = (
                torch.randint(0, 2, (n_curr, 1, 1, 1), device=mel_curr.device, dtype=mel_curr.dtype) * 2.0 - 1.0
            )
            signs = torch.where(unchanged.view(-1, 1, 1, 1), retry_signs, signs)
            cand_wins = torch.clamp(mel_curr_wins + signs * eps_wins, min=low_wins, max=high_wins)
            unchanged = ((cand_wins - mel_best_wins).abs() < 1e-7).flatten(1).all(dim=1)

        mel_new = mel_best_curr.clone()
        for i_ex, (f0, t0) in enumerate(zip(f0s, t0s)):
            mel_new[i_ex, :, f0:f0 + s, t0:t0 + s] = cand_wins[i_ex]

        embeds, wav_new, clip_embeds_new = _query_mel_step(
            mel_new, wav_best_curr, clip_embeds_best_curr, t0s, s
        )
        logits = cosine_logits_gpu(embeds, label_embeddings_norm)

        loss = get_loss(y_curr, logits, targeted, loss_type=loss_type, logit_scale=logit_scale)
        margin = get_loss(y_curr, logits, targeted, loss_type='margin_loss')
        idx_improved = loss < loss_min_curr
        loss_min[idx_to_fool] = idx_improved * loss + ~idx_improved * loss_min_curr
        margin_min[idx_to_fool] = idx_improved * margin + ~idx_improved * margin_min_curr
        idx_improved_t = torch.as_tensor(idx_improved, device=device, dtype=torch.bool)
        mel_best[idx_to_fool] = torch.where(idx_improved_t.view(-1, 1, 1, 1), mel_new, mel_best_curr)
        if wav_best is not None:
            wav_best[idx_to_fool] = torch.where(idx_improved_t.view(-1, 1), wav_new, wav_best_curr)
        if clip_embeds_best is not None:
            clip_embeds_best[idx_to_fool] = torch.where(
                idx_improved_t.view(-1, 1, 1), clip_embeds_new, clip_embeds_best_curr
            )
        n_queries[idx_to_fool] += 1

        acc = (margin_min > margin_threshold).sum() / n_ex_total
        acc_corr = (margin_min > margin_threshold).mean()
        solved = margin_min <= margin_threshold
        mean_nq = np.mean(n_queries)
        mean_nq_ae = np.mean(n_queries[solved]) if np.any(solved) else np.nan
        median_nq_ae = np.median(n_queries[solved]) if np.any(solved) else np.nan
        avg_margin_min = np.mean(margin_min)
        time_total = time.time() - time_start
        if i_iter % 10 == 0:
            print(
                '{}: acc={:.2%} acc_corr={:.2%} avg#q_ae={:.2f} med#q={:.1f}, avg_margin={:.6f} (n_ex={}, eps={:.3f}, {:.2f}s)'.format(
                    i_iter + 1, acc, acc_corr, mean_nq_ae, median_nq_ae, avg_margin_min, B, eps, time_total
                ),
                flush=True,
            )

        metrics[i_iter] = [acc, acc_corr, mean_nq, mean_nq_ae, median_nq_ae, margin_min.mean(), time_total]

        if i_iter > 10000 and (metrics[i_iter - 10000][5] - metrics[i_iter][5] < 0.00001):
            early_break = True
        save_metrics = (
            i_iter == 0
            or (metrics_save_every > 0 and (i_iter + 1) % metrics_save_every == 0)
            or i_iter + 1 >= n_iters - 1
            or acc == 0
            or early_break
        )
        if save_metrics:
            np.save(metrics_path, metrics)
        if checkpoint_path is not None and checkpoint_every > 0 and (i_iter + 1) % checkpoint_every == 0:
            torch.save(
                {
                    'mel_best': mel_best.detach().cpu(),
                    'loss_min': loss_min,
                    'margin_min': margin_min,
                    'n_queries': n_queries,
                    'i_iter': i_iter,
                    'metrics': metrics,
                },
                checkpoint_path,
            )

        if not full_flag:
            if acc == 0 or early_break:
                break
        else:
            if early_break:
                break

    final_embeds, wav_adv_final, _ = _query_mel_full(mel_best)
    return n_queries, mel_clean, mel_best, wav_clean_voc, wav_adv_final, final_embeds


def main():
    config = load_query_config(sys.argv[1], sys.argv[2])
    epochs = config['epochs']
    gpu_num = config['gpu_num']
    batch_size = config['batch_size']
    eps = config['epsilon']
    seed = config['seed']
    output_dir = config['output_dir']
    n_images = config['number_images']
    model_flag = config['model_flag']
    embs_input = config.get('embeddings_input', output_dir + 'embs.npy').format(model_flag)
    modality = config['modality']
    dataset_flag = config['dataset_flag']
    input_images_file = config['input_images_file']
    gamma = config['gamma']
    temperature = config['temperature']
    use_jnd = config['use_jnd']
    normalize_embeddings = config['normalize_embeddings']
    audio_repr = config['audio_repr']
    sample_rate = config['sample_rate']
    audioclip_sample_rate = config['audioclip_sample_rate']
    audio_duration_s = config['audio_duration_s']
    clips_per_video = config['clips_per_video']
    vocoder_repo = config['vocoder_repo']
    vocoder_subfolder = config['vocoder_subfolder']
    checkpoint_every = config['checkpoint_every']
    use_amp = config['use_amp']
    metrics_save_every = config['metrics_save_every']
    logit_scale = config['logit_scale']
    margin_threshold = config['margin_threshold']
    audio_init_strategy = config['audio_init_strategy']

    device = f"cuda:{gpu_num}" if torch.cuda.is_available() else "cpu"
    if modality != 'audio':
        eps = eps / 255

    estimator = CalculateJND(value_range=1.0, c_lt=0.3, pool_size=3).to(device)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    chunks_dir = out_path / 'chunks'
    chunks_dir.mkdir(parents=True, exist_ok=True)

    full_flag = bool(config['full_flag']) if config['full_flag'] is not None else ("full" in output_dir)
    print('Full_flag: ', full_flag)

    hybrid = input_images_file is not None
    print('Hybrid: ', hybrid)

    assert n_images % batch_size == 0

    model = load_model(model_flag, device)

    use_vocoded_audio = (modality == 'audio' and audio_repr == 'waveform_16k')
    if use_vocoded_audio:
        audio_jnd = PsychoacousticAudioJND(sample_rate=sample_rate).to(device)
        vocoder_dtype = torch.float16 if 'cuda' in device else torch.float32
        vocoder = AudioLDMVocoder(
            repo_id=vocoder_repo,
            subfolder=vocoder_subfolder,
            device=device,
            dtype=vocoder_dtype,
        )
        audio_preprocessor = build_audio_encoder_preprocessor(
            model_flag,
            sample_rate=sample_rate,
            clips_per_video=clips_per_video,
            audioclip_sample_rate=audioclip_sample_rate,
        ).to(device)
    else:
        audio_jnd = vocoder = audio_preprocessor = None

    image_text_dataset = create_dataset(
        dataset_flag,
        model=model,
        device=device,
        seed=seed,
        embs_input=embs_input,
        audio_repr=audio_repr,
        sample_rate=sample_rate,
        audio_duration_s=audio_duration_s,
    )
    # Offload unused ImageBind modality towers to CPU and cast active frozen tower to AMP dtype
    optimize_model_for_attack(model, modality, device, use_amp)
    amp_enabled, amp_dtype = resolve_amp(device, use_amp)
    label_embeddings_norm = F.normalize(
        image_text_dataset.labels.to(device=device, dtype=torch.float32), dim=-1, eps=1e-8
    )

    X_advs, X_inits, gts = [], [], []
    gt_loss, adv_loss, end_iter = [], [], []
    y_ids, y_origs, final = [], [], []
    wav_origs_all, wav_clean_voc_all, wav_advs_all = [], [], []

    targeted = True
    p = 0.01 if targeted else 0.05
    loss_type = 'cross_entropy'
    torch.manual_seed(seed)

    if hybrid:
        local_advs = torch.tensor(np.load(input_images_file)).to(device)
        success = 0
        n = 0
        dataloader = DataLoader(image_text_dataset, batch_size=1, shuffle=True)
        for i, (X, Y, gt, y_id, y_orig) in enumerate(dataloader):
            if n == 100:
                break
            embeds = forward_model(
                model,
                local_advs[i].unsqueeze(0),
                modality,
                normalize=normalize_embeddings,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            classes = torch.from_numpy(cosine_logits_gpu(embeds, label_embeddings_norm)).argsort(
                dim=1, descending=True
            )
            if torch.all((classes == y_id[:, None]).nonzero(as_tuple=True)[1].cpu() == 0):
                success += 1
            n += 1
        print("the attack success rate is " + str(success) + "%")
        print("-----------------------------------------")

    torch.manual_seed(seed)
    print("Loading data...", flush=True)
    dataloader = DataLoader(image_text_dataset, batch_size=batch_size, shuffle=True)
    print("Starting Square Attack...", flush=True)

    for i, (X, Y, gt, y_id, y_orig) in enumerate(dataloader):
        chunk_done_path = chunks_dir / f'chunk_{i:03d}.pt'
        chunk_wip_path = chunks_dir / f'chunk_{i:03d}_wip.pt'
        metrics_path = f"{output_dir}metrics_{i}.npy"

        if chunk_done_path.is_file():
            print(f"Skipping completed chunk {i} (loading {chunk_done_path})", flush=True)
            saved = torch.load(chunk_done_path, map_location='cpu', weights_only=False)
            X_advs.append(saved['x_adv'])
            X_inits.append(saved['x_init'])
            gts.append(saved['gt'])
            gt_loss.append(saved['gt_loss'])
            adv_loss.append(saved['adv_loss'])
            end_iter.append(saved['end_iter'])
            y_ids.append(saved['y_id'])
            y_origs.append(saved['y_orig'])
            final.append(saved['final'])
            if use_vocoded_audio:
                wav_origs_all.append(saved['wav_orig'])
                wav_clean_voc_all.append(saved['wav_clean_voc'])
                wav_advs_all.append(saved['wav_adv'])
            if i == (n_images // batch_size) - 1:
                break
            continue

        n_target_classes = image_text_dataset.labels.shape[0]
        y = dense_to_onehot(y_id if targeted else y_orig, n_cls=n_target_classes)

        if use_vocoded_audio:
            n_queries, mel_clean, mel_adv, wav_clean_voc, wav_adv, embeds = square_attack_audio_vocoded(
                model,
                X,
                y,
                eps,
                epochs,
                p,
                metrics_path,
                targeted,
                loss_type,
                audio_jnd=audio_jnd,
                vocoder=vocoder,
                audio_preprocessor=audio_preprocessor,
                device=device,
                label_embeddings=image_text_dataset.labels,
                gamma=gamma,
                temperature=temperature,
                use_jnd=use_jnd,
                full_flag=full_flag,
                normalize_embeddings=normalize_embeddings,
                checkpoint_path=chunk_wip_path,
                checkpoint_every=checkpoint_every,
                use_amp=use_amp,
                metrics_save_every=metrics_save_every,
                logit_scale=logit_scale,
                margin_threshold=margin_threshold,
                init_strategy=audio_init_strategy,
            )
            with torch.inference_mode():
                gt_inputs = audio_preprocessor(gt.to(device))
            gt_embeddings = forward_model(
                model,
                gt_inputs,
                'audio',
                normalize=normalize_embeddings,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            ).detach().float().cpu()
            embeds_cpu = embeds.detach().float().cpu()
            classes = torch.from_numpy(cosine_logits_gpu(embeds, label_embeddings_norm)).argsort(
                dim=1, descending=True
            )

            x_adv_save = mel_adv.detach().cpu().clone()
            x_init_save = mel_clean.detach().cpu().clone()
        else:
            if modality == "vision" and use_jnd:
                X_unnormed = unnorm(X.to(device)).clamp(0.0, 1.0)
                with torch.inference_mode():
                    JND_matrix = estimator(X_unnormed).to(device)
            else:
                JND_matrix = None

            local_adv = local_advs[i * batch_size:i * batch_size + batch_size] if hybrid else None
            n_queries, x_adv = square_attack_linf(
                model,
                X,
                y,
                eps,
                epochs,
                p,
                metrics_path,
                targeted,
                loss_type,
                modality=modality,
                device=device,
                label_embeddings=image_text_dataset.labels,
                gamma=gamma,
                temperature=temperature,
                full_flag=full_flag,
                normalize_embeddings=normalize_embeddings,
                local_adv=local_adv,
                JND_matrix=JND_matrix,
                checkpoint_path=chunk_wip_path,
                checkpoint_every=checkpoint_every,
                use_amp=use_amp,
                metrics_save_every=metrics_save_every,
                logit_scale=logit_scale,
                margin_threshold=margin_threshold,
                init_strategy=audio_init_strategy,
            )
            norm_x_adv = norm(x_adv) if modality == 'vision' else x_adv
            norm_x_adv_model = norm_x_adv.unsqueeze(2) if modality == 'audio' and norm_x_adv.ndim == 4 and norm_x_adv.shape[1] == 3 else norm_x_adv
            gt_model = gt.unsqueeze(2) if modality == 'audio' and gt.ndim == 4 and gt.shape[1] == 3 else gt
            gt_embeddings = forward_model(
                model,
                gt_model.to(device),
                modality,
                normalize=normalize_embeddings,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            ).detach().float().cpu()
            embeds_t = forward_model(
                model,
                norm_x_adv_model.to(device),
                modality,
                normalize=normalize_embeddings,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            embeds_cpu = embeds_t.detach().float().cpu()
            classes = torch.from_numpy(cosine_logits_gpu(embeds_t, label_embeddings_norm)).argsort(
                dim=1, descending=True
            )

            x_adv_save = norm_x_adv.detach().cpu().clone()
            x_init_save = X.cpu().clone()

        chunk_gt_loss = criterion(gt_embeddings, Y.cpu(), dim=1)
        chunk_adv_loss = criterion(embeds_cpu, Y.cpu(), dim=1)
        chunk_final = (classes == y_id[:, None])[:, 0].cpu()

        chunk_payload = {
            'x_adv': x_adv_save,
            'x_init': x_init_save,
            'gt': gt.cpu().clone(),
            'gt_loss': chunk_gt_loss,
            'adv_loss': chunk_adv_loss,
            'end_iter': n_queries,
            'y_id': y_id.cpu(),
            'y_orig': y_orig.cpu(),
            'final': chunk_final,
        }
        if use_vocoded_audio:
            chunk_payload['wav_orig'] = X.cpu().clone()
            chunk_payload['wav_clean_voc'] = wav_clean_voc.detach().cpu().clone()
            chunk_payload['wav_adv'] = wav_adv.detach().cpu().clone()

        torch.save(chunk_payload, chunk_done_path)
        if chunk_wip_path.is_file():
            chunk_wip_path.unlink()

        X_advs.append(x_adv_save)
        X_inits.append(x_init_save)
        gts.append(gt.cpu().clone())
        gt_loss.append(chunk_gt_loss)
        adv_loss.append(chunk_adv_loss)
        end_iter.append(n_queries)
        print(chunk_final)
        y_ids.append(y_id.cpu())
        y_origs.append(y_orig.cpu())
        final.append(chunk_final)
        if use_vocoded_audio:
            wav_origs_all.append(X.cpu().clone())
            wav_clean_voc_all.append(wav_clean_voc.detach().cpu().clone())
            wav_advs_all.append(wav_adv.detach().cpu().clone())

        if i == (n_images // batch_size) - 1:
            break

    np.save(output_dir + 'x_advs', np.concatenate(X_advs))
    np.save(output_dir + 'x_inits', np.concatenate(X_inits))
    np.save(output_dir + 'gts', np.concatenate(gts))
    np.save(output_dir + 'gt_loss', np.concatenate(gt_loss))
    np.save(output_dir + 'adv_loss', np.concatenate(adv_loss))
    np.save(output_dir + 'end_iter', np.concatenate(end_iter))
    np.save(output_dir + 'y_ids', np.concatenate(y_ids))
    np.save(output_dir + 'y_origs', np.concatenate(y_origs))
    np.save(output_dir + 'final', np.concatenate(final))
    if use_vocoded_audio:
        np.save(output_dir + 'wav_origs', np.concatenate(wav_origs_all))
        np.save(output_dir + 'wav_clean_voc', np.concatenate(wav_clean_voc_all))
        np.save(output_dir + 'wav_advs', np.concatenate(wav_advs_all))

    gt_loss_avg = np.mean(np.concatenate(gt_loss))
    gt_loss_std = np.std(np.concatenate(gt_loss))
    adv_loss_avg = np.mean(np.concatenate(adv_loss))
    adv_loss_std = np.std(np.concatenate(adv_loss))

    print("Average organic alignment:", gt_loss_avg)
    print("Standard deviation of organic alignment:", gt_loss_std)
    print("Average adversarial alignment:", adv_loss_avg)
    print("Standard deviation of adversarial alignment:", adv_loss_std)

    results_path = out_path / 'results.txt'
    with open(results_path, 'w') as f:
        f.write(f"Average organic alignment: {gt_loss_avg}\n")
        f.write(f"Standard deviation of organic alignment: {gt_loss_std}\n")
        f.write(f"Average adversarial alignment: {adv_loss_avg}\n")
        f.write(f"Standard deviation of adversarial alignment: {adv_loss_std}\n")
    print(f"Saved metrics to {results_path}")


if __name__ == "__main__":
    main()
