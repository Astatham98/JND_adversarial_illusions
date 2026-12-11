"""Utility to extract and save encoder embeddings from attack output folders.

Encodes saved attack tensors (``x_inits.npy``, ``x_advs.npy``, ``x_advs_*.npy``,
``gts.npy``, or vocoded audio ``wav_*.npy``) using a frozen multimodal encoder
(ImageBind, AudioCLIP, or OpenCLIP) and writes ``<stem>_embs.npy`` into the same
output folder.

For vocoded audio attack directories (where ``wav_origs.npy``, ``wav_clean_voc.npy``,
or ``wav_advs.npy`` are present), auto-discovery encodes the waveforms rather than
passing the directly attacked 64-bin AudioLDM mel-spectrograms (``x_inits.npy`` /
``x_advs.npy``) to the encoder.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from tqdm.auto import tqdm


DEFAULT_INPUT_NAMES = ("x_inits.npy", "x_advs.npy", "gts.npy")
DEFAULT_AUDIO_WAV_NAMES = ("wav_origs.npy", "wav_clean_voc.npy", "wav_advs.npy")


def _discover_input_files(out_dir: Path, modality: str) -> List[Path]:
    """Find standard attack output .npy files in ``out_dir``.

    In vocoded audio output directories (any ``wav_*.npy`` present), only waveform
    files (``wav_origs.npy``, ``wav_clean_voc.npy``, ``wav_advs.npy``, ``gts.npy``)
    are auto-discovered so 64-bin AudioLDM mel-spectrograms (``x_inits.npy``,
    ``x_advs.npy``) are not fed directly into ImageBind or AudioCLIP.
    """
    found: List[Path] = []
    seen = set()

    if modality == "audio":
        wav_paths = [out_dir / name for name in DEFAULT_AUDIO_WAV_NAMES if (out_dir / name).is_file()]
        if wav_paths:
            for p in wav_paths:
                found.append(p)
                seen.add(p.name)
            gts_path = out_dir / "gts.npy"
            if gts_path.is_file() and gts_path.name not in seen:
                found.append(gts_path)
                seen.add(gts_path.name)
            return found

    for name in DEFAULT_INPUT_NAMES:
        p = out_dir / name
        if p.is_file():
            found.append(p)
            seen.add(p.name)

    for p in sorted(out_dir.glob("x_advs_*.npy")):
        if not p.stem.endswith("_embs") and p.name not in seen:
            found.append(p)
            seen.add(p.name)

    return found


def _looks_like_audioldm_mel64(batch: torch.Tensor) -> bool:
    """Detect AudioLDM 64-bin log-mel tensors ([B, 1, 64, T] or [B, 64, T])."""
    return (
        (batch.ndim == 4 and batch.shape[1] == 1 and batch.shape[2] == 64)
        or (batch.ndim == 3 and batch.shape[1] == 64)
    )


_CLIP_IMG_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_IMG_STD = (0.26862954, 0.26130258, 0.27577711)


def _prepare_batch(
    batch_np: np.ndarray,
    *,
    modality: str,
    model_flag: str,
    device: str,
    audio_preprocessor: Optional[torch.nn.Module],
    clips_per_video: int,
    unnorm_vision: bool = False,
) -> torch.Tensor:
    batch = torch.from_numpy(np.asarray(batch_np)).float().to(device)
    if modality == "vision" and unnorm_vision:
        mean = torch.tensor(_CLIP_IMG_MEAN, device=batch.device, dtype=batch.dtype).view(1, -1, 1, 1)
        std = torch.tensor(_CLIP_IMG_STD, device=batch.device, dtype=batch.dtype).view(1, -1, 1, 1)
        batch = (batch * std) + mean
    elif modality == "audio":
        if _looks_like_audioldm_mel64(batch):
            raise ValueError(
                f"Input tensor has shape {tuple(batch.shape)}, which looks like an AudioLDM "
                "64-bin mel-spectrogram. With vocoded audio attacks, encode the vocoded "
                "waveforms (wav_advs.npy / wav_clean_voc.npy / wav_origs.npy) instead of "
                "passing the attacked mel-spectrogram directly to the encoder."
            )
        if batch.ndim == 4 and batch.shape[1] in (3, clips_per_video):
            batch = batch.unsqueeze(2)
        elif batch.ndim == 2:
            if audio_preprocessor is None:
                raise RuntimeError(
                    f"audio_preprocessor is required for 2D {model_flag!r} audio waveforms."
                )
            batch = audio_preprocessor(batch)
    return batch


def extract_and_save_embeddings(
    output_dir: str | Path,
    model_flag: str = "imagebind",
    modality: str = "vision",
    *,
    files: Optional[Sequence[str]] = None,
    batch_size: int = 32,
    normalize: bool = True,
    device: Optional[str] = None,
    model: Optional[torch.nn.Module] = None,
    audio_preprocessor: Optional[torch.nn.Module] = None,
    clips_per_video: int = 3,
    sample_rate: int = 16000,
    audioclip_sample_rate: int = 44100,
    unnorm_vision: bool = False,
    overwrite: bool = False,
    show_progress: bool = True,
) -> Dict[str, Path]:
    """Encode saved attack inputs in ``output_dir`` and save ``<stem>_embs.npy`` alongside them.

    Args:
        output_dir: Folder containing attack ``.npy`` outputs (e.g. ``x_inits.npy``, ``x_advs.npy``,
            or vocoded audio ``wav_*.npy``).
        model_flag: Encoder name passed to ``models.load_model`` (e.g. ``'imagebind'``, ``'audioclip'``).
        modality: Modality string passed to ``model.forward`` (``'vision'`` or ``'audio'``).
        files: Optional explicit list of filenames inside ``output_dir`` (or paths) to encode.
            If omitted, auto-discovers ``wav_origs.npy``, ``wav_clean_voc.npy``, ``wav_advs.npy``,
            and ``gts.npy`` for vocoded audio directories, or ``x_inits.npy``, ``x_advs.npy``,
            ``x_advs_*.npy``, and ``gts.npy`` otherwise.
        batch_size: Inference batch size.
        normalize: Whether to L2-normalize embeddings inside ``model.forward``.
        device: Target device (defaults to ``'cuda'`` if available, else ``'cpu'``).
        model: Optional preloaded model wrapper (skips ``models.load_model`` when provided).
        audio_preprocessor: Optional preloaded waveform-to-encoder-input preprocessor.
        clips_per_video: Clip count used if converting raw 16 kHz waveforms for ImageBind audio.
        sample_rate: Sample rate of saved 2D audio waveforms (default ``16000``).
        audioclip_sample_rate: Target sample rate for AudioCLIP audio (default ``44100``).
        overwrite: If False, skips files whose ``<stem>_embs.npy`` already exists.
        show_progress: Whether to display tqdm progress bars.

    Returns:
        Mapping from input file stem (e.g. ``'wav_advs'``) to the saved ``<stem>_embs.npy`` path.
    """
    out_dir = Path(output_dir)
    if not out_dir.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {out_dir}")

    if files is not None:
        input_paths = [Path(f) if Path(f).is_absolute() else out_dir / f for f in files]
    else:
        input_paths = _discover_input_files(out_dir, modality)

    if not input_paths:
        raise FileNotFoundError(f"No input .npy files found in {out_dir}")

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    loaded_model = model
    resolved_audio_preproc = audio_preprocessor
    saved: Dict[str, Path] = {}

    for in_path in input_paths:
        if not in_path.is_file():
            raise FileNotFoundError(f"Input file not found: {in_path}")
        if in_path.stem.endswith("_embs"):
            continue

        save_path = out_dir / f"{in_path.stem}_embs.npy"
        if save_path.is_file() and not overwrite:
            saved[in_path.stem] = save_path
            continue

        if loaded_model is None:
            from models import load_model

            loaded_model = load_model(model_flag, resolved_device)

        arr = np.load(in_path)
        if modality == "audio" and arr.ndim == 2 and resolved_audio_preproc is None:
            from audio_jnd import build_audio_encoder_preprocessor

            resolved_audio_preproc = build_audio_encoder_preprocessor(
                model_flag,
                sample_rate=sample_rate,
                clips_per_video=clips_per_video,
                audioclip_sample_rate=audioclip_sample_rate,
            ).to(resolved_device)

        embs_chunks: List[np.ndarray] = []
        n = arr.shape[0]
        starts = range(0, n, batch_size)
        iterator = tqdm(
            starts,
            desc=f"Encoding {in_path.name}",
            unit="batch",
            disable=not show_progress,
        )
        with torch.no_grad():
            for start in iterator:
                batch = _prepare_batch(
                    arr[start : start + batch_size],
                    modality=modality,
                    model_flag=model_flag,
                    device=resolved_device,
                    audio_preprocessor=resolved_audio_preproc,
                    clips_per_video=clips_per_video,
                    unnorm_vision=unnorm_vision,
                )
                emb = loaded_model.forward(batch, modality, normalize=normalize)
                embs_chunks.append(emb.detach().cpu().float().numpy())

        all_embs = np.concatenate(embs_chunks, axis=0)
        np.save(save_path, all_embs)
        saved[in_path.stem] = save_path

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract encoder embeddings from saved attack .npy files into the same folder."
    )
    parser.add_argument("--output_dir", required=True, help="Attack output directory containing .npy files")
    parser.add_argument("--model", default="imagebind", help="Model flag (e.g. imagebind, audioclip)")
    parser.add_argument("--modality", choices=["vision", "audio"], default="vision")
    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Optional specific .npy filenames in output_dir (default: auto-discover)",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--no_normalize", action="store_true", help="Disable embedding L2 normalization")
    parser.add_argument("--clips_per_video", type=int, default=3)
    parser.add_argument("--sample_rate", type=int, default=16000, help="Sample rate of saved audio waveforms")
    parser.add_argument(
        "--audioclip_sample_rate",
        type=int,
        default=44100,
        help="Target sample rate for AudioCLIP audio encoding",
    )
    parser.add_argument(
        "--unnorm",
        action="store_true",
        help="Unnormalize CLIP-normalized vision tensors back to [0, 1] before encoding (legacy pre-fix query_attack outputs only)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing *_embs.npy files")
    args = parser.parse_args()

    saved = extract_and_save_embeddings(
        output_dir=args.output_dir,
        model_flag=args.model,
        modality=args.modality,
        files=args.files,
        batch_size=args.batch_size,
        normalize=not args.no_normalize,
        clips_per_video=args.clips_per_video,
        sample_rate=args.sample_rate,
        audioclip_sample_rate=args.audioclip_sample_rate,
        unnorm_vision=args.unnorm,
        overwrite=args.overwrite,
    )
    for stem, path in saved.items():
        arr = np.load(path)
        print(f"Saved {stem}: {path} (shape={arr.shape}, dtype={arr.dtype})")


if __name__ == "__main__":
    main()
