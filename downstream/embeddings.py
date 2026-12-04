"""Utility to extract and save encoder embeddings from attack output folders.

Encodes saved attack tensors (``x_inits.npy``, ``x_advs.npy``, ``x_advs_*.npy``,
``gts.npy``, or audio ``wav_*.npy``) using a frozen multimodal encoder (ImageBind,
AudioCLIP, or OpenCLIP) and writes ``<stem>_embs.npy`` into the same output folder.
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
    """Find standard attack output .npy files in ``out_dir``."""
    found: List[Path] = []
    seen = set()

    for name in DEFAULT_INPUT_NAMES:
        p = out_dir / name
        if p.is_file():
            found.append(p)
            seen.add(p.name)

    for p in sorted(out_dir.glob("x_advs_*.npy")):
        if not p.stem.endswith("_embs") and p.name not in seen:
            found.append(p)
            seen.add(p.name)

    if modality == "audio":
        for name in DEFAULT_AUDIO_WAV_NAMES:
            p = out_dir / name
            if p.is_file() and p.name not in seen:
                found.append(p)
                seen.add(p.name)

    return found


def _prepare_batch(
    batch_np: np.ndarray,
    *,
    modality: str,
    model_flag: str,
    device: str,
    kaldi_mel: Optional[torch.nn.Module],
    clips_per_video: int,
) -> torch.Tensor:
    batch = torch.from_numpy(np.asarray(batch_np)).float().to(device)
    if modality == "audio":
        if batch.ndim == 4 and batch.shape[1] in (3, clips_per_video):
            batch = batch.unsqueeze(2)
        elif batch.ndim == 2 and model_flag == "imagebind":
            if kaldi_mel is None:
                raise RuntimeError("kaldi_mel extractor is required for 2D ImageBind waveforms.")
            batch = kaldi_mel(batch)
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
    clips_per_video: int = 3,
    overwrite: bool = False,
    show_progress: bool = True,
) -> Dict[str, Path]:
    """Encode saved attack inputs in ``output_dir`` and save ``<stem>_embs.npy`` alongside them.

    Args:
        output_dir: Folder containing attack ``.npy`` outputs (e.g. ``x_inits.npy``, ``x_advs.npy``).
        model_flag: Encoder name passed to ``models.load_model`` (e.g. ``'imagebind'``, ``'audioclip'``).
        modality: Modality string passed to ``model.forward`` (``'vision'`` or ``'audio'``).
        files: Optional explicit list of filenames inside ``output_dir`` (or paths) to encode.
            If omitted, auto-discovers ``x_inits.npy``, ``x_advs.npy``, ``x_advs_*.npy``,
            ``gts.npy``, and (for audio) ``wav_*.npy``.
        batch_size: Inference batch size.
        normalize: Whether to L2-normalize embeddings inside ``model.forward``.
        device: Target device (defaults to ``'cuda'`` if available, else ``'cpu'``).
        model: Optional preloaded model wrapper (skips ``models.load_model`` when provided).
        clips_per_video: Clip count used if converting raw 16 kHz waveforms for ImageBind audio.
        overwrite: If False, skips files whose ``<stem>_embs.npy`` already exists.
        show_progress: Whether to display tqdm progress bars.

    Returns:
        Mapping from input file stem (e.g. ``'x_advs'``) to the saved ``<stem>_embs.npy`` path.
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
    kaldi_mel = None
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
        if modality == "audio" and arr.ndim == 2 and model_flag == "imagebind" and kaldi_mel is None:
            from audio_jnd import ImageBindKaldiMelGPU

            kaldi_mel = ImageBindKaldiMelGPU(
                sample_rate=16000,
                clips_per_video=clips_per_video,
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
                    kaldi_mel=kaldi_mel,
                    clips_per_video=clips_per_video,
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
        overwrite=args.overwrite,
    )
    for stem, path in saved.items():
        arr = np.load(path)
        print(f"Saved {stem}: {path} (shape={arr.shape}, dtype={arr.dtype})")


if __name__ == "__main__":
    main()
