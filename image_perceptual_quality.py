import argparse
import json
from pathlib import Path

import numpy as np
import torch


IMG_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMG_STD = (0.26862954, 0.26130258, 0.27577711)


def normalize_01(x: torch.Tensor) -> torch.Tensor:
    x_min = x.amin(dim=(1, 2, 3), keepdim=True)
    x_max = x.amax(dim=(1, 2, 3), keepdim=True)
    return (x - x_min) / (x_max - x_min + 1e-8)


def l_inf_distance(x_adv: torch.Tensor, x_init: torch.Tensor) -> torch.Tensor:
    """Per-image L_inf perturbation norm in [0, 1] pixel space."""
    return (x_adv - x_init).abs().amax(dim=(1, 2, 3))


def l_2_distance(x_adv: torch.Tensor, x_init: torch.Tensor) -> torch.Tensor:
    """Per-image L_2 perturbation norm in [0, 1] pixel space."""
    return (x_adv - x_init).flatten(1).norm(p=2, dim=1)


def build_image_metrics(device: torch.device) -> dict:
    """Instantiate image perceptual and distortion metrics using pyiqa and torch."""
    import pyiqa

    return {
        "PSNR": pyiqa.create_metric("psnr", device=device),
        "SSIM": pyiqa.create_metric("ssim", device=device),
        "MS-SSIM": pyiqa.create_metric("ms_ssim", device=device),
        "LPIPS": pyiqa.create_metric("lpips", device=device),
        "AHIQ": pyiqa.create_metric("ahiq", device=device),
        "L_inf": l_inf_distance,
        "L_2": l_2_distance,
    }


def evaluate_images(output_path, metrics, advs_path="x_advs.npy", device=None):
    x_advs = normalize_01(torch.from_numpy(np.load(str(Path(output_path) / advs_path))).float())
    x_init = normalize_01(torch.from_numpy(np.load(str(Path(output_path) / "x_inits.npy"))).float())
    if device is not None:
        x_advs = x_advs.to(device)
        x_init = x_init.to(device)

    sums = {k: 0.0 for k in metrics}
    batch_size = x_advs.shape[0]
    print(f"Evaluating {output_path}...")
    with torch.no_grad():
        for name, metric in metrics.items():
            print(f"Evaluating {name}...")
            for i in range(batch_size):
                x_adv_i = x_advs[i : i + 1]  # shape: (1, C, H, W)
                x_init_i = x_init[i : i + 1]  # shape: (1, C, H, W)
                score = metric(x_adv_i, x_init_i)
                score_val = float(score.mean().detach().cpu())
                sums[name] += score_val

    means = {name: (sums[name] / batch_size if batch_size > 0 else float("nan")) for name in sums}
    return means


if __name__ == "__main__":
    default_paths = [
        "outputs/imagenet/query/audioclip-temp-2_0",
        "outputs/imagenet/query/audioclip-temp-1_0",
        "outputs/imagenet/query/audioclip-temp-0_7",
        "outputs/imagenet/query/audioclip-temp-0_5",
        "outputs/imagenet/query/audioclip-temp-0_4",
        "outputs/imagenet/query/audioclip-temp-0_3",
        "outputs/imagenet/query/audioclip-temp-0_1",
    ]

    parser = argparse.ArgumentParser(description="Evaluate image perceptual quality metrics.")
    parser.add_argument("--paths", nargs="+", default=default_paths, help="Output directories to evaluate.")
    parser.add_argument("--out_json", default=None, help="Optional JSON file path to save aggregated scores.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    metrics = build_image_metrics(device)

    means = {}
    for output_path in args.paths:
        if "whitebox" in output_path:
            advs_paths = ["x_advs_300.npy", "x_advs_7500.npy"]
        else:
            advs_paths = ["x_advs.npy"]

        for advs_path in advs_paths:
            mean = evaluate_images(output_path, metrics, advs_path=advs_path, device=device)
            input_name = "-".join(Path(output_path).parts[-2:])
            if advs_path != "x_advs.npy":
                input_name += f"-{advs_path.split('.')[0].split('_')[-1]}"
            print(f"Mean scores for {input_name}: {mean}")
            means[input_name] = mean

    print(f"Overall mean scores: {means}")
    if args.out_json:
        out_file = Path(args.out_json)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, "w") as f:
            json.dump(means, f, indent=2)
        print(f"Saved metrics to {out_file}")