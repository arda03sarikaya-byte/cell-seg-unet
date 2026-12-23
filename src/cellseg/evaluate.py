"""Evaluate a checkpoint on the test split and draw example panels."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from skimage.color import label2rgb

from cellseg.data import (
    BACKGROUND,
    NUM_CLASSES,
    Sample,
    classes_to_instances,
    instances_to_classes,
    load_samples,
    load_split,
)
from cellseg.losses import segmentation_loss
from cellseg.metrics import object_f1_scores, pixel_dice, pixel_iou
from cellseg.model import UNet

matplotlib.use("Agg")  # draw to files, never to a window
import matplotlib.pyplot as plt  # noqa: E402


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.inference_mode()
def evaluate_model(
    model: UNet, samples: list[Sample], device: torch.device
) -> tuple[dict, list[np.ndarray]]:
    """Return the metrics over all samples and the predicted instances of each sample."""
    model.eval()
    losses, foregrounds, predictions = [], [], []
    for sample in samples:
        logits = model(torch.from_numpy(sample.image)[None, None].to(device))
        target = torch.from_numpy(instances_to_classes(sample.instances))[None].to(device)
        losses.append(segmentation_loss(logits, target).item())
        classes = logits.argmax(dim=1)[0].cpu().numpy()
        foregrounds.append(classes != BACKGROUND)
        predictions.append(classes_to_instances(classes))

    truths = [sample.instances for sample in samples]
    predicted_pixels = np.concatenate([foreground.ravel() for foreground in foregrounds])
    true_pixels = np.concatenate([truth.ravel() > 0 for truth in truths])
    f1_scores = object_f1_scores(predictions, truths)
    metrics = {
        "loss": float(np.mean(losses)),
        "pixel_dice": pixel_dice(predicted_pixels, true_pixels),
        "pixel_iou": pixel_iou(predicted_pixels, true_pixels),
        "object_f1": f1_scores,
        "object_f1_mean": float(np.mean(list(f1_scores.values()))),
    }
    return metrics, predictions


def save_panel(sample: Sample, prediction: np.ndarray, path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
    axes[0].imshow(sample.image, cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(label2rgb(sample.instances, bg_label=0))
    axes[2].imshow(label2rgb(prediction, bg_label=0))
    for axis, title in zip(axes, ("Image", "Ground truth", "Prediction")):
        axis.set_title(title)
        axis.axis("off")
    figure.savefig(path, dpi=120)
    plt.close(figure)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="must not exist yet")
    parser.add_argument(
        "--panels", type=int, required=True, help="number of test images to draw, in list order"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/BBBC039"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if args.panels < 0:
        parser.error("argument --panels: must not be negative")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = UNet(1, NUM_CLASSES, config["base_width"], config["depth"]).to(device)
    model.load_state_dict(checkpoint["model"])

    # The checkpoint records its split, so that no training image can enter the test set.
    names = load_split(args.data_dir, config["split"], config["seed"])["test"]
    samples = load_samples(args.data_dir, names)
    metrics, predictions = evaluate_model(model, samples, device)

    args.out_dir.mkdir(parents=True)
    report = {
        "test_images": len(samples),
        "checkpoint_epoch": checkpoint["epoch"],
        "config": config,
        "metrics": metrics,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    for sample, prediction in list(zip(samples, predictions))[: args.panels]:
        save_panel(sample, prediction, args.out_dir / f"{sample.name}.png")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
