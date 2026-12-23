"""Train the U-Net. Every count, the learning rate and the seed must be given."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cellseg.data import NUM_CLASSES, TrainingCrops, load_samples, load_split
from cellseg.evaluate import choose_device, evaluate_model
from cellseg.losses import segmentation_loss
from cellseg.model import UNet


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive number")
    return value


def positive_float(text: str) -> float:
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"{text} is not a positive number")
    return value


def seed_number(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text} is negative")
    return value


def image_count(text: str) -> int | str:
    return text if text == "all" else positive_int(text)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    required = parser.add_argument_group("required, no defaults")
    required.add_argument("--epochs", type=positive_int, required=True)
    required.add_argument("--batch-size", type=positive_int, required=True)
    required.add_argument("--crop-size", type=positive_int, required=True, help="in pixels")
    required.add_argument("--learning-rate", type=positive_float, required=True)
    required.add_argument("--seed", type=seed_number, required=True)
    required.add_argument(
        "--max-train-images", type=image_count, required=True, help="a number, or 'all'"
    )
    required.add_argument(
        "--base-width", type=positive_int, required=True, help="channels of the first level"
    )
    required.add_argument(
        "--depth", type=positive_int, required=True, help="number of times the image is halved"
    )
    required.add_argument(
        "--split",
        choices=("official", "random"),
        required=True,
        help="the lists of the data set, or a split drawn from --seed",
    )
    required.add_argument("--run-dir", type=Path, required=True, help="must not exist yet")
    parser.add_argument("--data-dir", type=Path, default=Path("data/BBBC039"))
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if args.crop_size % 2**args.depth:
        parser.error(f"--crop-size must be divisible by 2**depth = {2**args.depth}")
    return args


def train_one_epoch(
    model: UNet, loader: DataLoader, optimiser: torch.optim.Optimizer, device: torch.device
) -> float:
    """Return the mean loss per crop."""
    model.train()
    total = 0.0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimiser.zero_grad()
        loss = segmentation_loss(model(images), targets)
        loss.backward()
        optimiser.step()
        total += loss.item() * len(images)
    return total / len(loader.dataset)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = choose_device(args.device)
    torch.manual_seed(args.seed)  # initial weights and the order of the training images

    split = load_split(args.data_dir, args.split, args.seed)
    training_names = split["training"]
    if args.max_train_images != "all":
        if args.max_train_images > len(training_names):
            raise SystemExit(f"--max-train-images: only {len(training_names)} are available")
        order = np.random.default_rng(args.seed).permutation(training_names)
        training_names = order[: args.max_train_images].tolist()
    training_samples = load_samples(args.data_dir, training_names)
    validation_samples = load_samples(args.data_dir, split["validation"])

    crops = TrainingCrops(training_samples, args.crop_size, args.seed)
    loader = DataLoader(crops, batch_size=args.batch_size, shuffle=True)
    model = UNet(1, NUM_CLASSES, args.base_width, args.depth).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    args.run_dir.mkdir(parents=True)
    config = {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()}
    config["device"] = device.type
    log = {"config": config, "training_images": training_names, "epochs": []}
    best_score = -1.0
    for epoch in range(1, args.epochs + 1):
        training_loss = train_one_epoch(model, loader, optimiser, device)
        validation, _ = evaluate_model(model, validation_samples, device)
        score = validation["object_f1_mean"]
        log["epochs"].append(
            {"epoch": epoch, "training_loss": training_loss, "validation": validation}
        )
        (args.run_dir / "log.json").write_text(json.dumps(log, indent=2) + "\n")
        if score > best_score:
            best_score = score
            torch.save(
                {"model": model.state_dict(), "config": config, "epoch": epoch},
                args.run_dir / "best.pt",
            )
        print(
            f"epoch {epoch}/{args.epochs}  training loss {training_loss:.4f}  "
            f"validation loss {validation['loss']:.4f}  validation object F1 {score:.4f}"
        )


if __name__ == "__main__":
    main()
