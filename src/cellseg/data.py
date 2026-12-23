"""Load BBBC039, convert masks to and from the training target, and cut training crops.

Two mask formats are used in this project:
- instances: integer array, 0 = background, every other value = one nucleus
- classes:   integer array, 0 = background, 1 = nucleus interior, 2 = nucleus boundary
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image
from skimage.measure import label
from skimage.segmentation import expand_labels, find_boundaries
from torch.utils.data import Dataset

BACKGROUND, INTERIOR, BOUNDARY = 0, 1, 2
NUM_CLASSES = 3

# Annotations below this area are specks. Caicedo et al. use the same limit in their code.
MIN_NUCLEUS_AREA = 25
# A predicted boundary can be wider than the one-pixel boundary of the target.
BOUNDARY_GROWTH = 3


@dataclass(frozen=True)
class Sample:
    name: str
    image: np.ndarray  # float32, height x width
    instances: np.ndarray  # integer, height x width


def remove_small_objects(instances: np.ndarray) -> np.ndarray:
    areas = np.bincount(instances.ravel())
    return np.where(areas[instances] < MIN_NUCLEUS_AREA, 0, instances)


def decode_mask(png: np.ndarray) -> np.ndarray:
    """Turn a BBBC039 mask (height x width x RGBA) into instances.

    The first channel holds a colour, not an object number: many nuclei share one
    value, and only nuclei that touch are sure to have different values. An object is
    therefore a connected region of one value.
    """
    return remove_small_objects(label(png[..., 0]))


def instances_to_classes(instances: np.ndarray) -> np.ndarray:
    """Mark the outermost pixels of every nucleus as boundary, the rest as interior."""
    classes = np.where(instances > 0, INTERIOR, BACKGROUND)
    classes[find_boundaries(instances, connectivity=1, mode="inner")] = BOUNDARY
    return classes


def classes_to_instances(classes: np.ndarray) -> np.ndarray:
    """Label each connected interior region, then give it back its boundary pixels."""
    # connectivity=1 matches instances_to_classes: interiors of two touching nuclei
    # can meet at a corner, but never along an edge.
    interiors = label(classes == INTERIOR, connectivity=1)
    instances = expand_labels(interiors, distance=BOUNDARY_GROWTH)
    instances[classes == BACKGROUND] = 0
    return remove_small_objects(instances)


def normalise(image: np.ndarray) -> np.ndarray:
    """Scale one image so that its 1st and 99.8th intensity percentiles become 0 and 1."""
    low, high = np.percentile(image, (1, 99.8))
    return ((image - low) / max(high - low, 1)).astype(np.float32)


def load_samples(data_dir: Path, names: list[str]) -> list[Sample]:
    """Load the named images and masks into memory (the full data set is below 1 GB)."""
    samples = []
    for name in names:
        image = normalise(tifffile.imread(data_dir / "images" / f"{name}.tif"))
        with Image.open(data_dir / "masks" / f"{name}.png") as png:
            instances = decode_mask(np.asarray(png))
        if image.shape != instances.shape:
            raise ValueError(f"{name}: image {image.shape} and mask {instances.shape} differ")
        samples.append(Sample(name, image, instances))
    return samples


def random_split(names: list[str], seed: int) -> dict[str, list[str]]:
    """Split into 50 % training, 25 % validation, 25 % test, like the official lists."""
    # Sorting first makes the result independent of the order of the input.
    shuffled = np.random.default_rng(seed).permutation(sorted(names)).tolist()
    half, three_quarters = len(names) // 2, len(names) * 3 // 4
    return {
        "training": shuffled[:half],
        "validation": shuffled[half:three_quarters],
        "test": shuffled[three_quarters:],
    }


def load_split(data_dir: Path, kind: str, seed: int) -> dict[str, list[str]]:
    """Return image names per subset; the seed has no effect on the official split."""
    if kind == "random":
        return random_split([path.stem for path in (data_dir / "masks").glob("*.png")], seed)
    return {
        subset: [
            Path(line).stem
            for line in (data_dir / "metadata" / f"{subset}.txt").read_text().split()
        ]
        for subset in ("training", "validation", "test")
    }


def random_crop_and_flip(
    image: np.ndarray, classes: np.ndarray, crop_size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the same random crop and the same random flips to the image and its mask."""
    height, width = image.shape
    if crop_size > min(height, width):
        raise ValueError(f"crop size {crop_size} is larger than the image {image.shape}")
    top = rng.integers(height - crop_size + 1)
    left = rng.integers(width - crop_size + 1)
    window = np.s_[top : top + crop_size, left : left + crop_size]
    image, classes = image[window], classes[window]
    if rng.random() < 0.5:
        image, classes = np.flipud(image), np.flipud(classes)
    if rng.random() < 0.5:
        image, classes = np.fliplr(image), np.fliplr(classes)
    return image, classes


class TrainingCrops(Dataset):
    """One new random crop per image each time the image is requested."""

    def __init__(self, samples: list[Sample], crop_size: int, seed: int):
        self.images = [sample.image for sample in samples]
        self.classes = [instances_to_classes(sample.instances) for sample in samples]
        self.crop_size = crop_size
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, classes = random_crop_and_flip(
            self.images[index], self.classes[index], self.crop_size, self.rng
        )
        image_tensor = torch.tensor(image.copy(), dtype=torch.float32)
        return image_tensor[None], torch.tensor(classes.copy(), dtype=torch.long)
