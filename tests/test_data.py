import numpy as np
import pytest

from cellseg.data import (
    BACKGROUND,
    BOUNDARY,
    INTERIOR,
    classes_to_instances,
    decode_mask,
    instances_to_classes,
    load_split,
    random_crop_and_flip,
    random_split,
)


def png_with_two_touching_nuclei() -> np.ndarray:
    """Two touching 6 x 6 squares with colours 1 and 2, a far one with colour 1, a speck."""
    png = np.zeros((20, 24, 4), dtype=np.uint8)
    png[2:8, 2:8, 0] = 1
    png[2:8, 8:14, 0] = 2
    png[12:18, 16:22, 0] = 1
    png[18, 2, 0] = 3
    return png


def test_decode_mask_separates_nuclei_and_drops_specks():
    instances = decode_mask(png_with_two_touching_nuclei())
    assert len(np.unique(instances)) == 4  # background and three nuclei
    assert instances[4, 7] != instances[4, 8]  # touching, different colours
    assert instances[4, 4] != instances[14, 18]  # same colour, not connected
    assert instances[18, 2] == 0


def test_instances_to_classes_on_a_hand_made_mask():
    instances = np.zeros((6, 7), dtype=int)
    instances[1:5, 1:4] = 1
    instances[1:5, 4:6] = 2
    b, i = BOUNDARY, INTERIOR
    expected = [
        [0, 0, 0, 0, 0, 0, 0],
        [0, b, b, b, b, b, 0],
        [0, b, i, b, b, b, 0],
        [0, b, i, b, b, b, 0],
        [0, b, b, b, b, b, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ]
    assert instances_to_classes(instances).tolist() == expected


def test_touching_nuclei_survive_the_round_trip_through_classes():
    instances = decode_mask(png_with_two_touching_nuclei())
    restored = classes_to_instances(instances_to_classes(instances))
    pairs = set(zip(instances.ravel().tolist(), restored.ravel().tolist()))
    assert len(pairs) == 4  # a one-to-one relation between old and new labels
    assert (BACKGROUND, 0) in pairs


def test_augmentation_keeps_image_and_mask_aligned():
    # The mask is a function of the image, so any misalignment breaks the relation.
    image = np.arange(30 * 40, dtype=np.float32).reshape(30, 40)
    classes = image.astype(int) % 3
    rng = np.random.default_rng(0)
    corners = set()
    for _ in range(50):
        crop, crop_classes = random_crop_and_flip(image, classes, 16, rng)
        assert crop.shape == crop_classes.shape == (16, 16)
        assert np.array_equal(crop_classes, crop.astype(int) % 3)
        corners.add((crop[0, 0] < crop[-1, 0], crop[0, 0] < crop[0, -1]))
    assert len(corners) == 4  # all combinations of the two flips occurred


def test_crop_larger_than_the_image_is_refused():
    with pytest.raises(ValueError, match="larger than the image"):
        random_crop_and_flip(
            np.zeros((8, 8)), np.zeros((8, 8), int), 16, np.random.default_rng(0)
        )


def test_random_split_is_deterministic_and_disjoint():
    names = [f"image_{number}" for number in range(20)]
    split = random_split(names, seed=3)
    assert split == random_split(names[::-1], seed=3)
    assert split != random_split(names, seed=4)
    assert [len(split[key]) for key in ("training", "validation", "test")] == [10, 5, 5]
    assert sorted(sum(split.values(), [])) == sorted(names)


def test_official_split_reads_the_lists(tmp_path):
    (tmp_path / "metadata").mkdir()
    for subset in ("training", "validation", "test"):
        (tmp_path / "metadata" / f"{subset}.txt").write_text(f"{subset}_1.png\n{subset}_2.png\n")
    split = load_split(tmp_path, "official", seed=0)
    assert split["validation"] == ["validation_1", "validation_2"]
