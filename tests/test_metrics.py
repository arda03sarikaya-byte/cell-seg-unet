import numpy as np
import pytest

from cellseg.metrics import (
    count_matches,
    f1_score,
    object_f1_scores,
    object_iou_matrix,
    pixel_dice,
    pixel_iou,
)


def test_dice_and_iou_on_known_masks():
    prediction = np.array([[1, 1, 0], [1, 0, 0]], dtype=bool)
    truth = np.array([[1, 1, 1], [0, 0, 0]], dtype=bool)
    # 2 shared pixels, 3 pixels in each mask, 4 pixels in the union
    assert pixel_dice(prediction, truth) == pytest.approx(4 / 6)
    assert pixel_iou(prediction, truth) == pytest.approx(2 / 4)


def test_dice_and_iou_on_empty_masks():
    empty, full = np.zeros((2, 2), dtype=bool), np.ones((2, 2), dtype=bool)
    assert pixel_dice(empty, empty) == pixel_iou(empty, empty) == 1.0
    assert pixel_dice(empty, full) == pixel_iou(empty, full) == 0.0


def one_correct_one_missed_one_split() -> tuple[np.ndarray, np.ndarray]:
    truth = np.zeros((12, 30), dtype=int)
    truth[1:11, 0:8] = 1
    truth[1:11, 10:18] = 2
    truth[1:11, 20:30] = 3
    prediction = np.zeros_like(truth)
    prediction[1:11, 0:8] = 7  # nucleus 1: correct, the label number does not matter
    # nucleus 2: missed
    prediction[1:11, 20:26] = 8  # nucleus 3: split into 60 % and 40 %
    prediction[1:11, 26:30] = 9
    return prediction, truth


def test_object_f1_with_one_missed_and_one_split_nucleus():
    prediction, truth = one_correct_one_missed_one_split()
    iou = object_iou_matrix(prediction, truth)
    assert iou == pytest.approx(np.array([[1, 0, 0], [0, 0, 0], [0, 0.6, 0.4]]))

    # At 0.5 the larger half still counts as a match; at 0.7 neither half does.
    assert count_matches(iou, 0.5) == (2, 1, 1)
    assert count_matches(iou, 0.7) == (1, 2, 2)
    scores = object_f1_scores([prediction], [truth])
    assert scores["0.50"] == pytest.approx(4 / 6)
    assert scores["0.70"] == pytest.approx(2 / 6)


def test_object_counts_are_summed_over_images():
    prediction, truth = one_correct_one_missed_one_split()
    empty = np.zeros_like(truth)
    # The second image adds three missed nuclei, the third image is empty in both.
    scores = object_f1_scores([prediction, empty, empty], [truth, truth, empty])
    assert scores["0.50"] == pytest.approx(f1_score(2, 1, 1 + 3))


def test_an_image_without_background_keeps_its_object():
    full = np.ones((4, 4), dtype=int)
    assert object_iou_matrix(full, full).tolist() == [[1.0]]


def test_thresholds_below_one_half_are_refused():
    with pytest.raises(ValueError):
        count_matches(np.ones((1, 1)), 0.4)
