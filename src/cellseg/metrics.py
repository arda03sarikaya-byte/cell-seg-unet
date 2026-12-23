"""Pixel metrics (Dice, IoU) and the object-level F1 score of Caicedo et al. 2019."""

import numpy as np

# 0.50, 0.55, ..., 0.95, as in the evaluation code of Caicedo et al.
IOU_THRESHOLDS = tuple(percent / 100 for percent in range(50, 100, 5))


def pixel_dice(prediction: np.ndarray, truth: np.ndarray) -> float:
    """2 |A and B| / (|A| + |B|) for two boolean masks; 1 if both are empty."""
    total = prediction.sum() + truth.sum()
    return float(2 * (prediction & truth).sum() / total) if total else 1.0


def pixel_iou(prediction: np.ndarray, truth: np.ndarray) -> float:
    """|A and B| / |A or B| for two boolean masks; 1 if both are empty."""
    union = (prediction | truth).sum()
    return float((prediction & truth).sum() / union) if union else 1.0


def object_iou_matrix(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """IoU of every true object (rows) with every predicted object (columns)."""
    true_ids, true_index = np.unique(truth.ravel(), return_inverse=True)
    predicted_ids, predicted_index = np.unique(prediction.ravel(), return_inverse=True)

    # Each pixel votes for one (true object, predicted object) pair.
    shape = (len(true_ids), len(predicted_ids))
    pairs = true_index * shape[1] + predicted_index
    intersection = np.bincount(pairs, minlength=shape[0] * shape[1]).reshape(shape)

    true_areas = intersection.sum(axis=1, keepdims=True)
    predicted_areas = intersection.sum(axis=0, keepdims=True)
    iou = intersection / (true_areas + predicted_areas - intersection)
    return iou[true_ids != 0][:, predicted_ids != 0]


def count_matches(iou: np.ndarray, threshold: float) -> tuple[int, int, int]:
    """Return true positives, false positives and false negatives at one IoU threshold."""
    # Two objects that do not overlap each other cannot both cover more than half of a
    # third one, so above 0.5 every match is one-to-one without a matching algorithm.
    if threshold < 0.5:
        raise ValueError("the IoU threshold must be at least 0.5")
    matches = int((iou > threshold).sum())
    return matches, iou.shape[1] - matches, iou.shape[0] - matches


def f1_score(true_positives: int, false_positives: int, false_negatives: int) -> float:
    total = 2 * true_positives + false_positives + false_negatives
    return 2 * true_positives / total if total else 1.0


def object_f1_scores(
    predictions: list[np.ndarray], truths: list[np.ndarray]
) -> dict[str, float]:
    """F1 at every IoU threshold, with the object counts summed over all images."""
    matrices = [object_iou_matrix(p, t) for p, t in zip(predictions, truths, strict=True)]
    scores = {}
    for threshold in IOU_THRESHOLDS:
        counts = np.sum([count_matches(iou, threshold) for iou in matrices], axis=0)
        scores[f"{threshold:.2f}"] = f1_score(*counts.tolist())
    return scores
