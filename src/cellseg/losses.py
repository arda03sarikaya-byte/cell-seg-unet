"""Training loss: cross-entropy plus Dice loss.

logits: (batch, classes, H, W), raw class scores
target: (batch, H, W), the correct class of each pixel
"""

import torch
import torch.nn.functional as F


def cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean over all pixels of -log(probability given to the correct class)."""
    log_probabilities = F.log_softmax(logits, dim=1)
    return -log_probabilities.gather(1, target[:, None]).mean()


def dice_loss(logits: torch.Tensor, target: torch.Tensor, epsilon: float = 1.0) -> torch.Tensor:
    """1 - Dice, computed per class over the whole batch and then averaged over classes.

    epsilon keeps the ratio defined when a class is absent from the batch.
    """
    probabilities = F.softmax(logits, dim=1)
    one_hot = F.one_hot(target, num_classes=logits.shape[1]).permute(0, 3, 1, 2)
    overlap = (probabilities * one_hot).sum(dim=(0, 2, 3))
    total = probabilities.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    return 1 - ((2 * overlap + epsilon) / (total + epsilon)).mean()


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return cross_entropy(logits, target) + dice_loss(logits, target)
