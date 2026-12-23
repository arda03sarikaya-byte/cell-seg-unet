import pytest
import torch
import torch.nn.functional as F

from cellseg.losses import cross_entropy, dice_loss, segmentation_loss
from cellseg.model import UNet


@pytest.mark.parametrize("size", [(64, 64), (52, 70)])
def test_output_has_one_score_per_class_and_pixel(size):
    model = UNet(in_channels=1, num_classes=3, base_width=4, depth=3)
    assert model(torch.zeros(2, 1, *size)).shape == (2, 3, *size)


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_depth_sets_the_number_of_levels(depth):
    model = UNet(in_channels=1, num_classes=3, base_width=2, depth=depth)
    assert len(model.encoders) == len(model.decoders) == depth
    assert model.bottleneck[0].out_channels == 2 * 2**depth


def test_cross_entropy_equals_the_pytorch_version():
    torch.manual_seed(0)
    logits, target = torch.randn(2, 3, 8, 8), torch.randint(0, 3, (2, 8, 8))
    assert cross_entropy(logits, target).item() == pytest.approx(
        F.cross_entropy(logits, target).item(), abs=1e-6
    )


def test_dice_loss_is_zero_for_a_perfect_and_high_for_a_wrong_prediction():
    target = torch.tensor([[0, 1, 2]]).repeat(30, 10)[None]
    perfect = 100.0 * F.one_hot(target, 3).permute(0, 3, 1, 2)
    assert dice_loss(perfect, target).item() == pytest.approx(0, abs=1e-5)
    assert dice_loss(perfect.roll(1, dims=1), target).item() > 0.99


def test_loss_goes_down_on_one_synthetic_batch():
    torch.manual_seed(0)
    target = torch.zeros(2, 32, 32, dtype=torch.long)
    target[:, 8:24, 8:24] = 2
    target[:, 10:22, 10:22] = 1
    images = (target > 0).float()[:, None] + 0.1 * torch.randn(2, 1, 32, 32)

    model = UNet(in_channels=1, num_classes=3, base_width=4, depth=2)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(30):
        optimiser.zero_grad()
        loss = segmentation_loss(model(images), target)
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]
