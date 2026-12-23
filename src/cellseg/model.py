"""U-Net (Ronneberger, Fischer, Brox 2015) with padded convolutions and batch norm."""

import torch
import torch.nn.functional as F
from torch import nn


def double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class UNet(nn.Module):
    """Map images (batch, in_channels, H, W) to class scores (batch, num_classes, H, W).

    depth is the number of times the image is halved. The first level has base_width
    channels, and every level below it has twice as many as the level above.
    """

    def __init__(self, in_channels: int, num_classes: int, base_width: int, depth: int):
        super().__init__()
        self.depth = depth
        widths = [base_width * 2**level for level in range(depth)]
        inputs = [in_channels] + widths[:-1]

        self.encoders = nn.ModuleList(double_conv(i, w) for i, w in zip(inputs, widths))
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = double_conv(widths[-1], 2 * widths[-1])
        self.upsamplers = nn.ModuleList(
            nn.ConvTranspose2d(2 * w, w, kernel_size=2, stride=2) for w in reversed(widths)
        )
        self.decoders = nn.ModuleList(double_conv(2 * w, w) for w in reversed(widths))
        self.head = nn.Conv2d(base_width, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        # Each side must be divisible by 2**depth, or the skip connections do not fit.
        step = 2**self.depth
        x = F.pad(x, (0, -width % step, 0, -height % step), mode="reflect")

        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for upsampler, decoder, skip in zip(self.upsamplers, self.decoders, reversed(skips)):
            x = decoder(torch.cat([skip, upsampler(x)], dim=1))
        return self.head(x)[..., :height, :width]
