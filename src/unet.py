"""U-Net for binary image segmentation, built from scratch in PyTorch.

Architecture (default = the tutorial model, depth 2, base 64 filters):

    input 3x128x128
      |
    [Encoder]  DoubleConv(64)  ----------------------------- skip c1 ---+
      | MaxPool 2x2                                                     |
    [Encoder]  DoubleConv(128) --------------- skip c2 ---+             |
      | MaxPool 2x2                                       |             |
    [Bottleneck] DoubleConv(256)                          |             |
      | UpSample 2x  + concat c2 -> DoubleConv(128) <-----+             |
      | UpSample 2x  + concat c1 -> DoubleConv(64)  <-------------------+
      |
    1x1 conv -> 1 channel (logits; sigmoid gives the mask probability)

The skip connections give the decoder the fine spatial detail lost by pooling,
which is what lets U-Net draw precise object boundaries.

`depth`, `base_filters`, `batch_norm`, `up_mode` and `dropout` are configurable,
which is used by the "change the layers" task.
"""

from typing import List

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """(Conv 3x3 'same' -> [BatchNorm] -> ReLU) x 2  - one U-Net level."""

    def __init__(self, in_ch: int, out_ch: int, batch_norm: bool = False, dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = []
        for i in range(2):
            layers.append(nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, kernel_size=3,
                                    padding=1, bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """Upsample x2, concatenate the encoder skip connection, then DoubleConv.

    up_mode="upsample"  -> nn.Upsample (like keras UpSampling2D, no weights; tutorial)
    up_mode="transpose" -> nn.ConvTranspose2d (learned upsampling, original U-Net paper)
    """

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, up_mode: str = "upsample",
                 batch_norm: bool = False, dropout: float = 0.0):
        super().__init__()
        if up_mode == "transpose":
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            up_ch = in_ch // 2
        elif up_mode == "upsample":
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            up_ch = in_ch
        else:
            raise ValueError("up_mode must be 'upsample' or 'transpose'")
        self.conv = DoubleConv(up_ch + skip_ch, out_ch, batch_norm, dropout)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)  # concatenate along the channel axis
        return self.conv(x)


class UNet(nn.Module):
    """Configurable U-Net.

    Args:
        in_channels:  3 for RGB images.
        out_channels: 1 for binary segmentation (object vs background).
        base_filters: filters at the first level; doubled at every level down.
        depth:        number of down-sampling steps (tutorial = 2).
        batch_norm:   add BatchNorm after each conv (faster, more stable training).
        up_mode:      "upsample" (tutorial) or "transpose".
        dropout:      Dropout2d in the bottleneck (helps on small datasets).
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_filters: int = 64,
                 depth: int = 2, batch_norm: bool = False, up_mode: str = "upsample",
                 dropout: float = 0.0):
        super().__init__()
        self.depth = depth
        filters = [base_filters * 2 ** i for i in range(depth + 1)]  # e.g. [64, 128, 256]

        # Encoder
        self.encoders = nn.ModuleList()
        ch = in_channels
        for f in filters[:-1]:
            self.encoders.append(DoubleConv(ch, f, batch_norm))
            ch = f
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = DoubleConv(filters[-2], filters[-1], batch_norm, dropout)

        # Decoder (mirrors the encoder)
        self.decoders = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            self.decoders.append(Up(filters[i + 1], filters[i], filters[i], up_mode, batch_norm))

        # 1x1 conv -> one logit per pixel
        self.head = nn.Conv2d(filters[0], out_channels, kernel_size=1)

    def forward(self, x):
        if x.shape[-1] % 2 ** self.depth or x.shape[-2] % 2 ** self.depth:
            raise ValueError(f"Image height/width must be divisible by {2 ** self.depth} "
                             f"for depth={self.depth}, got {tuple(x.shape[-2:])}")
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)       # c1, c2, ... saved for the skip connections
            x = self.pool(x)
        x = self.bottleneck(x)
        for dec, skip in zip(self.decoders, reversed(skips)):
            x = dec(x, skip)
        return self.head(x)       # logits; apply torch.sigmoid for probabilities


def build_unet(config: dict) -> UNet:
    """Create a U-Net from a dict of keyword arguments (used for checkpoints)."""
    return UNet(**config)
