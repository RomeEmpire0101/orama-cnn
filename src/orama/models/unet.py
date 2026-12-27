import torch
import torch.nn as nn

from .blocks import ConvBlock, UpBlock

class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 8,
        base_channels: int = 16,
        depth: int = 4,
        bilinear: bool = False
    ):
        super().__init__()

        if in_channels < 1:
            raise ValueError("in_channels must be positive")

        if num_classes < 1:
            raise ValueError("num_classes must be positive")

        if depth < 2:
            raise ValueError("U-net depth must be at least 2")

        if base_channels < 1:
            raise ValueError("base_channels must be positive")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.depth = depth

        channels = [
            base_channels * (2 ** level)
            for level in range(depth)
        ]

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2,
            ceil_mode=True
        )

        self.encoder = nn.ModuleList()
        previous_channels = in_channels

        for current_channels in channels:
            self.encoder.append(
                ConvBlock(previous_channels, current_channels)
            )
            previous_channels = current_channels

        self.bottleneck = ConvBlock(
            channels[-1],
            channels[-1] * 2
        )

        self.decoder = nn.ModuleList()
        previous_channels = channels[-1] * 2

        for skip_channels in reversed(channels):
            self.decoder.append(
                UpBlock(
                    in_channels=previous_channels,
                    skip_channels=skip_channels,
                    out_channels=skip_channels,
                    bilinear=bilinear
                )
            )
            previous_channels = skip_channels

        self.output = nn.Conv2d(
            base_channels,
            num_classes,
            kernel_size=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip_connections = []

        for encoder_block in self.encoder:
            x = encoder_block(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for decoder_block, skip in zip(
            self.decoder,
            reversed(skip_connections)
        ):
            x = decoder_block(x, skip)

        return self.output(x)
