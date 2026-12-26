
import pytest
import torch

from orama.models.unet import UNet


@pytest.mark.parametrize(
    "base_channels, depth",
    [
        (16, 4),
        (32, 4),
        (16, 3),
    ],
)
def test_output_shape(base_channels, depth):
    model = UNet(
        in_channels=3,
        num_classes=8,
        base_channels=base_channels,
        depth=depth,
    )

    images = torch.randn(2, 3, 256, 256)
    predictions = model(images)

    assert predictions.shape == (2, 8, 256, 256)


def test_odd_image_dimensions():
    model = UNet(
        in_channels=3,
        num_classes=8,
        base_channels=16,
    )

    images = torch.randn(1, 3, 255, 257)
    predictions = model(images)

    assert predictions.shape == (1, 8, 255, 257)


def test_gradient_computation():
    model = UNet(base_channels=16)

    images = torch.randn(2, 3, 128, 128)
    predictions = model(images)

    loss = predictions.mean()
    loss.backward()

    assert model.encoder[0].layers[0].weight.grad is not None


def test_invalid_depth():
    with pytest.raises(ValueError):
        UNet(depth=1)


def test_invalid_channels():
    with pytest.raises(ValueError):
        UNet(in_channels=0)

    with pytest.raises(ValueError):
        UNet(num_classes=0)


def test_bilinear_upsampling():
    model = UNet(
        base_channels=16,
        bilinear=True,
    )

    images = torch.randn(1, 3, 128, 128)
    predictions = model(images)

    assert predictions.shape == (1, 8, 128, 128)
