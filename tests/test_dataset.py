
import numpy as np
import pytest
import torch
from PIL import Image

from orama.datasets.satellite import SatelliteDataset
from orama.datasets.transforms import SegmentationTransform


def create_sample(
    image_dir,
    mask_dir,
    name="tile_001",
    image_shape=(32, 32),
    mask_shape=(32, 32),
    mask_values=None,
):
    image = np.random.randint(
        0, 256, (*image_shape, 3), dtype=np.uint8
    )

    mask = np.zeros(mask_shape, dtype=np.uint8)

    if mask_values is not None:
        mask.flat[:len(mask_values)] = mask_values

    Image.fromarray(image).save(image_dir / f"{name}.png")
    Image.fromarray(mask).save(mask_dir / f"{name}.png")


@pytest.fixture
def dataset_dirs(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"

    image_dir.mkdir()
    mask_dir.mkdir()

    return image_dir, mask_dir


def test_loads_image_and_mask(dataset_dirs):
    image_dir, mask_dir = dataset_dirs
    create_sample(image_dir, mask_dir)

    dataset = SatelliteDataset(image_dir, mask_dir, num_classes=8)

    image, mask = dataset[0]

    assert len(dataset) == 1
    assert image.shape == (3, 32, 32)
    assert mask.shape == (32, 32)
    assert image.dtype == torch.float32
    assert mask.dtype == torch.int64
    assert image.min() >= 0
    assert image.max() <= 1


def test_label_mapping(dataset_dirs):
    image_dir, mask_dir = dataset_dirs
    create_sample(
        image_dir,
        mask_dir,
        mask_values=[10, 20, 30, 99],
    )

    dataset = SatelliteDataset(
        image_dir,
        mask_dir,
        num_classes=3,
        label_mapping={10: 0, 20: 1, 30: 2},
    )

    _, mask = dataset[0]

    assert mask[0, 0].item() == 0
    assert mask[0, 1].item() == 1
    assert mask[0, 2].item() == 2
    assert mask[0, 3].item() == 255


def test_rejects_invalid_labels(dataset_dirs):
    image_dir, mask_dir = dataset_dirs
    create_sample(image_dir, mask_dir, mask_values=[0, 1, 9])

    dataset = SatelliteDataset(image_dir, mask_dir, num_classes=3)

    with pytest.raises(ValueError, match="Invalid class labels"):
        dataset[0]


def test_rejects_unmatched_files(dataset_dirs):
    image_dir, mask_dir = dataset_dirs
    create_sample(image_dir, mask_dir)

    (image_dir / "tile_002.png").write_bytes(b"placeholder")

    with pytest.raises(ValueError, match="Image-mask mismatch"):
        SatelliteDataset(image_dir, mask_dir, num_classes=8)


def test_rejects_multichannel_masks(dataset_dirs):
    image_dir, mask_dir = dataset_dirs
    create_sample(image_dir, mask_dir)

    rgb_mask = np.zeros((32, 32, 3), dtype=np.uint8)
    Image.fromarray(rgb_mask).save(mask_dir / "tile_001.png")

    dataset = SatelliteDataset(image_dir, mask_dir, num_classes=8)

    with pytest.raises(ValueError, match="single channel"):
        dataset[0]


def test_rejects_different_image_and_mask_dimensions(dataset_dirs):
    image_dir, mask_dir = dataset_dirs
    create_sample(
        image_dir,
        mask_dir,
        image_shape=(32, 32),
        mask_shape=(16, 16),
    )

    dataset = SatelliteDataset(image_dir, mask_dir, num_classes=8)

    with pytest.raises(ValueError, match="dimensions"):
        dataset[0]


def test_segmentation_transform_crop_padding_and_normalization():
    transform = SegmentationTransform(
        crop_size=(4, 4),
        mean=(0.5, 0.5, 0.5),
        std=(0.25, 0.25, 0.25),
        training=False,
        ignore_index=255,
    )
    image = torch.zeros(3, 2, 3)
    mask = torch.zeros(2, 3, dtype=torch.long)

    transformed_image, transformed_mask = transform(image, mask)

    assert transformed_image.shape == (3, 4, 4)
    assert transformed_mask.shape == (4, 4)
    assert transformed_mask.flatten()[-1].item() == 255
    assert torch.all(transformed_image == -2.0)
