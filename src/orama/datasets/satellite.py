
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class SatelliteDataset(Dataset):
    def __init__(
        self,
        image_dir: str | Path,
        mask_dir: str | Path,
        num_classes: int,
        label_mapping: dict[int, int] | None = None,
        transform: Callable | None = None,
        ignore_index: int = 255,
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.num_classes = num_classes
        self.label_mapping = label_mapping
        self.transform = transform
        self.ignore_index = ignore_index

        if num_classes < 1:
            raise ValueError("num_classes must be positive.")

        for directory in (self.image_dir, self.mask_dir):
            if not directory.is_dir():
                raise FileNotFoundError(f"Directory not found: {directory}")

        extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}

        images = {
            path.stem: path
            for path in self.image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in extensions
        }

        masks = {
            path.stem: path
            for path in self.mask_dir.iterdir()
            if path.is_file() and path.suffix.lower() in extensions
        }

        if not images:
            raise ValueError(f"No images found in {self.image_dir}")

        if images.keys() != masks.keys():
            missing_masks = sorted(images.keys() - masks.keys())
            missing_images = sorted(masks.keys() - images.keys())

            raise ValueError(
                f"Image-mask mismatch. Missing masks: {missing_masks}. "
                f"Missing images: {missing_images}."
            )

        self.samples = [
            (images[name], masks[name])
            for name in sorted(images)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_array = np.asarray(image, dtype=np.float32) / 255.0

        with Image.open(mask_path) as mask:
            mask_array = np.asarray(mask)

        if mask_array.ndim != 2:
            raise ValueError(f"Mask must be single channel: {mask_path}")

        if image_array.shape[:2] != mask_array.shape:
            raise ValueError(
                f"Image and mask dimensions do not match: "
                f"{image_path} and {mask_path}"
            )

        if self.label_mapping is not None:
            mapped_mask = np.full(
                mask_array.shape,
                self.ignore_index,
                dtype=np.int64,
            )

            for source_label, target_label in self.label_mapping.items():
                mapped_mask[mask_array == source_label] = target_label

            mask_array = mapped_mask

        mask_array = mask_array.astype(np.int64, copy=False)

        valid_labels = (
            (mask_array == self.ignore_index)
            | ((mask_array >= 0) & (mask_array < self.num_classes))
        )

        if not np.all(valid_labels):
            invalid_labels = np.unique(mask_array[~valid_labels]).tolist()
            raise ValueError(
                f"Invalid class labels in {mask_path}: {invalid_labels}"
            )

        image_tensor = torch.from_numpy(image_array.transpose(2, 0, 1))
        mask_tensor = torch.from_numpy(mask_array)

        if self.transform is not None:
            image_tensor, mask_tensor = self.transform(
                image_tensor,
                mask_tensor,
            )

        return image_tensor, mask_tensor
