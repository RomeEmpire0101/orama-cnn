import torch
import torch.nn.functional as F


class SegmentationTransform:
    def __init__(
        self,
        crop_size: int | tuple[int, int] | None = None,
        mean: tuple[float, float, float] | None = None,
        std: tuple[float, float, float] | None = None,
        training: bool = True,
        ignore_index: int = 255,
    ):
        if (mean is None) != (std is None):
            raise ValueError("mean and std must be provided together")

        if mean is not None and (len(mean) != 3 or len(std) != 3):
            raise ValueError(
                "Normalization statistics must have three channels"
            )

        if std is not None and any(value <= 0 for value in std):
            raise ValueError("standard deviations must be positive")

        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)

        if crop_size is not None and (
            len(crop_size) != 2 or any(size < 1 for size in crop_size)
        ):
            raise ValueError("crop_size must contain 2 positive dimensions")

        self.crop_size = crop_size
        self.training = training
        self.ignore_index = ignore_index
        self.mean = (
            torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
            if mean is not None
            else None
        )
        self.std = (
            torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
            if std is not None
            else None
        )

    def __call__(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if image.ndim != 3 or image.shape[0] != 3:
            raise ValueError("Image must have shape (3, height, width).")

        if mask.ndim != 2 or image.shape[1:] != mask.shape:
            raise ValueError("Image and mask dimensions must match")

        if self.crop_size is not None:
            target_height, target_width = self.crop_size
            height, width = mask.shape
            pad_height = max(0, target_height - height)
            pad_width = max(0, target_width - width)

            if pad_height or pad_width:
                image = F.pad(
                    image,
                    (0, pad_width, 0, pad_height),
                    mode="replicate",
                )
                mask = F.pad(
                    mask,
                    (0, pad_width, 0, pad_height),
                    mode="constant",
                    value=self.ignore_index,
                )

            height, width = mask.shape
            if self.training:
                top = torch.randint(height - target_height + 1, ()).item()
                left = torch.randint(width - target_width + 1, ()).item()
            else:
                top = (height - target_height) // 2
                left = (width - target_width) // 2

            image = image[
                :,
                top:top + target_height,
                left:left + target_width,
            ]
            mask = mask[
                top:top + target_height,
                left:left + target_width,
            ]

        if self.training:
            if torch.rand(()) < 0.5:
                image = image.flip(-1)
                mask = mask.flip(-1)

            if torch.rand(()) < 0.5:
                image = image.flip(-2)
                mask = mask.flip(-2)

        if self.mean is not None:
            image = (
                image - self.mean.to(image.device)
            ) / self.std.to(image.device)

        return image, mask

