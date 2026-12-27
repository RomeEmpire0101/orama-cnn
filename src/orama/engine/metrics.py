import torch


class SegmentationMetrics:
    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
    ) -> None:
        if num_classes < 1:
            raise ValueError("num_classes must be positive")

        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion = torch.zeros(
            (num_classes, num_classes),
            dtype=torch.long,
        )

    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        if predictions.ndim == 4:
            predictions = predictions.argmax(dim=1)
        elif predictions.ndim != 3:
            raise ValueError(
                "predictions must have shape (B, C, H, W) or (B, H, W)"
            )

        if predictions.shape != targets.shape:
            raise ValueError(
                f"Shape mismatch: predictions {predictions.shape}, "
                f"targets {targets.shape}"
            )

        if targets.ndim != 3:
            raise ValueError("targets must have shape (B, H, W)")

        valid_mask = targets != self.ignore_index
        if not torch.any(valid_mask):
            return

        valid_targets = targets[valid_mask]
        valid_predictions = predictions[valid_mask]

        if torch.any(valid_targets < 0) or torch.any(
            valid_targets >= self.num_classes
        ):
            raise ValueError("targets contain a class outside num_classes")
        if torch.any(valid_predictions < 0) or torch.any(
            valid_predictions >= self.num_classes
        ):
            raise ValueError("predictions contain a class outside num_classes")

        indices = (
            valid_targets * self.num_classes + valid_predictions
        ).to(dtype=torch.long)
        batch_confusion = torch.bincount(
            indices.cpu().flatten(),
            minlength=self.num_classes * self.num_classes,
        ).reshape(self.num_classes, self.num_classes)
        self.confusion += batch_confusion

    def compute(self) -> dict[str, torch.Tensor | float | list[float]]:
        true_positive = self.confusion.diagonal()
        target_counts = self.confusion.sum(dim=1)
        predicted_counts = self.confusion.sum(dim=0)

        union = target_counts + predicted_counts - true_positive
        per_class_iou = torch.where(
            union > 0,
            true_positive.to(torch.float32) / union,
            torch.full_like(true_positive, torch.nan, dtype=torch.float32),
        )
        present_iou = per_class_iou[~torch.isnan(per_class_iou)]
        mean_iou = (
            present_iou.mean()
            if present_iou.numel() > 0
            else torch.tensor(0.0)
        )

        valid_pixels = int(target_counts.sum().item())
        pixel_accuracy = (
            float(true_positive.sum().item()) / valid_pixels
            if valid_pixels > 0
            else 0.0
        )

        per_class_accuracy = torch.where(
            target_counts > 0,
            true_positive.to(torch.float32) / target_counts,
            torch.full_like(true_positive, torch.nan, dtype=torch.float32),
        )
        present_accuracy = per_class_accuracy[
            ~torch.isnan(per_class_accuracy)
        ]
        mean_class_accuracy = (
            present_accuracy.mean().item()
            if present_accuracy.numel() > 0
            else 0.0
        )

        return {
            "per_class_iou": per_class_iou,
            "mean_iou": mean_iou,
            "per_class_accuracy": per_class_accuracy,
            "mean_class_accuracy": mean_class_accuracy,
            "pixel_accuracy": pixel_accuracy,
        }


def compute_iou(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> tuple[torch.Tensor, torch.Tensor]:
    metrics = SegmentationMetrics(num_classes, ignore_index)
    metrics.update(predictions, targets)
    result = metrics.compute()
    per_class_iou = result["per_class_iou"]
    mean_iou = result["mean_iou"]
    assert isinstance(per_class_iou, torch.Tensor)
    assert isinstance(mean_iou, torch.Tensor)
    return (
        per_class_iou.to(predictions.device),
        mean_iou.to(predictions.device),
    )
