from collections.abc import Iterable

import torch
import torch.nn as nn

from .metrics import SegmentationMetrics


class Evaluator:
    def __init__(
        self,
        model: nn.Module,
        num_classes: int,
        ignore_index: int,
        device: torch.device,
        criterion: nn.Module | None = None,
    ) -> None:
        self.model = model.to(device)
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.device = device
        self.criterion = criterion

    @torch.no_grad()
    def evaluate(self, dataloader: Iterable[tuple[torch.Tensor, torch.Tensor]]) -> dict:
        self.model.eval()
        metrics = SegmentationMetrics(self.num_classes, self.ignore_index)
        total_loss = 0.0
        num_loss_batches = 0
        num_batches = 0

        for images, masks in dataloader:
            num_batches += 1
            images = images.to(self.device)
            masks = masks.to(self.device)

            outputs = self.model(images)
            metrics.update(outputs, masks)

            if self.criterion is not None:
                loss = self.criterion(outputs, masks)
                total_loss += loss.item()
                num_loss_batches += 1

        if num_batches == 0:
            raise ValueError("Evaluation dataloader is empty")

        result = metrics.compute()
        result["per_class_iou"] = result["per_class_iou"].tolist()
        result["per_class_accuracy"] = result["per_class_accuracy"].tolist()
        result["mean_iou"] = float(result["mean_iou"].item())
        result["valid_pixels"] = int(metrics.confusion.sum().item())

        if self.criterion is not None:
            result["loss"] = (
                total_loss / num_loss_batches
                if num_loss_batches > 0
                else 0.0
            )

        return result


def load_model_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
) -> dict:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a state dictionary")

    for key in ("model_state", "model_state_dict", "state_dict"):
        if key in checkpoint:
            model.load_state_dict(checkpoint[key])
            return checkpoint

    try:
        model.load_state_dict(checkpoint)
        return {"model_state": checkpoint}
    except RuntimeError as exc:
        raise KeyError(
            "Checkpoint does not contain a recognized model state"
        ) from exc
