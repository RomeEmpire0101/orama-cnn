import torch


def compute_iou(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-class IoU and mean IoU for semantic segmentation.

    Args:
        predictions: Predicted class indices (B, H, W) or logits (B, C, H, W)
        targets: Ground truth class indices (B, H, W)
        num_classes: Number of classes
        ignore_index: Class index to ignore in metric computation

    Returns:
        per_class_iou: IoU for each class (num_classes,)
        mean_iou: Mean IoU across valid classes
    """
    if predictions.ndim == 4:
        predictions = predictions.argmax(dim=1)

    if predictions.shape != targets.shape:
        raise ValueError(
            f"Shape mismatch: predictions {predictions.shape}, "
            f"targets {targets.shape}"
        )

    valid_mask = targets != ignore_index
    predictions = predictions[valid_mask]
    targets = targets[valid_mask]

    per_class_iou = torch.zeros(num_classes, dtype=torch.float32, device=predictions.device)
    
    for cls in range(num_classes):
        pred_cls = predictions == cls
        target_cls = targets == cls

        intersection = (pred_cls & target_cls).sum().float()
        union = (pred_cls | target_cls).sum().float()

        if union > 0:
            per_class_iou[cls] = intersection / union
        else:
            per_class_iou[cls] = float('nan')

    valid_ious = per_class_iou[~torch.isnan(per_class_iou)]
    mean_iou = valid_ious.mean() if len(valid_ious) > 0 else torch.tensor(0.0)

    return per_class_iou, mean_iou
