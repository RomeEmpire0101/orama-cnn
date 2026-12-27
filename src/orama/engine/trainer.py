from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from .metrics import compute_iou


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: Optimizer,
        scheduler: LRScheduler | None,
        num_classes: int,
        ignore_index: int,
        device: torch.device,
        checkpoint_dir: Path,
        max_grad_norm: float | None = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.max_grad_norm = max_grad_norm

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.epoch = 0
        self.best_miou = 0.0

    def train_epoch(self) -> dict[str, float]:
        self.model.train()

        total_loss = 0.0
        total_miou = 0.0
        num_batches = 0

        for images, masks in self.train_loader:
            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(images)
            loss = self.criterion(outputs, masks)

            loss.backward()

            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm
                )

            self.optimizer.step()

            with torch.no_grad():
                _, miou = compute_iou(
                    outputs,
                    masks,
                    self.num_classes,
                    self.ignore_index,
                )

            total_loss += loss.item()
            total_miou += miou.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        avg_miou = total_miou / num_batches

        return {"loss": avg_loss, "miou": avg_miou}

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        self.model.eval()

        total_loss = 0.0
        total_miou = 0.0
        per_class_iou_sum = torch.zeros(
            self.num_classes,
            dtype=torch.float32,
            device=self.device,
        )
        num_batches = 0

        for images, masks in self.val_loader:
            images = images.to(self.device)
            masks = masks.to(self.device)

            outputs = self.model(images)
            loss = self.criterion(outputs, masks)

            per_class_iou, miou = compute_iou(
                outputs,
                masks,
                self.num_classes,
                self.ignore_index,
            )

            total_loss += loss.item()
            total_miou += miou.item()
            
            per_class_iou_sum += torch.nan_to_num(per_class_iou, nan=0.0)
            num_batches += 1

        avg_loss = total_loss / num_batches
        avg_miou = total_miou / num_batches
        avg_per_class_iou = (per_class_iou_sum / num_batches).tolist()

        return {
            "loss": avg_loss,
            "miou": avg_miou,
            "per_class_iou": avg_per_class_iou,
        }

    def train(self, num_epochs: int) -> None:
        for epoch in range(num_epochs):
            self.epoch = epoch

            train_metrics = self.train_epoch()

            val_metrics = self.validate()

            if self.scheduler is not None:
                self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]["lr"]

            print(
                f"Epoch {epoch + 1}/{num_epochs} | "
                f"LR: {current_lr:.6f} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Train mIoU: {train_metrics['miou']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val mIoU: {val_metrics['miou']:.4f}"
            )

            self.save_checkpoint("latest.pth")

            if val_metrics["miou"] > self.best_miou:
                self.best_miou = val_metrics["miou"]
                self.save_checkpoint("best.pth")
                print(f"  -> New best mIoU: {self.best_miou:.4f}")

    def save_checkpoint(self, filename: str) -> None:
        checkpoint = {
            "epoch": self.epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "best_miou": self.best_miou,
        }

        if self.scheduler is not None:
            checkpoint["scheduler_state"] = self.scheduler.state_dict()

        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)

    def load_checkpoint(self, filename: str) -> None:
        path = self.checkpoint_dir / filename

        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint["model_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.epoch = checkpoint["epoch"]
        self.best_miou = checkpoint["best_miou"]

        if self.scheduler is not None and "scheduler_state" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state"])
