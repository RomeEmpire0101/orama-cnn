import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from orama.engine import Trainer, compute_iou


class DummyModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.conv = nn.Conv2d(3, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


@pytest.fixture
def dummy_data():
    images = torch.randn(10, 3, 32, 32)
    masks = torch.randint(0, 7, (10, 32, 32), dtype=torch.long)
    masks[0, :5, :5] = 255
    return TensorDataset(images, masks)


@pytest.fixture
def dataloaders(dummy_data):
    train_loader = DataLoader(dummy_data, batch_size=2, shuffle=True)
    val_loader = DataLoader(dummy_data, batch_size=2, shuffle=False)
    return train_loader, val_loader


def test_compute_iou_with_logits():
    predictions = torch.randn(2, 3, 16, 16)
    targets = torch.randint(0, 3, (2, 16, 16), dtype=torch.long)

    per_class_iou, mean_iou = compute_iou(predictions, targets, num_classes=3)

    assert per_class_iou.shape == (3,)
    assert 0 <= mean_iou <= 1


def test_compute_iou_with_predictions():
    predictions = torch.randint(0, 3, (2, 16, 16), dtype=torch.long)
    targets = torch.randint(0, 3, (2, 16, 16), dtype=torch.long)

    per_class_iou, mean_iou = compute_iou(predictions, targets, num_classes=3)

    assert per_class_iou.shape == (3,)
    assert 0 <= mean_iou <= 1


def test_compute_iou_ignores_index():
    predictions = torch.zeros(1, 16, 16, dtype=torch.long)
    targets = torch.full((1, 16, 16), 255, dtype=torch.long)

    per_class_iou, mean_iou = compute_iou(
        predictions,
        targets,
        num_classes=3,
        ignore_index=255,
    )

    assert torch.isnan(per_class_iou).all()
    assert mean_iou == 0.0


def test_compute_iou_perfect_match():
    predictions = torch.zeros(1, 16, 16, dtype=torch.long)
    targets = torch.zeros(1, 16, 16, dtype=torch.long)

    per_class_iou, mean_iou = compute_iou(predictions, targets, num_classes=3)

    assert per_class_iou[0] == 1.0
    assert torch.isnan(per_class_iou[1])
    assert torch.isnan(per_class_iou[2])


def test_trainer_initialization(dataloaders):
    train_loader, val_loader = dataloaders

    model = DummyModel(num_classes=7)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.Adam(model.parameters())

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=None,
            num_classes=7,
            ignore_index=255,
            device=torch.device("cpu"),
            checkpoint_dir=Path(tmpdir),
        )

        assert trainer.epoch == 0
        assert trainer.best_miou == 0.0
        assert Path(tmpdir).exists()


def test_trainer_single_epoch(dataloaders):
    train_loader, val_loader = dataloaders

    model = DummyModel(num_classes=7)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.Adam(model.parameters())

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=None,
            num_classes=7,
            ignore_index=255,
            device=torch.device("cpu"),
            checkpoint_dir=Path(tmpdir),
        )

        train_metrics = trainer.train_epoch()

        assert "loss" in train_metrics
        assert "miou" in train_metrics
        assert train_metrics["loss"] > 0


def test_trainer_validation(dataloaders):
    train_loader, val_loader = dataloaders

    model = DummyModel(num_classes=7)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.Adam(model.parameters())

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=None,
            num_classes=7,
            ignore_index=255,
            device=torch.device("cpu"),
            checkpoint_dir=Path(tmpdir),
        )

        val_metrics = trainer.validate()

        assert "loss" in val_metrics
        assert "miou" in val_metrics
        assert "per_class_iou" in val_metrics
        assert len(val_metrics["per_class_iou"]) == 7


def test_trainer_checkpoint_save_load(dataloaders):
    train_loader, val_loader = dataloaders

    model = DummyModel(num_classes=7)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=None,
            num_classes=7,
            ignore_index=255,
            device=torch.device("cpu"),
            checkpoint_dir=Path(tmpdir),
        )

        trainer.epoch = 5
        trainer.best_miou = 0.75
        trainer.save_checkpoint("test.pth")

        checkpoint_path = Path(tmpdir) / "test.pth"
        assert checkpoint_path.exists()

        new_model = DummyModel(num_classes=7)
        new_optimizer = torch.optim.Adam(new_model.parameters(), lr=0.01)

        new_trainer = Trainer(
            model=new_model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=new_optimizer,
            scheduler=None,
            num_classes=7,
            ignore_index=255,
            device=torch.device("cpu"),
            checkpoint_dir=Path(tmpdir),
        )

        new_trainer.load_checkpoint("test.pth")

        assert new_trainer.epoch == 5
        assert new_trainer.best_miou == 0.75


def test_trainer_with_scheduler(dataloaders):
    train_loader, val_loader = dataloaders

    model = DummyModel(num_classes=7)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            num_classes=7,
            ignore_index=255,
            device=torch.device("cpu"),
            checkpoint_dir=Path(tmpdir),
        )

        initial_lr = optimizer.param_groups[0]["lr"]
        trainer.train(num_epochs=2)
        final_lr = optimizer.param_groups[0]["lr"]

        assert final_lr < initial_lr


def test_trainer_with_gradient_clipping(dataloaders):
    train_loader, val_loader = dataloaders

    model = DummyModel(num_classes=7)
    criterion = nn.CrossEntropyLoss(ignore_index=255)
    optimizer = torch.optim.Adam(model.parameters())

    with tempfile.TemporaryDirectory() as tmpdir:
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=None,
            num_classes=7,
            ignore_index=255,
            device=torch.device("cpu"),
            checkpoint_dir=Path(tmpdir),
            max_grad_norm=1.0,
        )

        train_metrics = trainer.train_epoch()

        assert "loss" in train_metrics
        assert train_metrics["loss"] > 0
