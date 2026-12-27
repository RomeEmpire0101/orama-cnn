import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from orama.engine import (
    Evaluator,
    SegmentationMetrics,
    Trainer,
    compute_iou,
    load_model_checkpoint,
)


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


def test_segmentation_metrics_known_values_and_ignore_index():
    predictions = torch.tensor([[[0, 1, 255], [1, 1, 0]]])
    targets = torch.tensor([[[0, 1, 255], [1, 0, 0]]])

    metrics = SegmentationMetrics(num_classes=3, ignore_index=255)
    metrics.update(predictions, targets)
    result = metrics.compute()

    assert result["pixel_accuracy"] == pytest.approx(4 / 5)
    assert result["mean_class_accuracy"] == pytest.approx(5 / 6)
    assert result["per_class_iou"].tolist()[0:2] == pytest.approx([2 / 3, 2 / 3])
    assert result["mean_iou"].item() == pytest.approx(2 / 3)


def test_segmentation_metrics_accumulate_across_batches():
    metrics = SegmentationMetrics(num_classes=2)
    metrics.update(
        torch.tensor([[[0, 0], [1, 1]]]),
        torch.tensor([[[0, 0], [1, 1]]]),
    )
    metrics.update(
        torch.tensor([[[1, 1], [0, 0]]]),
        torch.tensor([[[0, 0], [1, 1]]]),
    )
    result = metrics.compute()

    assert result["pixel_accuracy"] == 0.5
    assert result["mean_iou"].item() == pytest.approx(1 / 3)


def test_segmentation_metrics_all_ignored():
    metrics = SegmentationMetrics(num_classes=3, ignore_index=255)
    metrics.update(
        torch.zeros(1, 4, 4, dtype=torch.long),
        torch.full((1, 4, 4), 255, dtype=torch.long),
    )
    result = metrics.compute()

    assert torch.isnan(result["per_class_iou"]).all()
    assert torch.isnan(result["per_class_accuracy"]).all()
    assert result["pixel_accuracy"] == 0.0
    assert result["mean_class_accuracy"] == 0.0
    assert result["mean_iou"].item() == 0.0


def test_evaluator_and_checkpoint_loading(dataloaders):
    _, val_loader = dataloaders
    model = DummyModel(num_classes=7)

    evaluator = Evaluator(
        model=model,
        num_classes=7,
        ignore_index=255,
        device=torch.device("cpu"),
    )
    result = evaluator.evaluate(val_loader)

    required_metrics = {
        "mean_iou",
        "per_class_iou",
        "pixel_accuracy",
        "mean_class_accuracy",
    }
    assert required_metrics <= result.keys()
    assert len(result["per_class_iou"]) == 7

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "model.pth"
        torch.save({"model_state": model.state_dict(), "epoch": 3}, path)
        new_model = DummyModel(num_classes=7)
        checkpoint = load_model_checkpoint(
            new_model,
            str(path),
            torch.device("cpu"),
        )
        assert checkpoint["epoch"] == 3


def test_load_raw_state_dict_checkpoint(dataloaders):
    _, val_loader = dataloaders
    del val_loader
    model = DummyModel(num_classes=7)

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "raw.pth"
        torch.save(model.state_dict(), path)
        loaded_model = DummyModel(num_classes=7)
        result = load_model_checkpoint(
            loaded_model,
            str(path),
            torch.device("cpu"),
        )
        assert result["model_state"].keys() == model.state_dict().keys()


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
