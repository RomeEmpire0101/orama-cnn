import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, PolynomialLR
from torch.utils.data import DataLoader

from orama.config import build_dataset, load_dataset_config
from orama.engine import Trainer
from orama.models.unet import UNet


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration file: {path}")

    return config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    device = torch.device(value)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    return device


def build_scheduler(optimizer, config: dict, epochs: int):
    scheduler_name = config["scheduler"].lower()

    if scheduler_name == "polynomial":
        return PolynomialLR(
            optimizer,
            total_iters=epochs,
            power=config.get("scheduler_power", 0.9),
        )

    if scheduler_name == "cosine":
        return CosineAnnealingLR(
            optimizer,
            T_max=epochs,
        )

    if scheduler_name == "none":
        return None

    raise ValueError(f"Unsupported scheduler: {scheduler_name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train ORAMA-CNN on LoveDA."
    )
    parser.add_argument(
        "--dataset-config",
        type=Path,
        default=Path("configs/dataset.yaml"),
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path("configs/model.yaml"),
    )
    parser.add_argument(
        "--training-config",
        type=Path,
        default=Path("configs/training.yaml"),
    )
    args = parser.parse_args()

    dataset_config = load_dataset_config(args.dataset_config)
    model_config = load_yaml(args.model_config)["model"]
    training_config = load_yaml(args.training_config)["training"]

    epochs = training_config["num_epochs"]
    batch_size = training_config["batch_size"]
    seed = training_config.get("seed", 42)

    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive.")

    if model_config["num_classes"] != dataset_config.num_classes:
        raise ValueError(
            "Model and dataset class counts do not match."
        )

    set_seed(seed)

    device = resolve_device(
        training_config.get("device", "auto")
    )

    train_dataset = build_dataset(dataset_config, "train")
    validation_dataset = build_dataset(dataset_config, "validation")

    num_workers = training_config.get("num_workers", 0)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model = UNet(
        in_channels=model_config["in_channels"],
        num_classes=model_config["num_classes"],
        base_channels=model_config["base_channels"],
        depth=model_config["depth"],
        bilinear=model_config["bilinear"],
    )

    criterion = nn.CrossEntropyLoss(
        ignore_index=dataset_config.ignore_index,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=training_config["learning_rate"],
        weight_decay=training_config.get("weight_decay", 0.01),
    )

    scheduler = build_scheduler(
        optimizer,
        training_config,
        epochs,
    )

    checkpoint_config = training_config.get("checkpoint", {})
    checkpoint_dir = Path(
        checkpoint_config.get("directory", "checkpoints")
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=validation_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        num_classes=dataset_config.num_classes,
        ignore_index=dataset_config.ignore_index,
        device=device,
        checkpoint_dir=checkpoint_dir,
        max_grad_norm=training_config.get("max_grad_norm"),
    )

    trainer.train(num_epochs=epochs)


if __name__ == "__main__":
    main()
