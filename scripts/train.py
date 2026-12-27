import argparse
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from orama.config import load_dataset_config
from orama.datasets.satellite import SatelliteDataset
from orama.datasets.transforms import SegmentationTransform
from orama.engine import Trainer
from orama.models.unet import UNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the ORAMA-CNN model.")
    parser.add_argument(
        "--dataset-config",
        default="configs/dataset.yaml",
        type=Path,
    )
    parser.add_argument(
        "--model-config",
        default="configs/model.yaml",
        type=Path,
    )
    parser.add_argument(
        "--training-config",
        default="configs/training.yaml",
        type=Path,
    )
    parser.add_argument("--device")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration: {path}")
    return config


def main() -> None:
    args = parse_args()
    dataset_config = load_dataset_config(args.dataset_config)
    model_config = load_yaml(args.model_config)["model"]
    training_config = load_yaml(args.training_config)["training"]
    checkpoint_config = load_yaml(args.training_config).get("checkpoint", {})

    if model_config["architecture"] != "unet":
        raise ValueError("Only the unet architecture is supported")
    if model_config["in_channels"] != 3:
        raise ValueError("Training expects RGB images with in_channels=3")
    if model_config["num_classes"] != dataset_config.num_classes:
        raise ValueError(
            "Model and dataset class counts do not match: "
            f"{model_config['num_classes']} != {dataset_config.num_classes}"
        )

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_transform = SegmentationTransform(
        crop_size=dataset_config.crop_size,
        mean=dataset_config.mean,
        std=dataset_config.std,
        training=True,
        ignore_index=dataset_config.ignore_index,
    )
    validation_transform = SegmentationTransform(
        crop_size=dataset_config.crop_size,
        mean=dataset_config.mean,
        std=dataset_config.std,
        training=False,
        ignore_index=dataset_config.ignore_index,
    )
    train_split = dataset_config.splits["train"]
    validation_split = dataset_config.splits["validation"]
    train_dataset = SatelliteDataset(
        train_split.images,
        train_split.masks,
        dataset_config.num_classes,
        dataset_config.label_mapping,
        train_transform,
        dataset_config.ignore_index,
    )
    validation_dataset = SatelliteDataset(
        validation_split.images,
        validation_split.masks,
        dataset_config.num_classes,
        dataset_config.label_mapping,
        validation_transform,
        dataset_config.ignore_index,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
        num_workers=training_config["num_workers"],
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=training_config["batch_size"],
        shuffle=False,
        num_workers=training_config["num_workers"],
    )

    model = UNet(
        in_channels=model_config["in_channels"],
        num_classes=model_config["num_classes"],
        base_channels=model_config["base_channels"],
        depth=model_config["depth"],
        bilinear=model_config["bilinear"],
    )

    optimizer_config = training_config["optimizer"]
    if optimizer_config["name"].lower() != "adamw":
        raise ValueError("Only the adamw optimizer is supported")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=optimizer_config["learning_rate"],
        weight_decay=optimizer_config["weight_decay"],
    )

    scheduler_config = training_config["scheduler"]
    scheduler = None
    if scheduler_config["name"].lower() == "polynomial":
        power = scheduler_config["power"]
        num_epochs = training_config["num_epochs"]

        def polynomial_decay(current_epoch: int) -> float:
            progress = current_epoch / max(1, num_epochs)
            return (1.0 - progress) ** power

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=polynomial_decay,
        )
    elif scheduler_config["name"].lower() != "none":
        raise ValueError("Unsupported scheduler")

    loss_config = training_config["loss"]
    if loss_config["name"].lower() != "cross_entropy":
        raise ValueError("Only cross_entropy loss is supported")
    criterion = nn.CrossEntropyLoss(ignore_index=dataset_config.ignore_index)

    checkpoint_dir = Path(checkpoint_config.get("directory", "checkpoints"))
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = Path.cwd() / checkpoint_dir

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

    if args.resume is not None:
        trainer.load_checkpoint(str(args.resume))

    trainer.train(training_config["num_epochs"])


if __name__ == "__main__":
    main()