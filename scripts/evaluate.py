import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from orama.config import load_dataset_config
from orama.datasets.satellite import SatelliteDataset
from orama.datasets.transforms import SegmentationTransform
from orama.engine import Evaluator, load_model_checkpoint
from orama.models.unet import UNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a segmentation checkpoint."
    )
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
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--split",
        default="validation",
        choices=("train", "validation"),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_config = load_dataset_config(args.dataset_config)

    with args.model_config.open("r", encoding="utf-8") as file:
        model_config = yaml.safe_load(file)
    model_config = model_config["model"]
    if model_config["architecture"] != "unet":
        raise ValueError("Only the unet architecture is supported")

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split = dataset_config.splits[args.split]
    transform = SegmentationTransform(
        crop_size=dataset_config.crop_size,
        mean=dataset_config.mean,
        std=dataset_config.std,
        training=False,
        ignore_index=dataset_config.ignore_index,
    )
    dataset = SatelliteDataset(
        image_dir=split.images,
        mask_dir=split.masks,
        num_classes=dataset_config.num_classes,
        label_mapping=dataset_config.label_mapping,
        ignore_index=dataset_config.ignore_index,
        transform=transform,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = UNet(
        in_channels=model_config["in_channels"],
        num_classes=model_config["num_classes"],
        base_channels=model_config["base_channels"],
        depth=model_config["depth"],
        bilinear=model_config["bilinear"],
    )
    if model_config["in_channels"] != 3:
        raise ValueError("Evaluation expects RGB images with in_channels=3")
    if model_config["num_classes"] != dataset_config.num_classes:
        raise ValueError(
            "Model and dataset class counts do not match: "
            f"{model_config['num_classes']} != {dataset_config.num_classes}"
        )
    checkpoint = load_model_checkpoint(model, str(args.checkpoint), device)
    criterion = nn.CrossEntropyLoss(ignore_index=dataset_config.ignore_index)
    evaluator = Evaluator(
        model=model,
        num_classes=dataset_config.num_classes,
        ignore_index=dataset_config.ignore_index,
        device=device,
        criterion=criterion,
    )
    metrics = evaluator.evaluate(dataloader)
    metrics["class_names"] = list(dataset_config.class_names)
    metrics["checkpoint"] = str(args.checkpoint)
    metrics["epoch"] = checkpoint.get("epoch")

    print(json.dumps(metrics, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()