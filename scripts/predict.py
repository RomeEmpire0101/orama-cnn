import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from orama.config import load_dataset_config
from orama.engine import load_model_checkpoint
from orama.models.unet import UNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict segmentation masks.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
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
    parser.add_argument("--device")
    return parser.parse_args()


def predict_image(
    model: torch.nn.Module,
    image_path: Path,
    output_path: Path,
    mean: tuple[float, ...] | None,
    std: tuple[float, ...] | None,
    device: torch.device,
) -> None:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        image_array = np.asarray(image, dtype=np.float32) / 255.0

    image_tensor = torch.from_numpy(
        image_array.transpose(2, 0, 1)
    ).unsqueeze(0)

    if mean is not None:
        mean_tensor = torch.tensor(mean).view(1, 3, 1, 1)
        std_tensor = torch.tensor(std).view(1, 3, 1, 1)
        image_tensor = (image_tensor - mean_tensor) / std_tensor

    with torch.no_grad():
        logits = model(image_tensor.to(device))
        mask = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode="L").save(output_path)


def main() -> None:
    args = parse_args()
    dataset_config = load_dataset_config(args.dataset_config)

    with args.model_config.open("r", encoding="utf-8") as file:
        model_config = yaml.safe_load(file)["model"]

    if model_config["architecture"] != "unet":
        raise ValueError("Only the unet architecture is supported")
    if model_config["in_channels"] != 3:
        raise ValueError("Prediction expects RGB images with in_channels=3")
    if model_config["num_classes"] != dataset_config.num_classes:
        raise ValueError(
            "Model and dataset class counts do not match: "
            f"{model_config['num_classes']} != {dataset_config.num_classes}"
        )

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = UNet(
        in_channels=model_config["in_channels"],
        num_classes=model_config["num_classes"],
        base_channels=model_config["base_channels"],
        depth=model_config["depth"],
        bilinear=model_config["bilinear"],
    )
    load_model_checkpoint(model, str(args.checkpoint), device)
    model.eval()

    if args.input.is_file():
        output_path = args.output
        if args.output.is_dir():
            output_path = args.output / f"{args.input.stem}.png"
        image_paths = [args.input]
    elif args.input.is_dir():
        extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        image_paths = sorted(
            path
            for path in args.input.iterdir()
            if path.is_file() and path.suffix.lower() in extensions
        )
        if not image_paths:
            raise ValueError(f"No images found in {args.input}")
    else:
        raise FileNotFoundError(f"Input not found: {args.input}")

    for image_path in image_paths:
        output_path = args.output
        if len(image_paths) > 1 or args.input.is_dir():
            output_path = args.output / f"{image_path.stem}.png"
        predict_image(
            model,
            image_path,
            output_path,
            dataset_config.mean,
            dataset_config.std,
            device,
        )


if __name__ == "__main__":
    main()