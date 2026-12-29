
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SplitConfig:
    images: Path
    masks: Path


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    root: Path
    num_classes: int
    ignore_index: int
    class_names: tuple[str, ...]
    label_mapping: dict[int, int] | None
    splits: dict[str, SplitConfig]
    crop_size: tuple[int, int] | None
    mean: tuple[float, ...] | None
    std: tuple[float, ...] | None


def _require_mapping(value, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping.")
    return value


def _positive_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _statistics(value, name: str) -> tuple[float, ...] | None:
    if value is None:
        return None

    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must contain exactly three values.")

    try:
        result = tuple(float(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc

    return result


def build_dataset(config: DatasetConfig, split: str):
    """Build a SatelliteDataset from config for the specified split."""
    from orama.datasets.satellite import SatelliteDataset
    from orama.datasets.transforms import SegmentationTransform

    if split not in config.splits:
        raise ValueError(f"Split '{split}' not found in config")

    split_config = config.splits[split]
    training = split == "train"

    transform = SegmentationTransform(
        crop_size=config.crop_size,
        mean=config.mean,
        std=config.std,
        training=training,
        ignore_index=config.ignore_index,
    )

    return SatelliteDataset(
        image_dir=split_config.images,
        mask_dir=split_config.masks,
        num_classes=config.num_classes,
        label_mapping=config.label_mapping,
        transform=transform,
        ignore_index=config.ignore_index,
    )


def load_dataset_config(path: str | Path) -> DatasetConfig:
    config_path = Path(path).resolve()

    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    raw = _require_mapping(raw, "Configuration")
    dataset = _require_mapping(raw.get("dataset"), "dataset")
    preprocessing = _require_mapping(
        raw.get("preprocessing", {}),
        "preprocessing",
    )

    name = dataset.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("dataset.name must be a non-empty string.")

    root_value = dataset.get("root")
    if not isinstance(root_value, str) or not root_value.strip():
        raise ValueError("dataset.root must be a non-empty path.")

    root = Path(root_value)
    if not root.is_absolute():
        root = config_path.parent / root
    root = root.resolve()

    num_classes = _positive_integer(
        dataset.get("num_classes"),
        "dataset.num_classes",
    )

    ignore_index = dataset.get("ignore_index", 255)
    if (
        isinstance(ignore_index, bool)
        or not isinstance(ignore_index, int)
        or ignore_index < 0
        or 0 <= ignore_index < num_classes
    ):
        raise ValueError("ignore_index must be outside the class ID range.")

    class_names = dataset.get("class_names")
    if (
        not isinstance(class_names, list)
        or len(class_names) != num_classes
        or not all(isinstance(item, str) and item.strip() for item in class_names)
    ):
        raise ValueError("class_names must contain one name per class.")

    mapping = dataset.get("label_mapping")
    if mapping is not None:
        mapping = _require_mapping(mapping, "dataset.label_mapping")

        for source, target in mapping.items():
            if (
                isinstance(source, bool)
                or not isinstance(source, int)
                or source < 0
            ):
                raise ValueError("Source labels must be non-negative integers.")

            if (
                isinstance(target, bool)
                or not isinstance(target, int)
                or not 0 <= target < num_classes
            ):
                raise ValueError(f"Invalid target label: {target}")

    raw_splits = _require_mapping(dataset.get("splits"), "dataset.splits")

    if not {"train", "validation"}.issubset(raw_splits):
        raise ValueError("Both train and validation splits are required.")

    splits = {}

    for split_name, split in raw_splits.items():
        split = _require_mapping(split, f"splits.{split_name}")

        directories = {}
        for key in ("images", "masks"):
            value = split.get(key)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"splits.{split_name}.{key} is required.")

            directory = Path(value)
            directories[key] = (
                directory.resolve()
                if directory.is_absolute()
                else (root / directory).resolve()
            )

        splits[split_name] = SplitConfig(**directories)

    crop_size = preprocessing.get("crop_size")
    if crop_size is not None:
        if (
            not isinstance(crop_size, list)
            or len(crop_size) != 2
        ):
            raise ValueError("crop_size must contain height and width.")

        crop_size = tuple(
            _positive_integer(value, "crop_size")
            for value in crop_size
        )

    mean = _statistics(preprocessing.get("mean"), "mean")
    std = _statistics(preprocessing.get("std"), "std")

    if (mean is None) != (std is None):
        raise ValueError("mean and std must be provided together.")

    if std is not None and any(value <= 0 for value in std):
        raise ValueError("Standard deviations must be positive.")

    return DatasetConfig(
        name=name,
        root=root,
        num_classes=num_classes,
        ignore_index=ignore_index,
        class_names=tuple(class_names),
        label_mapping=mapping,
        splits=splits,
        crop_size=crop_size,
        mean=mean,
        std=std,
    )
