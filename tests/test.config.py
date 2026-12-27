
import pytest

from orama.datasets.config import load_dataset_config


def test_load_dataset_config(tmp_path):
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        """
dataset:
  name: test
  root: data
  num_classes: 2
  ignore_index: 255
  class_names: [background, road]
  label_mapping:
    0: 0
    5: 1
  splits:
    train:
      images: train/images
      masks: train/masks
    validation:
      images: val/images
      masks: val/masks

preprocessing:
  crop_size: [256, 256]
  mean: [0.5, 0.5, 0.5]
  std: [0.2, 0.2, 0.2]
""",
        encoding="utf-8",
    )

    config = load_dataset_config(config_path)

    assert config.name == "test"
    assert config.num_classes == 2
    assert config.class_names == ("background", "road")
    assert config.label_mapping == {0: 0, 5: 1}
    assert config.crop_size == (256, 256)
    assert config.splits["train"].images == tmp_path / "data/train/images"


def test_rejects_invalid_class_mapping(tmp_path):
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        """
dataset:
  name: test
  root: data
  num_classes: 2
  class_names: [background, road]
  label_mapping:
    0: 5
  splits:
    train:
      images: train/images
      masks: train/masks
    validation:
      images: val/images
      masks: val/masks
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid target label"):
        load_dataset_config(config_path)


def test_rejects_missing_validation_split(tmp_path):
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        """
dataset:
  name: test
  root: data
  num_classes: 2
  class_names: [background, road]
  splits:
    train:
      images: train/images
      masks: train/masks
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="train and validation"):
        load_dataset_config(config_path)
