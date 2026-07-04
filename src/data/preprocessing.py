from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image


CLINICAL_FEATURES = [
    "age",
    "sex_encoded",
    "visual_acuity",
    "retinal_thickness",
    "vessel_density_estimate",
    "image_quality_score",
    "signal_strength",
]

NUMERIC_CLINICAL_FEATURES = [
    "age",
    "visual_acuity",
    "retinal_thickness",
    "vessel_density_estimate",
    "image_quality_score",
    "signal_strength",
]

EXPLAINABILITY_FEATURE_NAMES = CLINICAL_FEATURES.copy()

CLINICAL_MEAN = torch.tensor([62.0, 0.5, 0.82, 260.0, 0.56, 0.82, 7.8], dtype=torch.float32)
CLINICAL_STD = torch.tensor([14.0, 0.5, 0.22, 38.0, 0.13, 0.16, 1.6], dtype=torch.float32)


def _resize_image(path: str | Path, mode: str, image_size: int) -> Image.Image:
    return Image.open(path).convert(mode).resize((image_size, image_size), Image.BILINEAR)


def percentile_contrast_normalize(array: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    lower = np.percentile(array, low, axis=(0, 1), keepdims=True)
    upper = np.percentile(array, high, axis=(0, 1), keepdims=True)
    return np.clip((array - lower) / np.maximum(upper - lower, 1e-6), 0.0, 1.0)


def image_array_to_tensor(array: np.ndarray) -> torch.Tensor:
    if array.ndim == 2:
        array = array[None, ...]
    else:
        array = np.transpose(array, (2, 0, 1))
    return torch.from_numpy(array.astype(np.float32))


def load_fundus_image(
    path: str | Path,
    image_size: int = 224,
    contrast_normalization: bool = False,
) -> torch.Tensor:
    image = _resize_image(path, "RGB", image_size)
    array = np.asarray(image).astype(np.float32) / 255.0
    if contrast_normalization:
        array = percentile_contrast_normalize(array)
    return image_array_to_tensor(array)


def preprocess_fundus_image(
    path: str | Path,
    image_size: int = 224,
    contrast_normalization: bool = False,
) -> torch.Tensor:
    return load_fundus_image(path, image_size=image_size, contrast_normalization=contrast_normalization)


def load_oct_image(
    path: str | Path,
    image_size: int = 224,
    output_channels: int = 1,
    contrast_normalization: bool = False,
) -> torch.Tensor:
    if output_channels not in {1, 3}:
        raise ValueError("OCT output_channels must be 1 or 3.")
    image = _resize_image(path, "L", image_size)
    array = np.asarray(image).astype(np.float32) / 255.0
    if contrast_normalization:
        array = percentile_contrast_normalize(array[..., None])[..., 0]
    tensor = image_array_to_tensor(array)
    if output_channels == 3:
        tensor = tensor.repeat(3, 1, 1)
    return tensor


def preprocess_oct_image(
    path: str | Path,
    image_size: int = 224,
    output_channels: int = 1,
    contrast_normalization: bool = False,
) -> torch.Tensor:
    return load_oct_image(
        path,
        image_size=image_size,
        output_channels=output_channels,
        contrast_normalization=contrast_normalization,
    )


def legacy_load_fundus_image(path: str | Path, image_size: int = 224) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((image_size, image_size), Image.BILINEAR)
    array = np.asarray(image).astype(np.float32) / 255.0
    array = np.transpose(array, (2, 0, 1))
    return torch.from_numpy(array)


def zero_fundus(image_size: int = 224) -> torch.Tensor:
    return torch.zeros((3, image_size, image_size), dtype=torch.float32)


def zero_oct(image_size: int = 224) -> torch.Tensor:
    return torch.zeros((1, image_size, image_size), dtype=torch.float32)


def encode_sex(value: object) -> float:
    if str(value).upper().startswith("M"):
        return 1.0
    return 0.0


def clinical_tensor_from_row(row: pd.Series | dict[str, object], normalize: bool = True) -> torch.Tensor:
    data = dict(row)
    values = torch.tensor(
        [
            float(data["age"]),
            encode_sex(data["sex"]),
            float(data["visual_acuity"]),
            float(data["retinal_thickness"]),
            float(data["vessel_density_estimate"]),
            float(data["image_quality_score"]),
            float(data["signal_strength"]),
        ],
        dtype=torch.float32,
    )
    if not normalize:
        return values
    return (values - CLINICAL_MEAN) / CLINICAL_STD.clamp_min(1e-6)


def risk_class_to_index(label: str) -> int:
    mapping = {"low": 0, "moderate": 1, "high": 2}
    return mapping[str(label).lower()]


def index_to_risk_class(index: int) -> str:
    labels = ["low", "moderate", "high"]
    return labels[int(index)]
