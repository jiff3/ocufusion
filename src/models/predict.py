from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from src.data.preprocessing import CLINICAL_FEATURES, clinical_tensor_from_row, load_fundus_image, load_oct_image
from src.data.quality_checks import image_quality_metrics, tabular_ood_flags
from src.models.fusion_model import OcuFusionModel
from src.utils.paths import PROJECT_ROOT, resolve_project_path


CLASS_NAMES = ["low", "moderate", "high"]
MODALITY_NAMES = ["fundus", "oct", "tabular"]

FEATURE_ORDER = [
    "age_term",
    "thickness_deviation",
    "low_vessel_density",
    "poor_image_quality",
    "low_signal_strength",
    "fundus_dark_patch_proxy",
    "oct_irregularity_proxy",
]

FEATURE_MODALITY = {
    "age_term": "clinical",
    "thickness_deviation": "clinical",
    "low_vessel_density": "clinical",
    "poor_image_quality": "quality",
    "low_signal_strength": "quality",
    "fundus_dark_patch_proxy": "fundus",
    "oct_irregularity_proxy": "oct",
}


def load_prediction_model(
    checkpoint_path: str | Path = PROJECT_ROOT / "outputs" / "models" / "ocufusion_demo_model.pt",
    device: str | torch.device = "cpu",
) -> OcuFusionModel:
    device = torch.device(device)
    checkpoint = torch.load(Path(checkpoint_path), map_location=device)
    model = OcuFusionModel(**checkpoint.get("model_kwargs", {}))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model


def _pil_to_tensor(image: Image.Image, mode: str, image_size: int = 224) -> torch.Tensor:
    image = image.convert(mode).resize((image_size, image_size), Image.BILINEAR)
    array = np.asarray(image).astype(np.float32) / 255.0
    if mode == "L":
        return torch.from_numpy(array[None, ...])
    return torch.from_numpy(np.transpose(array, (2, 0, 1)))


def _array_to_tensor(array: np.ndarray, image_kind: str, image_size: int = 224) -> torch.Tensor:
    array = array.astype(np.float32)
    if array.max(initial=0) > 1.0:
        array = array / 255.0
    if image_kind == "fundus":
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=2)
        if array.shape[0] == 3 and array.ndim == 3:
            tensor = torch.from_numpy(array)
        else:
            image = Image.fromarray(np.clip(array * 255, 0, 255).astype(np.uint8)).convert("RGB")
            tensor = _pil_to_tensor(image, "RGB", image_size)
    else:
        if array.ndim == 3:
            array = array.mean(axis=2)
        image = Image.fromarray(np.clip(array * 255, 0, 255).astype(np.uint8)).convert("L")
        tensor = _pil_to_tensor(image, "L", image_size)
    return tensor.float()


def prepare_fundus_input(fundus_image: Any, image_size: int = 224) -> torch.Tensor | None:
    if fundus_image is None:
        return None
    if isinstance(fundus_image, torch.Tensor):
        tensor = fundus_image.detach().float()
    elif isinstance(fundus_image, (str, Path)):
        tensor = load_fundus_image(fundus_image, image_size=image_size)
    elif isinstance(fundus_image, Image.Image):
        tensor = _pil_to_tensor(fundus_image, "RGB", image_size)
    elif isinstance(fundus_image, np.ndarray):
        tensor = _array_to_tensor(fundus_image, "fundus", image_size)
    else:
        raise TypeError(f"Unsupported fundus_image type: {type(fundus_image)!r}")
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[1] != 3:
        raise ValueError("Fundus input must have 3 channels after preprocessing.")
    return tensor


def prepare_oct_input(oct_image: Any, image_size: int = 224) -> torch.Tensor | None:
    if oct_image is None:
        return None
    if isinstance(oct_image, torch.Tensor):
        tensor = oct_image.detach().float()
    elif isinstance(oct_image, (str, Path)):
        tensor = load_oct_image(oct_image, image_size=image_size)
    elif isinstance(oct_image, Image.Image):
        tensor = _pil_to_tensor(oct_image, "L", image_size)
    elif isinstance(oct_image, np.ndarray):
        tensor = _array_to_tensor(oct_image, "oct", image_size)
    else:
        raise TypeError(f"Unsupported oct_image type: {type(oct_image)!r}")
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[1] != 1:
        if tensor.shape[1] == 3:
            tensor = tensor.mean(dim=1, keepdim=True)
        else:
            raise ValueError("OCT input must have 1 channel after preprocessing.")
    return tensor


def prepare_tabular_input(tabular_features: Any) -> torch.Tensor | None:
    if tabular_features is None:
        return None
    if isinstance(tabular_features, torch.Tensor):
        tensor = tabular_features.detach().float()
    elif isinstance(tabular_features, (pd.Series, dict)):
        tensor = clinical_tensor_from_row(tabular_features)
    elif isinstance(tabular_features, (list, tuple, np.ndarray)):
        tensor = torch.tensor(tabular_features, dtype=torch.float32)
    else:
        raise TypeError(f"Unsupported tabular_features type: {type(tabular_features)!r}")
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[1] != len(CLINICAL_FEATURES):
        raise ValueError(f"Tabular input must contain {len(CLINICAL_FEATURES)} features.")
    return tensor


def _quality_warnings(
    fundus_image: Any,
    oct_image: Any,
    tabular_features: Any,
    missing_modalities: list[str],
) -> list[str]:
    warnings = []
    if "fundus" in missing_modalities:
        warnings.append("Missing fundus modality.")
    if "oct" in missing_modalities:
        warnings.append("Missing OCT modality.")
    if "tabular" in missing_modalities:
        warnings.append("Missing tabular modality.")

    if isinstance(fundus_image, (str, Path)) and Path(fundus_image).exists():
        metrics = image_quality_metrics(fundus_image)
        if float(metrics["sharpness"]) < 0.18:
            warnings.append("Low fundus sharpness.")
        if float(metrics["contrast"]) < 0.06:
            warnings.append("Low fundus contrast.")
    if isinstance(oct_image, (str, Path)) and Path(oct_image).exists():
        metrics = image_quality_metrics(oct_image)
        if float(metrics["sharpness"]) < 0.10:
            warnings.append("Low OCT sharpness.")
        if float(metrics["contrast"]) < 0.05:
            warnings.append("Low OCT contrast.")

    if isinstance(tabular_features, (pd.Series, dict)):
        data = dict(tabular_features)
        if float(data.get("signal_strength", 10.0)) < 5.0:
            warnings.append("Low OCT signal strength.")
        if float(data.get("image_quality_score", 1.0)) < 0.45:
            warnings.append("Very low image quality score.")
        if any(tabular_ood_flags(data).values()) or int(data.get("ood_flag", 0)) == 1:
            warnings.append("Possible out-of-distribution tabular values.")
    return warnings


def _build_modality_mask(
    fundus: torch.Tensor | None,
    oct_tensor: torch.Tensor | None,
    tabular: torch.Tensor | None,
    modality_mask: torch.Tensor | list[float] | tuple[float, float, float] | None,
    device: torch.device,
) -> torch.Tensor:
    if modality_mask is not None:
        mask = torch.as_tensor(modality_mask, dtype=torch.float32, device=device)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        return mask
    return torch.tensor(
        [
            1.0 if fundus is not None else 0.0,
            1.0 if oct_tensor is not None else 0.0,
            1.0 if tabular is not None else 0.0,
        ],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)


def _prediction_from_outputs(
    outputs: dict[str, torch.Tensor],
    missing_modalities: list[str],
    quality_warnings: list[str],
    top_tabular_features: list[dict[str, object]],
) -> dict[str, object]:
    score = float(outputs["ocular_biomarker_risk_score"][0].detach().cpu().item())
    probabilities = outputs["risk_class_probabilities"][0].detach().cpu().numpy()
    confidence = float(outputs["confidence"][0].detach().cpu().item())
    contributions = outputs["modality_contributions"][0].detach().cpu().numpy()
    class_idx = int(np.argmax(probabilities))
    most_influential_modality = MODALITY_NAMES[int(np.argmax(contributions))]
    return {
        "ocular_biomarker_risk_score": score,
        "risk_class": CLASS_NAMES[class_idx],
        "risk_probabilities": {
            "low": float(probabilities[0]),
            "moderate": float(probabilities[1]),
            "high": float(probabilities[2]),
        },
        "model_confidence": confidence,
        "most_influential_modality": most_influential_modality,
        "modality_contributions": {
            "fundus": float(contributions[0]),
            "oct": float(contributions[1]),
            "tabular": float(contributions[2]),
        },
        "quality_warnings": quality_warnings,
        "top_tabular_features": top_tabular_features,
        "missing_modalities": missing_modalities,
        "prediction_note": "Exploratory ocular biomarker-style score from a research prototype; not intended for real-world clinical interpretation.",
    }


def predict_case(
    model: nn.Module,
    fundus_image: Any = None,
    oct_image: Any = None,
    tabular_features: Any = None,
    device: str | torch.device = "cpu",
    modality_mask: torch.Tensor | list[float] | tuple[float, float, float] | None = None,
) -> dict[str, object]:
    device = torch.device(device)
    model = model.to(device)
    model.eval()

    fundus = prepare_fundus_input(fundus_image)
    oct_tensor = prepare_oct_input(oct_image)
    tabular = prepare_tabular_input(tabular_features)
    missing_modalities = [
        name
        for name, tensor in zip(MODALITY_NAMES, [fundus, oct_tensor, tabular])
        if tensor is None
    ]
    if len(missing_modalities) == 3:
        raise ValueError("At least one modality must be provided for prediction.")

    fundus = fundus.to(device) if fundus is not None else None
    oct_tensor = oct_tensor.to(device) if oct_tensor is not None else None
    tabular = tabular.to(device) if tabular is not None else None
    mask = _build_modality_mask(fundus, oct_tensor, tabular, modality_mask, device)

    with torch.no_grad():
        outputs = model(fundus=fundus, oct_image=oct_tensor, tabular=tabular, modality_mask=mask)

    quality_warnings = _quality_warnings(fundus_image, oct_image, tabular_features, missing_modalities)
    top_tabular_features: list[dict[str, object]] = []
    if tabular is not None:
        from src.explainability.feature_importance import perturb_tabular_feature_importance

        top_tabular_features = perturb_tabular_feature_importance(
            model=model,
            fundus=fundus,
            oct_image=oct_tensor,
            tabular=tabular,
            modality_mask=mask,
            device=device,
            top_k=5,
        )

    return _prediction_from_outputs(outputs, missing_modalities, quality_warnings, top_tabular_features)


class DemoFusionScorer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weights = torch.tensor([0.23, 0.18, 0.18, 0.12, 0.05, 0.16, 0.16], dtype=torch.float32)
        self.register_buffer("weights", weights)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        score = (features * self.weights).sum(dim=-1) / self.weights.sum()
        return score.clamp(0.0, 1.0)


def _resolve(path_value: object, project_root: Path) -> Path:
    return resolve_project_path(str(path_value), project_root)


def _fundus_dark_patch_proxy(path: Path) -> float:
    image = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    arr = np.asarray(image).astype(np.float32) / 255.0
    h, w, _ = arr.shape
    yy, xx = np.ogrid[:h, :w]
    mask = (xx - w / 2) ** 2 + (yy - h / 2) ** 2 <= (0.45 * w) ** 2
    green = arr[..., 1]
    red = arr[..., 0]
    darkness = np.clip(0.62 - (0.65 * red + 0.35 * green), 0, 1)
    return float(np.clip(darkness[mask].mean() * 2.8, 0, 1))


def _oct_irregularity_proxy(path: Path) -> float:
    image = Image.open(path).convert("L").resize((224, 224), Image.BILINEAR)
    arr = np.asarray(image).astype(np.float32) / 255.0
    vertical_gradient = np.abs(np.diff(arr, axis=0))
    layer_energy = vertical_gradient.mean(axis=0)
    roughness = np.std(layer_energy)
    dark_gaps = float((arr[55:170] < 0.12).mean())
    return float(np.clip(roughness * 8.0 + dark_gaps * 0.9, 0, 1))


def extract_demo_features(case: pd.Series | dict[str, object], project_root: str | Path = PROJECT_ROOT) -> dict[str, float]:
    row = dict(case)
    project_root = Path(project_root)
    age_term = np.clip((float(row["age"]) - 35) / 60, 0, 1)
    thickness_deviation = np.clip(abs(float(row["retinal_thickness"]) - 260) / 85, 0, 1)
    low_vessel_density = np.clip(1 - (float(row["vessel_density_estimate"]) - 0.24) / 0.60, 0, 1)
    poor_image_quality = np.clip(1 - float(row["image_quality_score"]), 0, 1)
    low_signal_strength = np.clip(1 - (float(row["signal_strength"]) - 2.0) / 8.0, 0, 1)

    fundus_path = _resolve(row["fundus_path"], project_root)
    oct_path = _resolve(row["oct_path"], project_root)
    fundus_proxy = _fundus_dark_patch_proxy(fundus_path) if fundus_path.exists() else 0.0
    oct_proxy = _oct_irregularity_proxy(oct_path) if oct_path.exists() else 0.0

    return {
        "age_term": float(age_term),
        "thickness_deviation": float(thickness_deviation),
        "low_vessel_density": float(low_vessel_density),
        "poor_image_quality": float(poor_image_quality),
        "low_signal_strength": float(low_signal_strength),
        "fundus_dark_patch_proxy": float(fundus_proxy),
        "oct_irregularity_proxy": float(oct_proxy),
    }


def score_features(features: dict[str, float]) -> float:
    model = DemoFusionScorer()
    tensor = torch.tensor([[features[name] for name in FEATURE_ORDER]], dtype=torch.float32)
    with torch.no_grad():
        return float(model(tensor).item())


def risk_class_from_score(score: float) -> str:
    if score < 0.33:
        return "low"
    if score < 0.66:
        return "moderate"
    return "high"


def predict_case_profile(case: pd.Series | dict[str, object], project_root: str | Path = PROJECT_ROOT) -> dict[str, object]:
    features = extract_demo_features(case, project_root)
    score = score_features(features)
    return {
        "score": score,
        "risk_class": risk_class_from_score(score),
        "features": features,
    }


def batch_predict(metadata: pd.DataFrame, project_root: str | Path = PROJECT_ROOT) -> pd.DataFrame:
    rows = []
    for _, row in metadata.iterrows():
        profile = predict_case_profile(row, project_root)
        rows.append({"case_id": row["case_id"], "prototype_score": profile["score"], "prototype_risk_class": profile["risk_class"]})
    return pd.DataFrame(rows)
