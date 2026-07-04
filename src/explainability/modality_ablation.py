from __future__ import annotations

from typing import Any

import torch


FEATURE_MODALITY = {
    "age_term": "clinical",
    "thickness_deviation": "clinical",
    "low_vessel_density": "clinical",
    "poor_image_quality": "quality",
    "low_signal_strength": "quality",
    "fundus_dark_patch_proxy": "fundus",
    "oct_irregularity_proxy": "oct",
}

FEATURE_WEIGHTS = {
    "age_term": 0.23,
    "thickness_deviation": 0.18,
    "low_vessel_density": 0.18,
    "poor_image_quality": 0.12,
    "low_signal_strength": 0.05,
    "fundus_dark_patch_proxy": 0.16,
    "oct_irregularity_proxy": 0.16,
}

MODEL_MODALITY_SETTINGS = {
    "all_modalities": [1.0, 1.0, 1.0],
    "fundus_only": [1.0, 0.0, 0.0],
    "oct_only": [0.0, 1.0, 0.0],
    "tabular_only": [0.0, 0.0, 1.0],
    "fundus_oct": [1.0, 1.0, 0.0],
    "fundus_tabular": [1.0, 0.0, 1.0],
    "oct_tabular": [0.0, 1.0, 1.0],
}


def _score_features(features: dict[str, float]) -> float:
    total_weight = sum(FEATURE_WEIGHTS.values())
    score = sum(float(features[name]) * FEATURE_WEIGHTS[name] for name in FEATURE_WEIGHTS) / total_weight
    return max(0.0, min(1.0, score))


def run_modality_ablation(features: dict[str, float]) -> list[dict[str, float | str]]:
    settings = [{"setting": "all modalities", "features": dict(features)}]
    for modality in ["fundus", "oct", "clinical"]:
        ablated = dict(features)
        for name, feature_modality in FEATURE_MODALITY.items():
            if feature_modality == modality:
                ablated[name] = 0.0
        settings.append({"setting": f"without {modality}", "features": ablated})

    return [{"setting": item["setting"], "score": _score_features(item["features"])} for item in settings]


def run_modality_ablation_case(
    model: torch.nn.Module,
    fundus_image: Any = None,
    oct_image: Any = None,
    tabular_features: Any = None,
    device: str | torch.device = "cpu",
) -> dict[str, dict[str, object]]:
    from src.models.predict import predict_case

    available_mask = [
        1.0 if fundus_image is not None else 0.0,
        1.0 if oct_image is not None else 0.0,
        1.0 if tabular_features is not None else 0.0,
    ]
    results: dict[str, dict[str, object]] = {}
    for setting_name, mask in MODEL_MODALITY_SETTINGS.items():
        effective_mask = [float(mask[index] * available_mask[index]) for index in range(3)]
        results[setting_name] = predict_case(
            model=model,
            fundus_image=fundus_image,
            oct_image=oct_image,
            tabular_features=tabular_features,
            device=device,
            modality_mask=effective_mask,
        )
    return results
