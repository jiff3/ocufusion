from __future__ import annotations

import torch

from src.data.preprocessing import CLINICAL_FEATURES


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

FEATURE_LABELS = {
    "age_term": "Age",
    "thickness_deviation": "Retinal thickness deviation",
    "low_vessel_density": "Low vessel density",
    "poor_image_quality": "Poor image quality",
    "low_signal_strength": "Low signal strength",
    "fundus_dark_patch_proxy": "Fundus dark-patch proxy",
    "oct_irregularity_proxy": "OCT irregularity proxy",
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


def build_feature_contributions(features: dict[str, float]) -> list[dict[str, object]]:
    total_weight = sum(FEATURE_WEIGHTS.values())
    rows = []
    for name in FEATURE_ORDER:
        contribution = features[name] * FEATURE_WEIGHTS[name] / total_weight
        rows.append(
            {
                "feature": FEATURE_LABELS[name],
                "feature_key": name,
                "value": float(features[name]),
                "weight": FEATURE_WEIGHTS[name],
                "contribution": float(contribution),
                "modality": FEATURE_MODALITY[name],
            }
        )
    return sorted(rows, key=lambda item: item["contribution"], reverse=True)


def perturb_tabular_feature_importance(
    model: torch.nn.Module,
    fundus: torch.Tensor | None,
    oct_image: torch.Tensor | None,
    tabular: torch.Tensor,
    modality_mask: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    perturbation: float = 0.25,
    top_k: int | None = None,
    feature_names: list[str] | None = None,
) -> list[dict[str, object]]:
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    feature_names = feature_names or CLINICAL_FEATURES

    fundus = fundus.to(device) if fundus is not None else None
    oct_image = oct_image.to(device) if oct_image is not None else None
    tabular = tabular.to(device).float()
    if modality_mask is not None:
        modality_mask = modality_mask.to(device).float()

    with torch.no_grad():
        base_score = float(
            model(
                fundus=fundus,
                oct_image=oct_image,
                tabular=tabular,
                modality_mask=modality_mask,
            )["ocular_biomarker_risk_score"][0].item()
        )

        rows: list[dict[str, object]] = []
        for index, feature_name in enumerate(feature_names):
            perturbed = tabular.clone()
            perturbed[:, index] += perturbation
            perturbed_score = float(
                model(
                    fundus=fundus,
                    oct_image=oct_image,
                    tabular=perturbed,
                    modality_mask=modality_mask,
                )["ocular_biomarker_risk_score"][0].item()
            )
            delta = perturbed_score - base_score
            if delta > 1e-6:
                direction = "increased risk"
            elif delta < -1e-6:
                direction = "decreased risk"
            else:
                direction = "neutral"
            rows.append(
                {
                    "feature": feature_name,
                    "importance": abs(float(delta)),
                    "direction": direction,
                    "delta": float(delta),
                }
            )

    rows = sorted(rows, key=lambda item: item["importance"], reverse=True)
    return rows[:top_k] if top_k is not None else rows
