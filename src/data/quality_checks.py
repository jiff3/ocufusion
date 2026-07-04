from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.utils.paths import PROJECT_ROOT, resolve_data_path


REQUIRED_COLUMNS = {
    "case_id",
    "fundus_path",
    "oct_path",
    "age",
    "sex",
    "visual_acuity",
    "retinal_thickness",
    "vessel_density_estimate",
    "image_quality_score",
    "signal_strength",
    "synthetic_biomarker_score",
    "risk_class",
    "ood_flag",
}


def validate_metadata(metadata_path: str | Path, project_root: str | Path = PROJECT_ROOT) -> list[str]:
    metadata_path = Path(metadata_path)
    project_root = Path(project_root)
    df = pd.read_csv(metadata_path)
    issues: list[str] = []

    missing_columns = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_columns:
        issues.append(f"Missing columns: {', '.join(missing_columns)}")

    if df["case_id"].duplicated().any():
        issues.append("Duplicate case_id values found.")

    if not df["synthetic_biomarker_score"].between(0, 1).all():
        issues.append("Synthetic biomarker scores must be in [0, 1].")

    invalid_risk = sorted(set(df["risk_class"]) - {"low", "moderate", "high"})
    if invalid_risk:
        issues.append(f"Invalid risk classes: {', '.join(invalid_risk)}")

    for column in ["fundus_path", "oct_path"]:
        missing = [
            p
            for p in df[column].head(25)
            if not resolve_data_path(p, project_root=project_root, metadata_path=metadata_path).exists()
        ]
        if missing:
            issues.append(f"Missing files in {column}; first example: {missing[0]}")
    return issues


def summarize_dataset(metadata_path: str | Path) -> dict[str, object]:
    df = pd.read_csv(metadata_path)
    return {
        "n_cases": int(len(df)),
        "risk_counts": df["risk_class"].value_counts().to_dict(),
        "mean_age": float(df["age"].mean()),
        "mean_score": float(df["synthetic_biomarker_score"].mean()),
        "ood_cases": int(df["ood_flag"].sum()),
    }


def image_quality_metrics(path: str | Path) -> dict[str, float | bool]:
    path = Path(path)
    if not path.exists():
        return {
            "missing": True,
            "sharpness": 0.0,
            "brightness": 0.0,
            "contrast": 0.0,
        }

    image = Image.open(path).convert("L").resize((224, 224), Image.BILINEAR)
    array = np.asarray(image).astype(np.float32) / 255.0
    gy, gx = np.gradient(array)
    sharpness = float((np.var(gx) + np.var(gy)) * 1000.0)
    return {
        "missing": False,
        "sharpness": sharpness,
        "brightness": float(array.mean()),
        "contrast": float(array.std()),
    }


def missing_modality_flags(
    row: pd.Series | dict[str, object],
    metadata_path: str | Path | None = None,
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, bool]:
    data = dict(row)
    fundus_path = resolve_data_path(data.get("fundus_path", ""), project_root=project_root, metadata_path=metadata_path)
    oct_path = resolve_data_path(data.get("oct_path", ""), project_root=project_root, metadata_path=metadata_path)
    return {
        "missing_fundus": not fundus_path.exists(),
        "missing_oct": not oct_path.exists(),
    }


def tabular_ood_flags(row: pd.Series | dict[str, object]) -> dict[str, bool]:
    data = dict(row)
    checks = {
        "age": (30, 95),
        "visual_acuity": (0.05, 1.5),
        "retinal_thickness": (170, 380),
        "vessel_density_estimate": (0.18, 0.92),
        "image_quality_score": (0.25, 1.0),
        "signal_strength": (2.0, 10.5),
    }
    flags = {}
    for feature, (low, high) in checks.items():
        try:
            value = float(data[feature])
        except (KeyError, TypeError, ValueError):
            flags[feature] = True
            continue
        flags[feature] = value < low or value > high
    return flags


def assess_case_quality(
    row: pd.Series | dict[str, object],
    metadata_path: str | Path | None = None,
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, object]:
    data = dict(row)
    fundus_path = resolve_data_path(data.get("fundus_path", ""), project_root=project_root, metadata_path=metadata_path)
    oct_path = resolve_data_path(data.get("oct_path", ""), project_root=project_root, metadata_path=metadata_path)
    fundus_metrics = image_quality_metrics(fundus_path)
    oct_metrics = image_quality_metrics(oct_path)
    ood_flags = tabular_ood_flags(data)

    warnings: list[str] = []
    if fundus_metrics["missing"]:
        warnings.append("Missing fundus modality.")
    if oct_metrics["missing"]:
        warnings.append("Missing OCT modality.")
    if not fundus_metrics["missing"] and float(fundus_metrics["sharpness"]) < 0.18:
        warnings.append("Low fundus sharpness.")
    if not oct_metrics["missing"] and float(oct_metrics["sharpness"]) < 0.10:
        warnings.append("Low OCT sharpness.")
    if not fundus_metrics["missing"] and float(fundus_metrics["contrast"]) < 0.06:
        warnings.append("Low fundus contrast.")
    if not oct_metrics["missing"] and float(oct_metrics["contrast"]) < 0.05:
        warnings.append("Low OCT contrast.")
    if float(data.get("signal_strength", 10.0)) < 5.0:
        warnings.append("Low OCT signal strength.")
    if float(data.get("image_quality_score", 1.0)) < 0.45:
        warnings.append("Very low image quality score.")
    if any(ood_flags.values()) or int(data.get("ood_flag", 0)) == 1:
        warnings.append("Possible out-of-distribution tabular values.")

    return {
        "fundus_path": fundus_path,
        "oct_path": oct_path,
        "fundus": fundus_metrics,
        "oct": oct_metrics,
        "missing_modalities": missing_modality_flags(data, metadata_path, project_root),
        "tabular_ood_flags": ood_flags,
        "warnings": warnings,
    }
