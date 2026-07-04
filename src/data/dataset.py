from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset
import yaml

from src.data.preprocessing import (
    clinical_tensor_from_row,
    load_fundus_image,
    load_oct_image,
    risk_class_to_index,
    zero_fundus,
    zero_oct,
)
from src.data.quality_checks import assess_case_quality
from src.utils.paths import PROJECT_ROOT, resolve_data_path


@dataclass(frozen=True)
class DatasetResolution:
    requested_source: str
    active_source: str
    metadata_path: Path
    path_root: Path
    messages: tuple[str, ...] = ()
    used_fallback: bool = False


def _read_config(config_path: str | Path | None = None) -> dict[str, object]:
    config_path = Path(config_path) if config_path is not None else PROJECT_ROOT / "config" / "default.yaml"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def get_config(config_path: str | Path | None = None) -> dict[str, object]:
    return _read_config(config_path)


def _required_external_columns() -> set[str]:
    return {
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


def _external_dataset_issues(
    external_dir: Path,
    metadata_path: Path,
    project_root: Path,
    max_file_checks: int = 100,
) -> list[str]:
    issues: list[str] = []
    if not metadata_path.exists():
        return [f"External dataset selected, but {metadata_path} was not found."]

    metadata = pd.read_csv(metadata_path)
    missing_columns = sorted(_required_external_columns() - set(metadata.columns))
    if missing_columns:
        issues.append(f"External metadata is missing required columns: {', '.join(missing_columns)}.")
        return issues

    if metadata.empty:
        issues.append("External metadata.csv is empty.")
        return issues

    missing_paths: list[str] = []
    for _, row in metadata.head(max_file_checks).iterrows():
        for column in ["fundus_path", "oct_path"]:
            resolved = resolve_data_path(row[column], project_root=project_root, metadata_path=metadata_path)
            if not resolved.exists():
                missing_paths.append(f"{column}={row[column]}")
                break
        if missing_paths:
            break

    if missing_paths:
        issues.append(f"External image files are missing; first example: {missing_paths[0]}.")

    if not (external_dir / "fundus").exists():
        issues.append("Optional external fundus folder data/external/fundus was not found.")
    if not (external_dir / "oct").exists():
        issues.append("Optional external OCT folder data/external/oct was not found.")

    folder_only_issues = [
        issue for issue in issues if issue.startswith("Optional external")
    ]
    if len(folder_only_issues) == len(issues):
        return []
    return issues


def resolve_dataset_source(
    config_path: str | Path | None = None,
    project_root: str | Path = PROJECT_ROOT,
    fallback_to_demo: bool | None = None,
) -> DatasetResolution:
    project_root = Path(project_root)
    config = _read_config(config_path)
    data_config = config.get("data", {}) if isinstance(config.get("data", {}), dict) else {}
    dataset_config = config.get("dataset", {}) if isinstance(config.get("dataset", {}), dict) else {}
    project_config = config.get("project", {}) if isinstance(config.get("project", {}), dict) else {}

    requested_source = str(dataset_config.get("source", "demo")).lower()
    should_fallback = bool(dataset_config.get("fallback_to_demo", True)) if fallback_to_demo is None else fallback_to_demo
    demo_dir = project_root / str(dataset_config.get("demo_dir", data_config.get("demo_dir", "data/demo")))
    external_dir = project_root / str(dataset_config.get("external_dir", data_config.get("external_dir", "data/external")))
    image_size = int(dataset_config.get("image_size", data_config.get("image_size", 224)))
    n_cases = int(dataset_config.get("n_cases", data_config.get("n_cases", 420)))
    seed = int(project_config.get("seed", 42))

    if requested_source == "demo":
        metadata_path = demo_dir / "metadata.csv"
        if not metadata_path.exists():
            from src.data.generate_demo_dataset import generate_demo_dataset

            metadata_path = generate_demo_dataset(
                output_dir=demo_dir,
                n_cases=n_cases,
                image_size=image_size,
                seed=seed,
            )
        return DatasetResolution(
            requested_source="demo",
            active_source="demo",
            metadata_path=metadata_path,
            path_root=project_root,
        )

    if requested_source != "external":
        message = f"Unknown dataset source '{requested_source}'."
        if not should_fallback:
            raise ValueError(message)
        metadata_path = demo_dir / "metadata.csv"
        if not metadata_path.exists():
            from src.data.generate_demo_dataset import generate_demo_dataset

            metadata_path = generate_demo_dataset(
                output_dir=demo_dir,
                n_cases=n_cases,
                image_size=image_size,
                seed=seed,
            )
        return DatasetResolution(
            requested_source=requested_source,
            active_source="demo",
            metadata_path=metadata_path,
            path_root=project_root,
            messages=(f"{message} Falling back to demo dataset.",),
            used_fallback=True,
        )

    metadata_path = external_dir / "metadata.csv"
    issues = _external_dataset_issues(external_dir, metadata_path, project_root)
    if not issues:
        return DatasetResolution(
            requested_source="external",
            active_source="external",
            metadata_path=metadata_path,
            path_root=external_dir,
        )

    if not should_fallback:
        raise FileNotFoundError(" ".join(issues))

    demo_metadata = demo_dir / "metadata.csv"
    if not demo_metadata.exists():
        from src.data.generate_demo_dataset import generate_demo_dataset

        demo_metadata = generate_demo_dataset(
            output_dir=demo_dir,
            n_cases=n_cases,
            image_size=image_size,
            seed=seed,
        )
    return DatasetResolution(
        requested_source="external",
        active_source="demo",
        metadata_path=demo_metadata,
        path_root=project_root,
        messages=tuple(issues + ["Falling back to the built-in synthetic demo dataset."]),
        used_fallback=True,
    )


def load_metadata_from_config(
    config_path: str | Path | None = None,
    project_root: str | Path = PROJECT_ROOT,
) -> tuple[pd.DataFrame, DatasetResolution]:
    resolution = resolve_dataset_source(config_path=config_path, project_root=project_root)
    return pd.read_csv(resolution.metadata_path), resolution


class OcuFusionDataset(Dataset):
    def __init__(
        self,
        metadata_path: str | Path,
        project_root: str | Path | None = None,
        image_size: int = 224,
        allow_missing: bool = False,
        random_modality_dropout: bool = False,
        drop_fundus_prob: float = 0.15,
        drop_oct_prob: float = 0.15,
        return_missing_as_none: bool = False,
        include_quality: bool = True,
        seed: int | None = None,
    ) -> None:
        self.metadata_path = Path(metadata_path)
        self.project_root = Path(project_root) if project_root is not None else PROJECT_ROOT
        self.image_size = image_size
        self.allow_missing = allow_missing
        self.random_modality_dropout = random_modality_dropout
        self.drop_fundus_prob = drop_fundus_prob
        self.drop_oct_prob = drop_oct_prob
        self.return_missing_as_none = return_missing_as_none
        self.include_quality = include_quality
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)
        self.metadata = pd.read_csv(self.metadata_path)

    def __len__(self) -> int:
        return len(self.metadata)

    def _resolve_path(self, value: object) -> Path:
        return resolve_data_path(value, project_root=self.project_root, metadata_path=self.metadata_path)

    def _load_or_zero(self, path_value: object, loader, zero_fn):
        path = self._resolve_path(path_value)
        if path.exists():
            return loader(path, self.image_size), 1.0
        if self.allow_missing:
            if self.return_missing_as_none:
                return None, 0.0
            return zero_fn(self.image_size), 0.0
        raise FileNotFoundError(f"Missing modality file: {path}")

    def _maybe_drop_modality(self, tensor: torch.Tensor | None, mask: float, drop_prob: float, zero_fn):
        if not self.random_modality_dropout or mask == 0.0:
            return tensor, mask, False
        should_drop = bool(torch.rand((), generator=self.generator).item() < drop_prob)
        if not should_drop:
            return tensor, mask, False
        if self.return_missing_as_none:
            return None, 0.0, True
        return zero_fn(self.image_size), 0.0, True

    def _quality_for_row(
        self,
        row: pd.Series,
        fundus_mask: float,
        oct_mask: float,
        fundus_dropped: bool,
        oct_dropped: bool,
    ) -> dict[str, object]:
        if not self.include_quality:
            return {
                "fundus_available": bool(fundus_mask),
                "oct_available": bool(oct_mask),
                "tabular_available": True,
                "source_missing_fundus": not bool(fundus_mask) and not fundus_dropped,
                "source_missing_oct": not bool(oct_mask) and not oct_dropped,
                "fundus_dropped": fundus_dropped,
                "oct_dropped": oct_dropped,
                "fundus_sharpness": 0.0,
                "fundus_brightness": 0.0,
                "fundus_contrast": 0.0,
                "oct_sharpness": 0.0,
                "oct_brightness": 0.0,
                "oct_contrast": 0.0,
                "tabular_ood_warning": bool(int(row.get("ood_flag", 0)) == 1),
                "warning_count": int(fundus_dropped + oct_dropped),
            }
        assessment = assess_case_quality(row, metadata_path=self.metadata_path, project_root=self.project_root)
        tabular_flags = assessment["tabular_ood_flags"]
        return {
            "fundus_available": bool(fundus_mask),
            "oct_available": bool(oct_mask),
            "tabular_available": True,
            "source_missing_fundus": bool(assessment["missing_modalities"]["missing_fundus"]),
            "source_missing_oct": bool(assessment["missing_modalities"]["missing_oct"]),
            "fundus_dropped": fundus_dropped,
            "oct_dropped": oct_dropped,
            "fundus_sharpness": float(assessment["fundus"]["sharpness"]),
            "fundus_brightness": float(assessment["fundus"]["brightness"]),
            "fundus_contrast": float(assessment["fundus"]["contrast"]),
            "oct_sharpness": float(assessment["oct"]["sharpness"]),
            "oct_brightness": float(assessment["oct"]["brightness"]),
            "oct_contrast": float(assessment["oct"]["contrast"]),
            "tabular_ood_warning": bool(any(tabular_flags.values()) or int(row.get("ood_flag", 0)) == 1),
            "warning_count": int(len(assessment["warnings"]) + fundus_dropped + oct_dropped),
        }

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.metadata.iloc[index]
        fundus, fundus_mask = self._load_or_zero(row["fundus_path"], load_fundus_image, zero_fundus)
        oct_image, oct_mask = self._load_or_zero(row["oct_path"], load_oct_image, zero_oct)
        fundus, fundus_mask, fundus_dropped = self._maybe_drop_modality(
            fundus,
            fundus_mask,
            self.drop_fundus_prob,
            zero_fundus,
        )
        oct_image, oct_mask, oct_dropped = self._maybe_drop_modality(
            oct_image,
            oct_mask,
            self.drop_oct_prob,
            zero_oct,
        )
        tabular = clinical_tensor_from_row(row)
        target_score = torch.tensor(float(row["synthetic_biomarker_score"]), dtype=torch.float32)
        modality_mask = torch.tensor([fundus_mask, oct_mask, 1.0], dtype=torch.float32)

        return {
            "case_id": row["case_id"],
            "fundus": fundus,
            "oct": oct_image,
            "tabular": tabular,
            "target_score": target_score,
            "risk_class": torch.tensor(risk_class_to_index(row["risk_class"]), dtype=torch.long),
            "modality_mask": modality_mask,
            "quality": self._quality_for_row(row, fundus_mask, oct_mask, fundus_dropped, oct_dropped),
            "clinical": tabular,
            "target": target_score,
            "ood_flag": torch.tensor(int(row["ood_flag"]), dtype=torch.long),
        }

    @classmethod
    def from_config(
        cls,
        config_path: str | Path | None = None,
        project_root: str | Path = PROJECT_ROOT,
        image_size: int = 224,
        allow_missing: bool = False,
        random_modality_dropout: bool = False,
        drop_fundus_prob: float = 0.15,
        drop_oct_prob: float = 0.15,
        return_missing_as_none: bool = False,
        include_quality: bool = True,
    ) -> tuple["OcuFusionDataset", DatasetResolution]:
        resolution = resolve_dataset_source(config_path=config_path, project_root=project_root)
        dataset = cls(
            metadata_path=resolution.metadata_path,
            project_root=project_root,
            image_size=image_size,
            allow_missing=allow_missing,
            random_modality_dropout=random_modality_dropout,
            drop_fundus_prob=drop_fundus_prob,
            drop_oct_prob=drop_oct_prob,
            return_missing_as_none=return_missing_as_none,
            include_quality=include_quality,
        )
        return dataset, resolution


def split_metadata(
    metadata: pd.DataFrame,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    shuffled = metadata.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(shuffled)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)
    return shuffled.iloc[:train_end], shuffled.iloc[train_end:val_end], shuffled.iloc[val_end:]
