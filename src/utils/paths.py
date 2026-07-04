from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CONFIG_DIR = PROJECT_ROOT / "config"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_project_path(path: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return project_root / candidate


def resolve_data_path(
    path: str | Path,
    project_root: str | Path = PROJECT_ROOT,
    metadata_path: str | Path | None = None,
) -> Path:
    candidate = Path(str(path))
    if candidate.is_absolute():
        return candidate

    project_root = Path(project_root)
    project_candidate = project_root / candidate
    metadata_candidate = Path(metadata_path).parent / candidate if metadata_path is not None else None

    if metadata_candidate is not None and metadata_candidate.exists():
        return metadata_candidate
    if project_candidate.exists():
        return project_candidate

    if candidate.parts and candidate.parts[0] in {"data", "outputs", "config"}:
        return project_candidate
    if metadata_candidate is not None:
        return metadata_candidate
    return project_candidate
