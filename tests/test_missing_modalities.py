from pathlib import Path

import pandas as pd

from src.data.dataset import OcuFusionDataset
from src.data.generate_demo_dataset import generate_demo_dataset


def test_missing_oct_is_zeroed_when_allowed(tmp_path: Path):
    demo_dir = tmp_path / "data" / "demo"
    metadata_path = generate_demo_dataset(demo_dir, n_cases=6, seed=22, overwrite=True)
    df = pd.read_csv(metadata_path)
    missing_path = demo_dir / df.loc[0, "oct_path"]
    missing_path.unlink()

    dataset = OcuFusionDataset(metadata_path, project_root=demo_dir, allow_missing=True)
    sample = dataset[0]

    assert sample["modality_mask"].tolist() == [1.0, 0.0, 1.0]
    assert float(sample["oct"].sum()) == 0.0
    assert sample["quality"]["oct_available"] is False


def test_missing_modality_can_return_none(tmp_path: Path):
    demo_dir = tmp_path / "data" / "demo"
    metadata_path = generate_demo_dataset(demo_dir, n_cases=6, seed=23, overwrite=True)
    df = pd.read_csv(metadata_path)
    missing_path = demo_dir / df.loc[0, "fundus_path"]
    missing_path.unlink()

    dataset = OcuFusionDataset(
        metadata_path,
        project_root=demo_dir,
        allow_missing=True,
        return_missing_as_none=True,
    )
    sample = dataset[0]

    assert sample["fundus"] is None
    assert sample["modality_mask"].tolist() == [0.0, 1.0, 1.0]
