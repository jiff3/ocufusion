from pathlib import Path

import pandas as pd

from src.data.generate_demo_dataset import generate_demo_dataset
from src.data.quality_checks import assess_case_quality


def test_quality_checks_report_missing_oct(tmp_path: Path):
    demo_dir = tmp_path / "data" / "demo"
    metadata_path = generate_demo_dataset(demo_dir, n_cases=6, seed=33, overwrite=True)
    metadata = pd.read_csv(metadata_path)
    missing_oct = demo_dir / metadata.loc[0, "oct_path"]
    missing_oct.unlink()

    quality = assess_case_quality(metadata.loc[0], metadata_path=metadata_path, project_root=demo_dir)

    assert quality["missing_modalities"]["missing_oct"] is True
    assert "Missing OCT modality." in quality["warnings"]
