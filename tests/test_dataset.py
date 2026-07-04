from pathlib import Path

from src.data.dataset import OcuFusionDataset
from src.data.generate_demo_dataset import generate_demo_dataset


def test_dataset_loads_multimodal_sample(tmp_path: Path):
    demo_dir = tmp_path / "data" / "demo"
    metadata_path = generate_demo_dataset(demo_dir, n_cases=8, seed=11, overwrite=True)
    dataset = OcuFusionDataset(metadata_path, project_root=demo_dir, allow_missing=False)
    sample = dataset[0]

    expected_keys = {
        "case_id",
        "fundus",
        "oct",
        "tabular",
        "target_score",
        "risk_class",
        "modality_mask",
        "quality",
    }
    assert expected_keys.issubset(sample.keys())
    assert sample["fundus"].shape == (3, 224, 224)
    assert sample["oct"].shape == (1, 224, 224)
    assert sample["tabular"].shape[0] == 7
    assert sample["target_score"].item() >= 0
    assert sample["target_score"].item() <= 1
    assert sample["modality_mask"].tolist() == [1.0, 1.0, 1.0]
    assert sample["quality"]["fundus_available"] is True
    assert sample["quality"]["oct_available"] is True


def test_random_modality_dropout_updates_mask(tmp_path: Path):
    demo_dir = tmp_path / "data" / "demo"
    metadata_path = generate_demo_dataset(demo_dir, n_cases=8, seed=12, overwrite=True)
    dataset = OcuFusionDataset(
        metadata_path,
        project_root=demo_dir,
        random_modality_dropout=True,
        drop_fundus_prob=1.0,
        drop_oct_prob=1.0,
        seed=123,
    )
    sample = dataset[0]

    assert sample["modality_mask"].tolist() == [0.0, 0.0, 1.0]
    assert float(sample["fundus"].sum()) == 0.0
    assert float(sample["oct"].sum()) == 0.0
    assert sample["quality"]["fundus_dropped"] is True
    assert sample["quality"]["oct_dropped"] is True
