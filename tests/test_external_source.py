from pathlib import Path

from src.data.dataset import resolve_dataset_source


def test_external_source_falls_back_to_demo(tmp_path: Path):
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "default.yaml"
    config_path.write_text(
        """
data:
  demo_dir: data/demo
  external_dir: data/external
  n_cases: 6
dataset:
  source: external
  fallback_to_demo: true
""".strip(),
        encoding="utf-8",
    )

    resolution = resolve_dataset_source(config_path=config_path, project_root=tmp_path)

    assert resolution.requested_source == "external"
    assert resolution.active_source == "demo"
    assert resolution.used_fallback is True
    assert resolution.metadata_path.exists()
    assert any("External dataset selected" in message for message in resolution.messages)
