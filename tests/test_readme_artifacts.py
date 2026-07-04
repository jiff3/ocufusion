from __future__ import annotations

import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_readme_embedded_figures_exist() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    figure_paths = re.findall(r"!\[[^\]]+\]\((outputs/figures/[^)]+)\)", readme)

    assert figure_paths, "README should include static evaluation figures."
    for relative_path in figure_paths:
        figure_path = PROJECT_ROOT / relative_path
        assert figure_path.exists(), f"Missing README figure: {relative_path}"
        assert figure_path.stat().st_size > 1_000, f"README figure is unexpectedly small: {relative_path}"


def test_public_docs_avoid_unwanted_positioning_language() -> None:
    docs = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / "MODEL_CARD.md",
        PROJECT_ROOT / "data" / "external" / "README.md",
    ]
    combined = "\n".join(path.read_text(encoding="utf-8") for path in docs).lower()
    forbidden_patterns = [
        r"\bportfolio\b",
        r"\bcv\b",
        r"\bphd\b",
        r"\birish\b",
        r"\bireland\b",
        r"demo video",
    ]

    for pattern in forbidden_patterns:
        assert re.search(pattern, combined) is None, f"Unexpected public-doc wording: {pattern}"
