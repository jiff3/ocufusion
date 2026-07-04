from pathlib import Path

import json

from src.reporting.report_generator import (
    REPORT_DISCLAIMER,
    generate_case_report,
    generate_html_report,
    generate_json_report,
    generate_markdown_report,
)


def test_report_generation(tmp_path: Path):
    case = {
        "case_id": "OCF_TEST",
        "age": 70,
        "sex": "F",
        "visual_acuity": 0.82,
        "retinal_thickness": 255.0,
        "vessel_density_estimate": 0.54,
        "image_quality_score": 0.88,
        "signal_strength": 8.1,
        "synthetic_biomarker_score": 0.42,
        "risk_class": "moderate",
        "ood_flag": 0,
    }
    profile = {"score": 0.4, "risk_class": "moderate"}
    contributions = [
        {"feature": "Age", "modality": "clinical", "value": 0.5, "contribution": 0.1},
    ]

    path = generate_case_report(case, profile, contributions, tmp_path)
    assert path.exists()
    assert "Research prototype only" in path.read_text(encoding="utf-8")


def test_export_report_formats(tmp_path: Path):
    case_data = {
        "case_id": "OCF_EXPORT",
        "available_modalities": ["fundus", "oct", "tabular"],
        "missing_modalities": [],
        "age": 68,
        "sex": "M",
        "visual_acuity": 0.78,
        "retinal_thickness": 272,
        "vessel_density_estimate": 0.51,
        "image_quality_score": 0.82,
        "signal_strength": 7.4,
    }
    prediction = {
        "ocular_biomarker_risk_score": 0.47,
        "risk_class": "moderate",
        "risk_probabilities": {"low": 0.2, "moderate": 0.6, "high": 0.2},
        "model_confidence": 0.6,
        "most_influential_modality": "tabular",
        "modality_contributions": {"fundus": 0.2, "oct": 0.3, "tabular": 0.5},
        "quality_warnings": [],
        "top_tabular_features": [{"feature": "age", "importance": 0.04, "direction": "increased risk"}],
        "missing_modalities": [],
    }
    ablation = {
        "all_modalities": {
            "ocular_biomarker_risk_score": 0.47,
            "risk_class": "moderate",
            "model_confidence": 0.6,
        }
    }

    markdown_path = generate_markdown_report(prediction, ablation, case_data, tmp_path)
    html_path = generate_html_report(prediction, ablation, case_data, tmp_path)
    json_path = generate_json_report(prediction, ablation, case_data, tmp_path)

    assert markdown_path.exists()
    assert html_path.exists()
    assert json_path.exists()
    assert REPORT_DISCLAIMER in markdown_path.read_text(encoding="utf-8")
    assert REPORT_DISCLAIMER in html_path.read_text(encoding="utf-8")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["disclaimer"] == REPORT_DISCLAIMER
    assert payload["prediction"]["risk_class"] == "moderate"
