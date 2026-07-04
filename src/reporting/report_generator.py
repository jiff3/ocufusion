from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.paths import OUTPUTS_DIR, ensure_dir


REPORT_DISCLAIMER = (
    "Disclaimer: OcuFusion is an ocular imaging research prototype using a synthetic demonstration dataset "
    "unless configured otherwise. Its outputs are exploratory biomarker-style scores for software demonstration "
    "and should not be used for care planning, treatment recommendations, or real-world clinical interpretation."
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _human_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _case_id(case_data: dict[str, Any]) -> str:
    return str(case_data.get("case_id", "custom_case")).replace(" ", "_")


def _report_path(case_data: dict[str, Any], extension: str, output_dir: str | Path) -> Path:
    output_dir = ensure_dir(Path(output_dir))
    return output_dir / f"{_case_id(case_data)}_ocufusion_report_{_timestamp()}.{extension}"


def _json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def build_report_payload(
    prediction_result: dict[str, Any],
    ablation_result: dict[str, Any] | None,
    case_data: dict[str, Any],
) -> dict[str, Any]:
    return {
        "generated_at": _human_timestamp(),
        "case_id": _case_id(case_data),
        "case_data": _json_safe(case_data),
        "available_modalities": case_data.get("available_modalities", []),
        "missing_modalities": prediction_result.get("missing_modalities", case_data.get("missing_modalities", [])),
        "prediction": _json_safe(prediction_result),
        "modality_ablation": _json_safe(ablation_result or {}),
        "disclaimer": REPORT_DISCLAIMER,
    }


def _format_probabilities(probabilities: dict[str, Any]) -> list[str]:
    return [f"- {label}: {float(value):.3f}" for label, value in probabilities.items()]


def _format_modality_contributions(contributions: dict[str, Any]) -> list[str]:
    return [f"- {label}: {float(value):.3f}" for label, value in contributions.items()]


def _ablation_rows(ablation_result: dict[str, Any] | None) -> list[str]:
    if not ablation_result:
        return ["No modality ablation result available."]
    rows = ["| Setting | Score | Risk Class | Confidence |", "| --- | ---: | --- | ---: |"]
    for setting, result in ablation_result.items():
        rows.append(
            "| "
            f"{setting.replace('_', ' ')} | "
            f"{float(result.get('ocular_biomarker_risk_score', 0.0)):.3f} | "
            f"{result.get('risk_class', 'n/a')} | "
            f"{float(result.get('model_confidence', 0.0)):.3f} |"
        )
    return rows


def generate_markdown_report(
    prediction_result: dict[str, Any],
    ablation_result: dict[str, Any] | None,
    case_data: dict[str, Any],
    output_dir: str | Path = OUTPUTS_DIR / "reports",
) -> Path:
    payload = build_report_payload(prediction_result, ablation_result, case_data)
    path = _report_path(case_data, "md", output_dir)
    prediction = payload["prediction"]

    top_features = prediction.get("top_tabular_features", [])
    feature_lines = ["No tabular feature contribution result available."]
    if top_features:
        feature_lines = ["| Feature | Importance | Direction |", "| --- | ---: | --- |"]
        for item in top_features:
            feature_lines.append(
                f"| {item.get('feature', 'n/a')} | {float(item.get('importance', 0.0)):.4f} | {item.get('direction', 'n/a')} |"
            )

    quality_warnings = prediction.get("quality_warnings", [])
    warning_lines = [f"- {warning}" for warning in quality_warnings] if quality_warnings else ["- None"]

    lines = [
        f"# OcuFusion Case Report: {payload['case_id']}",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        REPORT_DISCLAIMER,
        "",
        "## Case Summary",
        "",
        f"- Case ID: {payload['case_id']}",
        f"- Available modalities: {', '.join(payload.get('available_modalities') or []) or 'None'}",
        f"- Missing modalities: {', '.join(payload.get('missing_modalities') or []) or 'None'}",
        "",
        "## Prediction",
        "",
        f"- Ocular biomarker risk score: {float(prediction.get('ocular_biomarker_risk_score', 0.0)):.3f}",
        f"- Risk class: {prediction.get('risk_class', 'n/a')}",
        f"- Model confidence: {float(prediction.get('model_confidence', 0.0)):.3f}",
        f"- Most influential modality: {prediction.get('most_influential_modality', 'n/a')}",
        "",
        "### Risk Probabilities",
        "",
        *_format_probabilities(prediction.get("risk_probabilities", {})),
        "",
        "### Modality Contributions",
        "",
        *_format_modality_contributions(prediction.get("modality_contributions", {})),
        "",
        "## Quality Warnings",
        "",
        *warning_lines,
        "",
        "## Top Tabular Features",
        "",
        *feature_lines,
        "",
        "## Modality Ablation",
        "",
        *_ablation_rows(ablation_result),
        "",
        "## Tabular Inputs",
        "",
        "| Feature | Value |",
        "| --- | ---: |",
    ]
    for feature in [
        "age",
        "sex",
        "visual_acuity",
        "retinal_thickness",
        "vessel_density_estimate",
        "image_quality_score",
        "signal_strength",
    ]:
        if feature in case_data:
            lines.append(f"| {feature} | {case_data[feature]} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def generate_html_report(
    prediction_result: dict[str, Any],
    ablation_result: dict[str, Any] | None,
    case_data: dict[str, Any],
    output_dir: str | Path = OUTPUTS_DIR / "reports",
) -> Path:
    markdown_path = generate_markdown_report(prediction_result, ablation_result, case_data, output_dir)
    markdown_text = markdown_path.read_text(encoding="utf-8")
    html_body = html.escape(markdown_text).replace("\n", "<br>\n")
    html_path = markdown_path.with_suffix(".html")
    html_path.write_text(
        "\n".join(
            [
                "<!doctype html>",
                '<html lang="en">',
                "<head>",
                '<meta charset="utf-8">',
                "<title>OcuFusion Case Report</title>",
                "<style>",
                "body{font-family:Arial,sans-serif;line-height:1.5;max-width:980px;margin:32px auto;color:#17212b;}",
                "code,pre{background:#f2f4f5;padding:2px 4px;border-radius:4px;}",
                "</style>",
                "</head>",
                "<body>",
                html_body,
                "</body>",
                "</html>",
            ]
        ),
        encoding="utf-8",
    )
    return html_path


def generate_json_report(
    prediction_result: dict[str, Any],
    ablation_result: dict[str, Any] | None,
    case_data: dict[str, Any],
    output_dir: str | Path = OUTPUTS_DIR / "reports",
) -> Path:
    payload = build_report_payload(prediction_result, ablation_result, case_data)
    path = _report_path(case_data, "json", output_dir)
    path.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")
    return path


def generate_case_report(
    case: dict[str, Any],
    profile: dict[str, Any],
    contributions: list[dict[str, Any]],
    output_dir: str | Path = OUTPUTS_DIR / "reports",
) -> Path:
    prediction_result = {
        "ocular_biomarker_risk_score": float(profile.get("score", profile.get("ocular_biomarker_risk_score", 0.0))),
        "risk_class": profile.get("risk_class", "n/a"),
        "risk_probabilities": {},
        "model_confidence": 0.0,
        "most_influential_modality": "n/a",
        "modality_contributions": {},
        "quality_warnings": ["Research prototype only. This report is based on synthetic demo data."],
        "top_tabular_features": contributions,
        "missing_modalities": [],
    }
    return generate_markdown_report(prediction_result, None, case, output_dir)
