from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.data.dataset import DatasetResolution, load_metadata_from_config
from src.data.quality_checks import assess_case_quality
from src.explainability.gradcam import fundus_gradcam
from src.explainability.modality_ablation import run_modality_ablation_case
from src.explainability.saliency import oct_saliency_map
from src.models.predict import load_prediction_model, predict_case
from src.reporting.report_generator import (
    REPORT_DISCLAIMER,
    generate_html_report,
    generate_json_report,
    generate_markdown_report,
)
from src.utils.paths import OUTPUTS_DIR, PROJECT_ROOT


st.set_page_config(
    page_title="OcuFusion",
    page_icon="OF",
    layout="wide",
    initial_sidebar_state="expanded",
)


PAGES = [
    "1. Upload / Sample Case",
    "2. Multimodal Prediction",
    "3. Fundus Explainability",
    "4. OCT Explainability",
    "5. Tabular Feature Contribution",
    "6. Dataset Quality Summary",
    "7. Model Evaluation",
    "8. Exportable Case Report",
]

TABULAR_FIELDS = [
    "age",
    "sex",
    "visual_acuity",
    "retinal_thickness",
    "vessel_density_estimate",
    "image_quality_score",
    "signal_strength",
]

DEFAULT_TABULAR = {
    "age": 62.0,
    "sex": "F",
    "visual_acuity": 0.85,
    "retinal_thickness": 260.0,
    "vessel_density_estimate": 0.56,
    "image_quality_score": 0.85,
    "signal_strength": 8.0,
}

DISCLAIMER = (
    "This score is an exploratory biomarker-style output from a research prototype. "
    "It is not intended for care planning or real-world clinical interpretation."
)


@st.cache_data(show_spinner=False)
def load_dataset_state() -> tuple[pd.DataFrame, DatasetResolution]:
    return load_metadata_from_config(PROJECT_ROOT / "config" / "default.yaml", PROJECT_ROOT)


@st.cache_data(show_spinner=False)
def load_evaluation_summary() -> dict[str, object] | None:
    path = OUTPUTS_DIR / "models" / "evaluation_metrics.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_resource(show_spinner=False)
def load_trained_model():
    checkpoint_path = OUTPUTS_DIR / "models" / "ocufusion_demo_model.pt"
    if not checkpoint_path.exists():
        return None
    return load_prediction_model(checkpoint_path, device="cpu")


def render_styles() -> None:
    st.markdown(
        """
        <style>
          :root {
            --of-ink: #17212b;
            --of-muted: #5c6670;
            --of-line: #dce3e8;
            --of-panel: #ffffff;
            --of-blue: #356f8c;
            --of-teal: #5f8f7a;
            --of-amber: #a66a00;
            --of-red: #a23a3a;
          }
          .stApp { background: #f7f9fa; }
          .block-container { padding-top: 1.2rem; padding-bottom: 2.4rem; max-width: 1320px; }
          section[data-testid="stSidebar"] {
            background: #fbfcfd;
            border-right: 1px solid var(--of-line);
          }
          section[data-testid="stSidebar"] h1,
          section[data-testid="stSidebar"] h2,
          section[data-testid="stSidebar"] h3 {
            color: var(--of-ink);
          }
          .of-title {
            font-size: 2.08rem;
            font-weight: 760;
            margin: 0 0 .05rem;
            color: var(--of-ink);
          }
          .of-subtitle { color: #46505a; font-size: 1.02rem; margin-bottom: .85rem; }
          .of-page-kicker {
            color: var(--of-blue);
            text-transform: uppercase;
            font-size: .78rem;
            letter-spacing: .08em;
            font-weight: 700;
            margin-bottom: .15rem;
          }
          .notice {
            border-left: 4px solid var(--of-blue);
            background: #edf5f8;
            padding: .75rem .9rem;
            border-radius: 6px;
            color: #1f3540;
            margin-bottom: 1.1rem;
          }
          .section-divider {
            border-top: 1px solid var(--of-line);
            margin: 1.2rem 0;
          }
          .metric-card {
            border: 1px solid var(--of-line);
            border-radius: 8px;
            padding: .85rem .95rem .78rem;
            min-height: 92px;
            background: var(--of-panel);
            box-shadow: 0 1px 2px rgba(23,33,43,.04);
            border-top: 3px solid var(--of-blue);
          }
          .metric-label {
            font-size: .78rem;
            color: var(--of-muted);
            text-transform: uppercase;
            letter-spacing: .04em;
            margin-bottom: .25rem;
          }
          .metric-value { font-size: 1.42rem; font-weight: 720; color: var(--of-ink); }
          .metric-caption { font-size: .82rem; color: #69747e; margin-top: .15rem; }
          div[data-testid="stDataFrame"] {
            border: 1px solid var(--of-line);
            border-radius: 8px;
            overflow: hidden;
          }
          .stButton > button {
            border-radius: 8px;
            border: 1px solid #c9d4dc;
            font-weight: 650;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, caption: str | None = None) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          {f'<div class="metric-caption">{caption}</div>' if caption else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_color(risk_class: str) -> str:
    return {"low": "#2f7d50", "moderate": "#a66a00", "high": "#a23a3a"}.get(risk_class, "#555555")


def page_kicker(text: str) -> None:
    st.markdown(f'<div class="of-page-kicker">{text}</div>', unsafe_allow_html=True)


def section_divider() -> None:
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)


def initialize_custom_state() -> None:
    for key, value in DEFAULT_TABULAR.items():
        st.session_state.setdefault(f"custom_{key}", value)
    st.session_state.setdefault("custom_case_id", "CUSTOM_0001")
    st.session_state.setdefault("custom_fundus_image", None)
    st.session_state.setdefault("custom_oct_image", None)


def pil_quality_metrics(image: Image.Image) -> dict[str, float]:
    gray = np.asarray(image.convert("L").resize((224, 224), Image.BILINEAR)).astype(np.float32) / 255.0
    gy, gx = np.gradient(gray)
    return {
        "sharpness": float((np.var(gx) + np.var(gy)) * 1000.0),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
    }


def quality_warnings_for_custom(
    fundus_image: Image.Image | None,
    oct_image: Image.Image | None,
    tabular: dict[str, Any],
) -> tuple[list[str], dict[str, dict[str, float]]]:
    warnings: list[str] = []
    metrics = {
        "fundus": {"sharpness": 0.0, "brightness": 0.0, "contrast": 0.0},
        "oct": {"sharpness": 0.0, "brightness": 0.0, "contrast": 0.0},
    }
    if fundus_image is None:
        warnings.append("Missing fundus modality.")
    else:
        metrics["fundus"] = pil_quality_metrics(fundus_image)
        if metrics["fundus"]["sharpness"] < 0.18:
            warnings.append("Low fundus sharpness.")
        if metrics["fundus"]["contrast"] < 0.06:
            warnings.append("Low fundus contrast.")
    if oct_image is None:
        warnings.append("Missing OCT modality.")
    else:
        metrics["oct"] = pil_quality_metrics(oct_image)
        if metrics["oct"]["sharpness"] < 0.10:
            warnings.append("Low OCT sharpness.")
        if metrics["oct"]["contrast"] < 0.05:
            warnings.append("Low OCT contrast.")
    if float(tabular["signal_strength"]) < 5.0:
        warnings.append("Low OCT signal strength.")
    if float(tabular["image_quality_score"]) < 0.45:
        warnings.append("Very low image quality score.")
    return warnings, metrics


def tabular_from_row(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    data = dict(row)
    return {field: data[field] for field in TABULAR_FIELDS}


def get_demo_case_state(
    df: pd.DataFrame,
    case_id: str,
    metadata_path: Path,
) -> dict[str, Any]:
    row = df.loc[df["case_id"] == case_id].iloc[0]
    quality = assess_case_quality(row, metadata_path=metadata_path, project_root=PROJECT_ROOT)
    fundus_available = not bool(quality["fundus"]["missing"])
    oct_available = not bool(quality["oct"]["missing"])
    tabular = tabular_from_row(row)
    return {
        "case_id": str(row["case_id"]),
        "source": "demo",
        "case_data": {
            **row.to_dict(),
            "available_modalities": [
                name
                for name, available in [
                    ("fundus", fundus_available),
                    ("oct", oct_available),
                    ("tabular", True),
                ]
                if available
            ],
            "missing_modalities": [
                name
                for name, available in [
                    ("fundus", fundus_available),
                    ("oct", oct_available),
                    ("tabular", True),
                ]
                if not available
            ],
        },
        "fundus_input": None if not fundus_available else quality["fundus_path"],
        "oct_input": None if not oct_available else quality["oct_path"],
        "tabular": tabular,
        "quality_warnings": quality["warnings"],
        "quality_metrics": {"fundus": quality["fundus"], "oct": quality["oct"]},
        "missing_modalities": [
            name
            for name, available in [
                ("fundus", fundus_available),
                ("oct", oct_available),
                ("tabular", True),
            ]
            if not available
        ],
    }


def get_custom_case_state() -> dict[str, Any]:
    tabular = {
        "age": float(st.session_state["custom_age"]),
        "sex": str(st.session_state["custom_sex"]),
        "visual_acuity": float(st.session_state["custom_visual_acuity"]),
        "retinal_thickness": float(st.session_state["custom_retinal_thickness"]),
        "vessel_density_estimate": float(st.session_state["custom_vessel_density_estimate"]),
        "image_quality_score": float(st.session_state["custom_image_quality_score"]),
        "signal_strength": float(st.session_state["custom_signal_strength"]),
    }
    fundus_image = st.session_state.get("custom_fundus_image")
    oct_image = st.session_state.get("custom_oct_image")
    warnings, metrics = quality_warnings_for_custom(fundus_image, oct_image, tabular)
    missing = [
        name
        for name, value in [("fundus", fundus_image), ("oct", oct_image), ("tabular", tabular)]
        if value is None
    ]
    available = [name for name in ["fundus", "oct", "tabular"] if name not in missing]
    case_data = {
        "case_id": st.session_state["custom_case_id"],
        **tabular,
        "available_modalities": available,
        "missing_modalities": missing,
        "source": "custom",
    }
    return {
        "case_id": st.session_state["custom_case_id"],
        "source": "custom",
        "case_data": case_data,
        "fundus_input": fundus_image,
        "oct_input": oct_image,
        "tabular": tabular,
        "quality_warnings": warnings,
        "quality_metrics": metrics,
        "missing_modalities": missing,
    }


def get_current_case(df: pd.DataFrame, dataset_resolution: DatasetResolution) -> dict[str, Any]:
    if st.session_state.get("input_mode", "Demo sample") == "Custom/upload":
        return get_custom_case_state()
    case_id = st.session_state.get("sample_case_id", str(df.iloc[0]["case_id"]))
    return get_demo_case_state(df, case_id, dataset_resolution.metadata_path)


def render_header(dataset_resolution: DatasetResolution) -> None:
    st.markdown('<div class="of-title">OcuFusion</div>', unsafe_allow_html=True)
    st.markdown('<div class="of-subtitle">Multimodal Retinal Imaging Biomarker Explorer</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="notice">{DISCLAIMER}</div>', unsafe_allow_html=True)
    for message in dataset_resolution.messages:
        st.warning(message)


def render_sidebar(df: pd.DataFrame, dataset_resolution: DatasetResolution) -> str:
    with st.sidebar:
        st.markdown("## OcuFusion")
        st.caption("Multimodal biomarker explorer")
        page = st.radio("Page", PAGES, label_visibility="collapsed")
        section_divider()
        st.caption(f"Dataset source: {dataset_resolution.active_source}")
        st.radio("Input mode", ["Demo sample", "Custom/upload"], key="input_mode")
        if st.session_state.get("input_mode") == "Demo sample":
            st.selectbox("Sample case", df["case_id"].tolist(), key="sample_case_id")
        else:
            st.caption("Configure uploads and tabular values on page 1.")
        section_divider()
        st.caption("Research prototype. Exploratory outputs only.")
    return page


def render_image_preview(label: str, image_input: Any, missing_text: str) -> None:
    st.subheader(label)
    if image_input is None:
        st.info(missing_text)
    else:
        st.image(image_input, width="stretch", clamp=True)


def render_tabular_table(tabular: dict[str, Any]) -> None:
    st.dataframe(
        pd.DataFrame([{"feature": key, "value": str(value)} for key, value in tabular.items()]),
        hide_index=True,
        width="stretch",
    )


def get_prediction(model, case_state: dict[str, Any]) -> dict[str, Any] | None:
    if model is None:
        return None
    result = predict_case(
        model=model,
        fundus_image=case_state["fundus_input"],
        oct_image=case_state["oct_input"],
        tabular_features=case_state["tabular"],
        device="cpu",
    )
    merged_warnings = list(dict.fromkeys(case_state["quality_warnings"] + result["quality_warnings"]))
    result["quality_warnings"] = merged_warnings
    result["missing_modalities"] = case_state["missing_modalities"]
    return result


def run_case_ablation(model, case_state: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
    if model is None:
        return None
    return run_modality_ablation_case(
        model=model,
        fundus_image=case_state["fundus_input"],
        oct_image=case_state["oct_input"],
        tabular_features=case_state["tabular"],
        device="cpu",
    )


def gauge_chart(score: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"valueformat": ".3f"},
            gauge={
                "axis": {"range": [0, 1]},
                "bar": {"color": "#356f8c"},
                "steps": [
                    {"range": [0, 0.33], "color": "#dcefe3"},
                    {"range": [0.33, 0.66], "color": "#f7e6c7"},
                    {"range": [0.66, 1.0], "color": "#f1d2d2"},
                ],
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=10))
    return fig


def ablation_dataframe(ablation: dict[str, dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "setting": key.replace("_", " "),
                "score": value["ocular_biomarker_risk_score"],
                "confidence": value["model_confidence"],
                "risk_class": value["risk_class"],
            }
            for key, value in ablation.items()
        ]
    )


def ablation_explanation(df: pd.DataFrame) -> str:
    all_row = df.loc[df["setting"] == "all modalities"].iloc[0]
    single_rows = df[df["setting"].isin(["fundus only", "oct only", "tabular only"])]
    best_single = single_rows.sort_values("confidence", ascending=False).iloc[0]
    if float(all_row["confidence"]) >= float(best_single["confidence"]):
        return (
            "The all-modality prediction produced higher confidence than the strongest single-modality run, "
            "suggesting that fusion improved prediction stability for this case."
        )
    return (
        f"The {best_single['setting']} run produced the highest single-modality confidence. "
        "This case may be driven strongly by one modality, while the fusion output still integrates all available evidence."
    )


def page_upload_sample(df: pd.DataFrame, dataset_resolution: DatasetResolution, case_state: dict[str, Any]) -> None:
    page_kicker("Case setup")
    st.header("Upload / Sample Case")
    st.write("Select a built-in synthetic sample or configure custom fundus, OCT, and tabular inputs.")

    if st.session_state.get("input_mode") == "Demo sample":
        st.info(f"Selected sample case: {st.session_state.get('sample_case_id', case_state['case_id'])}. Use the sidebar to choose another demo case.")
    else:
        st.text_input("Case ID", key="custom_case_id")
        upload_cols = st.columns(2)
        with upload_cols[0]:
            fundus_upload = st.file_uploader("Upload fundus image", type=["png", "jpg", "jpeg"], key="fundus_upload")
            if fundus_upload is not None:
                st.session_state["custom_fundus_image"] = Image.open(fundus_upload).convert("RGB").copy()
            if st.button("Clear fundus image"):
                st.session_state["custom_fundus_image"] = None
        with upload_cols[1]:
            oct_upload = st.file_uploader("Upload OCT image", type=["png", "jpg", "jpeg"], key="oct_upload")
            if oct_upload is not None:
                st.session_state["custom_oct_image"] = Image.open(oct_upload).convert("L").copy()
            if st.button("Clear OCT image"):
                st.session_state["custom_oct_image"] = None

        st.subheader("Manual tabular features")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.number_input("age", min_value=18.0, max_value=100.0, step=1.0, key="custom_age")
            st.selectbox("sex", ["F", "M"], key="custom_sex")
            st.number_input("visual_acuity", min_value=0.0, max_value=1.5, step=0.01, key="custom_visual_acuity")
        with c2:
            st.number_input("retinal_thickness", min_value=120.0, max_value=450.0, step=1.0, key="custom_retinal_thickness")
            st.number_input(
                "vessel_density_estimate",
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                key="custom_vessel_density_estimate",
            )
        with c3:
            st.number_input("image_quality_score", min_value=0.0, max_value=1.0, step=0.01, key="custom_image_quality_score")
            st.number_input("signal_strength", min_value=0.0, max_value=12.0, step=0.1, key="custom_signal_strength")
        case_state = get_custom_case_state()

    section_divider()
    preview_cols = st.columns(2)
    with preview_cols[0]:
        render_image_preview("Fundus preview", case_state["fundus_input"], "No fundus image available.")
    with preview_cols[1]:
        render_image_preview("OCT preview", case_state["oct_input"], "No OCT image available.")

    detail_cols = st.columns([1, 1])
    with detail_cols[0]:
        st.subheader("Tabular features")
        render_tabular_table(case_state["tabular"])
    with detail_cols[1]:
        st.subheader("Modality status")
        status_df = pd.DataFrame(
            [
                {"modality": "fundus", "available": "fundus" not in case_state["missing_modalities"]},
                {"modality": "oct", "available": "oct" not in case_state["missing_modalities"]},
                {"modality": "tabular", "available": "tabular" not in case_state["missing_modalities"]},
            ]
        )
        st.dataframe(status_df, hide_index=True, width="stretch")
        if case_state["quality_warnings"]:
            st.warning("\n".join(f"- {warning}" for warning in case_state["quality_warnings"]))
        else:
            st.success("No quality warnings for the current case.")


def page_prediction(model, case_state: dict[str, Any]) -> None:
    page_kicker("Exploratory biomarker score")
    st.header("Multimodal Prediction")
    st.info(DISCLAIMER)
    if model is None:
        st.warning("No trained model found. Run `python -m src.models.train --epochs 10 --batch-size 32`.")
        return
    prediction = get_prediction(model, case_state)
    if prediction is None:
        return

    top_cols = st.columns([1.15, 1, 1, 1])
    with top_cols[0]:
        st.plotly_chart(gauge_chart(prediction["ocular_biomarker_risk_score"]), width="stretch")
    with top_cols[1]:
        metric_card("Exploratory class", str(prediction["risk_class"]).upper())
    with top_cols[2]:
        metric_card("Model confidence", f"{prediction['model_confidence']:.3f}")
    with top_cols[3]:
        metric_card("Top modality contribution", str(prediction["most_influential_modality"]).upper())

    prob_df = pd.DataFrame(
        [{"class": key, "probability": value} for key, value in prediction["risk_probabilities"].items()]
    )
    contrib_df = pd.DataFrame(
        [{"modality": key, "contribution": value} for key, value in prediction["modality_contributions"].items()]
    )
    chart_cols = st.columns(2)
    with chart_cols[0]:
        fig = px.bar(
            prob_df,
            x="class",
            y="probability",
            color="class",
            color_discrete_map={"low": "#2f7d50", "moderate": "#a66a00", "high": "#a23a3a"},
        )
        fig.update_layout(height=300, margin=dict(l=8, r=8, t=10, b=8), showlegend=False)
        st.plotly_chart(fig, width="stretch")
    with chart_cols[1]:
        fig = px.bar(
            contrib_df,
            x="modality",
            y="contribution",
            color="modality",
            color_discrete_sequence=["#b05f45", "#5f8f6f", "#4f6f8f"],
        )
        fig.update_layout(height=300, margin=dict(l=8, r=8, t=10, b=8), showlegend=False)
        st.plotly_chart(fig, width="stretch")

    if prediction["quality_warnings"]:
        st.warning("Image-quality warning\n\n" + "\n".join(f"- {warning}" for warning in prediction["quality_warnings"]))
    if prediction["missing_modalities"]:
        st.info("Missing modalities: " + ", ".join(prediction["missing_modalities"]))

    section_divider()
    st.subheader("Modality ablation")
    if st.button("Run modality ablation", width="stretch"):
        st.session_state["last_ablation"] = run_case_ablation(model, case_state)
    ablation = st.session_state.get("last_ablation")
    if ablation:
        ablation_df = ablation_dataframe(ablation)
        ablation_cols = st.columns(2)
        with ablation_cols[0]:
            fig = px.bar(ablation_df, x="setting", y="score", color="risk_class", color_discrete_map={"low": "#2f7d50", "moderate": "#a66a00", "high": "#a23a3a"})
            fig.update_layout(height=330, margin=dict(l=8, r=8, t=10, b=8), xaxis_title="")
            st.plotly_chart(fig, width="stretch")
        with ablation_cols[1]:
            fig = px.bar(ablation_df, x="setting", y="confidence", color="setting", color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(height=330, margin=dict(l=8, r=8, t=10, b=8), showlegend=False, xaxis_title="")
            st.plotly_chart(fig, width="stretch")
        st.dataframe(ablation_df, hide_index=True, width="stretch")
        st.info(ablation_explanation(ablation_df))


def page_fundus_explainability(model, case_state: dict[str, Any]) -> None:
    page_kicker("Model-behavior visualization")
    st.header("Fundus Explainability")
    st.write("The heatmap highlights fundus regions that influenced the model output. It should be interpreted as model-behavior visualization for this research prototype, not as real-world evidence.")
    if model is None:
        st.warning("No trained model found.")
        return
    if case_state["fundus_input"] is None:
        st.info("No fundus image is available for this case.")
        return
    maps = fundus_gradcam(model, case_state["fundus_input"], case_state["oct_input"], case_state["tabular"], device="cpu")
    cols = st.columns(3)
    with cols[0]:
        st.image(maps["original"], caption="Fundus image", width="stretch")
    with cols[1]:
        st.image(maps["heatmap"], caption="Grad-CAM heatmap", width="stretch", clamp=True)
    with cols[2]:
        st.image(maps["overlay"], caption="Overlay", width="stretch")


def page_oct_explainability(model, case_state: dict[str, Any]) -> None:
    page_kicker("Model-behavior visualization")
    st.header("OCT Explainability")
    st.write("The OCT heatmap shows image regions that affected the model's biomarker-style score. It does not identify real-world ocular findings.")
    if model is None:
        st.warning("No trained model found.")
        return
    if case_state["oct_input"] is None:
        st.info("No OCT image is available for this case.")
        return
    maps = oct_saliency_map(model, case_state["fundus_input"], case_state["oct_input"], case_state["tabular"], device="cpu")
    cols = st.columns(3)
    with cols[0]:
        st.image(maps["original"], caption="OCT image", width="stretch")
    with cols[1]:
        st.image(maps["heatmap"], caption="OCT saliency map", width="stretch", clamp=True)
    with cols[2]:
        st.image(maps["overlay"], caption="Overlay", width="stretch")


def page_tabular_contribution(model, case_state: dict[str, Any]) -> None:
    page_kicker("Transparent tabular perturbation")
    st.header("Tabular Feature Contribution")
    if model is None:
        st.warning("No trained model found.")
        return
    prediction = get_prediction(model, case_state)
    features = prediction["top_tabular_features"] if prediction else []
    if not features:
        st.info("No tabular feature contribution result is available.")
        return
    feature_df = pd.DataFrame(features)
    cols = st.columns([1, 1])
    with cols[0]:
        fig = px.bar(
            feature_df,
            x="importance",
            y="feature",
            orientation="h",
            color="direction",
            color_discrete_map={"increased risk": "#a23a3a", "decreased risk": "#2f7d50", "neutral": "#6d7780"},
        )
        fig.update_layout(height=360, margin=dict(l=8, r=8, t=10, b=8), yaxis_title="", xaxis_title="Absolute score change")
        st.plotly_chart(fig, width="stretch")
    with cols[1]:
        st.subheader("Current case values")
        render_tabular_table(case_state["tabular"])
    st.dataframe(feature_df, hide_index=True, width="stretch")
    st.caption("Importance is estimated by perturbing one normalized tabular feature at a time and measuring the score change.")


def page_dataset_quality(df: pd.DataFrame, dataset_resolution: DatasetResolution) -> None:
    page_kicker("Synthetic demo cohort")
    st.header("Dataset Quality Summary")
    cols = st.columns(4)
    with cols[0]:
        metric_card("Cases", str(len(df)))
    with cols[1]:
        metric_card("Mean age", f"{df['age'].mean():.1f}")
    with cols[2]:
        metric_card("Mean score", f"{df['synthetic_biomarker_score'].mean():.3f}")
    with cols[3]:
        metric_card("OOD flags", str(int(df["ood_flag"].sum())))

    st.subheader("Distributions")
    chart_cols = st.columns(2)
    with chart_cols[0]:
        st.plotly_chart(px.histogram(df, x="synthetic_biomarker_score", color="risk_class", nbins=30), width="stretch")
        st.plotly_chart(px.bar(df["risk_class"].value_counts().reset_index(), x="risk_class", y="count"), width="stretch")
    with chart_cols[1]:
        st.plotly_chart(px.histogram(df, x="age", nbins=28), width="stretch")
        st.plotly_chart(px.histogram(df, x="image_quality_score", nbins=30), width="stretch")

    scatter_cols = st.columns(2)
    with scatter_cols[0]:
        st.plotly_chart(px.scatter(df, x="retinal_thickness", y="synthetic_biomarker_score", color="risk_class"), width="stretch")
    with scatter_cols[1]:
        st.plotly_chart(px.scatter(df, x="vessel_density_estimate", y="synthetic_biomarker_score", color="risk_class"), width="stretch")

    st.subheader("Missing modality simulation")
    st.write("Training uses random modality dropout by default: fundus dropout probability 0.15 and OCT dropout probability 0.15.")
    actual_missing = []
    for _, row in df.head(100).iterrows():
        quality = assess_case_quality(row, metadata_path=dataset_resolution.metadata_path, project_root=PROJECT_ROOT)
        actual_missing.append(quality["missing_modalities"])
    missing_fundus = sum(1 for item in actual_missing if item["missing_fundus"])
    missing_oct = sum(1 for item in actual_missing if item["missing_oct"])
    st.dataframe(
        pd.DataFrame(
            [
                {"modality": "fundus", "missing in first 100 checked cases": missing_fundus, "training dropout probability": 0.15},
                {"modality": "oct", "missing in first 100 checked cases": missing_oct, "training dropout probability": 0.15},
            ]
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Example images")
    examples = df.sample(n=min(4, len(df)), random_state=7)
    image_cols = st.columns(4)
    for idx, (_, row) in enumerate(examples.iterrows()):
        with image_cols[idx]:
            st.image(str(PROJECT_ROOT / row["fundus_path"]), caption=f"{row['case_id']} fundus", width="stretch")
            st.image(str(PROJECT_ROOT / row["oct_path"]), caption=f"{row['case_id']} OCT", width="stretch")


def page_model_evaluation() -> None:
    page_kicker("Experiment metrics")
    st.header("Model Evaluation")
    evaluation = load_evaluation_summary()
    if evaluation is None:
        st.warning(
            "No trained model found. Run:\n\n"
            "python -m src.models.train --epochs 10 --batch-size 32\n\n"
            "python -m src.models.evaluate"
        )
        return

    all_metrics = evaluation["all_modalities"]
    cols = st.columns(4)
    with cols[0]:
        metric_card("MAE", f"{all_metrics['regression']['mae']:.3f}")
    with cols[1]:
        metric_card("RMSE", f"{all_metrics['regression']['rmse']:.3f}")
    with cols[2]:
        metric_card("Accuracy", f"{all_metrics['classification']['accuracy']:.3f}")
    with cols[3]:
        metric_card("Macro F1", f"{all_metrics['classification']['macro_f1']:.3f}")

    detail_cols = st.columns(4)
    with detail_cols[0]:
        metric_card("R2", f"{all_metrics['regression']['r2']:.3f}")
    with detail_cols[1]:
        metric_card("Balanced Acc.", f"{all_metrics['classification']['balanced_accuracy']:.3f}")
    with detail_cols[2]:
        metric_card("Avg confidence", f"{all_metrics['confidence']['average_confidence']:.3f}")
    with detail_cols[3]:
        metric_card("Low confidence", str(all_metrics["confidence"]["low_confidence_case_count"]))

    st.subheader("Evaluation figures")
    figures = evaluation.get("figures", {})
    figure_cols = st.columns(2)
    for idx, (label, figure_path) in enumerate(figures.items()):
        path = Path(figure_path)
        if path.exists():
            with figure_cols[idx % 2]:
                st.image(str(path), caption=label.replace("_", " ").title(), width="stretch")

    st.subheader("Confusion matrix")
    matrix = np.array(all_metrics["classification"]["confusion_matrix"])
    fig = px.imshow(matrix, text_auto=True, x=["low", "moderate", "high"], y=["low", "moderate", "high"], color_continuous_scale="Blues")
    fig.update_layout(height=360, xaxis_title="Predicted", yaxis_title="True")
    st.plotly_chart(fig, width="stretch")


def page_export_report(model, case_state: dict[str, Any]) -> None:
    page_kicker("Portable research artifact")
    st.header("Exportable Case Report")
    if model is None:
        st.warning("No trained model found. Train a model before exporting a model-based case report.")
        return
    prediction = get_prediction(model, case_state)
    if prediction is None:
        return
    ablation = st.session_state.get("last_ablation")
    if ablation is None:
        st.info("No ablation result found for this session. A fresh ablation summary will be generated for the report.")
        ablation = run_case_ablation(model, case_state)
        st.session_state["last_ablation"] = ablation

    summary_cols = st.columns(4)
    with summary_cols[0]:
        metric_card("Score", f"{prediction['ocular_biomarker_risk_score']:.3f}")
    with summary_cols[1]:
        metric_card("Exploratory class", str(prediction["risk_class"]).upper())
    with summary_cols[2]:
        metric_card("Model confidence", f"{prediction['model_confidence']:.3f}")
    with summary_cols[3]:
        metric_card("Top modality", str(prediction["most_influential_modality"]).upper())

    st.write(REPORT_DISCLAIMER)
    format_choice = st.multiselect("Export formats", ["Markdown", "HTML", "JSON"], default=["Markdown", "HTML", "JSON"])
    if st.button("Generate report files", width="stretch"):
        generated: list[tuple[str, Path]] = []
        if "Markdown" in format_choice:
            generated.append(("Markdown", generate_markdown_report(prediction, ablation, case_state["case_data"])))
        if "HTML" in format_choice:
            generated.append(("HTML", generate_html_report(prediction, ablation, case_state["case_data"])))
        if "JSON" in format_choice:
            generated.append(("JSON", generate_json_report(prediction, ablation, case_state["case_data"])))
        st.session_state["generated_reports"] = [(label, str(path)) for label, path in generated]

    for label, path_text in st.session_state.get("generated_reports", []):
        path = Path(path_text)
        if not path.exists():
            continue
        st.success(f"{label} report saved to {path.relative_to(PROJECT_ROOT)}")
        mime = {"Markdown": "text/markdown", "HTML": "text/html", "JSON": "application/json"}[label]
        st.download_button(
            f"Download {label}",
            data=path.read_text(encoding="utf-8"),
            file_name=path.name,
            mime=mime,
            width="stretch",
        )


def main() -> None:
    render_styles()
    initialize_custom_state()
    df, dataset_resolution = load_dataset_state()
    st.session_state.setdefault("sample_case_id", str(df.iloc[0]["case_id"]))
    page = render_sidebar(df, dataset_resolution)
    render_header(dataset_resolution)
    case_state = get_current_case(df, dataset_resolution)
    model = load_trained_model()

    if page == PAGES[0]:
        page_upload_sample(df, dataset_resolution, case_state)
    elif page == PAGES[1]:
        page_prediction(model, case_state)
    elif page == PAGES[2]:
        page_fundus_explainability(model, case_state)
    elif page == PAGES[3]:
        page_oct_explainability(model, case_state)
    elif page == PAGES[4]:
        page_tabular_contribution(model, case_state)
    elif page == PAGES[5]:
        page_dataset_quality(df, dataset_resolution)
    elif page == PAGES[6]:
        page_model_evaluation()
    elif page == PAGES[7]:
        page_export_report(model, case_state)


if __name__ == "__main__":
    main()
