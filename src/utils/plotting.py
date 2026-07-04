from __future__ import annotations

import pandas as pd
import plotly.express as px


RISK_COLORS = {"low": "#2f7d50", "moderate": "#a66a00", "high": "#a23a3a"}


def score_histogram(metadata: pd.DataFrame):
    return px.histogram(
        metadata,
        x="synthetic_biomarker_score",
        color="risk_class",
        nbins=30,
        color_discrete_map=RISK_COLORS,
    )


def clinical_scatter(metadata: pd.DataFrame):
    return px.scatter(
        metadata,
        x="retinal_thickness",
        y="vessel_density_estimate",
        color="risk_class",
        size="image_quality_score",
        hover_data=["case_id", "age", "signal_strength"],
        color_discrete_map=RISK_COLORS,
    )
