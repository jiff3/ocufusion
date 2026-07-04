import numpy as np
import torch

from src.explainability.gradcam import fundus_gradcam
from src.explainability.modality_ablation import run_modality_ablation_case
from src.explainability.saliency import oct_saliency_map
from src.models.fusion_model import OcuFusionModel
from src.models.predict import predict_case


def _model():
    model = OcuFusionModel()
    model.eval()
    return model


def test_predict_case_schema_with_missing_oct():
    model = _model()
    output = predict_case(
        model=model,
        fundus_image=torch.rand(3, 224, 224),
        oct_image=None,
        tabular_features=torch.rand(7),
        device="cpu",
    )

    assert set(
        [
            "ocular_biomarker_risk_score",
            "risk_class",
            "risk_probabilities",
            "model_confidence",
            "most_influential_modality",
            "modality_contributions",
            "quality_warnings",
            "top_tabular_features",
            "missing_modalities",
        ]
    ).issubset(output.keys())
    assert 0.0 <= output["ocular_biomarker_risk_score"] <= 1.0
    assert output["risk_class"] in {"low", "moderate", "high"}
    assert "oct" in output["missing_modalities"]
    assert len(output["top_tabular_features"]) > 0


def test_model_modality_ablation_returns_all_settings():
    model = _model()
    results = run_modality_ablation_case(
        model=model,
        fundus_image=torch.rand(3, 224, 224),
        oct_image=torch.rand(1, 224, 224),
        tabular_features=torch.rand(7),
        device="cpu",
    )

    assert set(results.keys()) == {
        "all_modalities",
        "fundus_only",
        "oct_only",
        "tabular_only",
        "fundus_oct",
        "fundus_tabular",
        "oct_tabular",
    }
    assert all("ocular_biomarker_risk_score" in result for result in results.values())


def test_visual_explanations_return_overlay_arrays():
    model = _model()
    fundus = np.random.rand(224, 224, 3).astype(np.float32)
    oct_image = np.random.rand(224, 224).astype(np.float32)
    tabular = torch.rand(7)

    fundus_maps = fundus_gradcam(model, fundus_image=fundus, oct_image=oct_image, tabular_features=tabular)
    oct_maps = oct_saliency_map(model, fundus_image=fundus, oct_image=oct_image, tabular_features=tabular)

    assert fundus_maps["original"].shape == (224, 224, 3)
    assert fundus_maps["heatmap"].shape == (224, 224)
    assert fundus_maps["overlay"].shape == (224, 224, 3)
    assert oct_maps["original"].shape == (224, 224, 3)
    assert oct_maps["heatmap"].shape == (224, 224)
    assert oct_maps["overlay"].shape == (224, 224, 3)
