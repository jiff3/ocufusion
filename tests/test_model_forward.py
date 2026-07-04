import torch

from src.models.fusion_model import OcuFusionModel


def test_model_forward_shapes():
    model = OcuFusionModel()
    outputs = model(
        fundus=torch.rand(2, 3, 224, 224),
        oct_image=torch.rand(2, 1, 224, 224),
        tabular=torch.rand(2, 7),
        modality_mask=torch.ones(2, 3),
    )

    assert outputs["score"].shape == (2,)
    assert outputs["ocular_biomarker_risk_score"].shape == (2,)
    assert outputs["risk_logits"].shape == (2, 3)
    assert outputs["risk_class_probabilities"].shape == (2, 3)
    assert outputs["confidence"].shape == (2,)
    assert outputs["modality_contributions"].shape == (2, 3)
    assert torch.all(outputs["score"] >= 0)
    assert torch.all(outputs["score"] <= 1)
    assert torch.allclose(outputs["risk_class_probabilities"].sum(dim=1), torch.ones(2), atol=1e-5)
    assert torch.allclose(outputs["modality_contributions"].sum(dim=1), torch.ones(2), atol=1e-5)


def test_model_forward_missing_modality_cases():
    model = OcuFusionModel()
    model.eval()
    batch_size = 2
    fundus = torch.rand(batch_size, 3, 224, 224)
    oct_image = torch.rand(batch_size, 1, 224, 224)
    tabular = torch.rand(batch_size, 7)
    cases = [
        (fundus, oct_image, tabular, torch.tensor([[1.0, 1.0, 1.0]]).repeat(batch_size, 1)),
        (fundus, None, tabular, torch.tensor([[1.0, 0.0, 1.0]]).repeat(batch_size, 1)),
        (None, oct_image, tabular, torch.tensor([[0.0, 1.0, 1.0]]).repeat(batch_size, 1)),
        (fundus, None, None, torch.tensor([[1.0, 0.0, 0.0]]).repeat(batch_size, 1)),
        (None, oct_image, None, torch.tensor([[0.0, 1.0, 0.0]]).repeat(batch_size, 1)),
        (None, None, tabular, torch.tensor([[0.0, 0.0, 1.0]]).repeat(batch_size, 1)),
        (fundus, oct_image, None, torch.tensor([[1.0, 1.0, 0.0]]).repeat(batch_size, 1)),
    ]

    with torch.no_grad():
        for fundus_input, oct_input, tabular_input, mask in cases:
            outputs = model(
                fundus=fundus_input,
                oct_image=oct_input,
                tabular=tabular_input,
                modality_mask=mask,
            )
            assert outputs["ocular_biomarker_risk_score"].shape == (batch_size,)
            assert outputs["risk_class_probabilities"].shape == (batch_size, 3)
            assert outputs["modality_contributions"].shape == (batch_size, 3)
            assert torch.all(outputs["modality_contributions"][mask == 0.0] == 0.0)
