from __future__ import annotations

import numpy as np
import torch

from src.explainability.gradcam import overlay_heatmap
from src.models.predict import prepare_fundus_input, prepare_oct_input, prepare_tabular_input


def _normalize_map(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.detach()
    min_value = tensor.amin(dim=(-2, -1), keepdim=True)
    max_value = tensor.amax(dim=(-2, -1), keepdim=True)
    return (tensor - min_value) / (max_value - min_value).clamp_min(1e-6)


def _oct_tensor_to_rgb(tensor: torch.Tensor) -> np.ndarray:
    image = tensor.detach().cpu()[0, 0].clamp(0, 1).numpy()
    return np.repeat(image[..., None], 3, axis=2).astype(np.float32)


def input_saliency(
    model: torch.nn.Module,
    fundus: torch.Tensor | None,
    oct_image: torch.Tensor | None,
    clinical: torch.Tensor | None,
    modality_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    model.eval()
    fundus = fundus.clone().detach().requires_grad_(True) if fundus is not None else None
    oct_image = oct_image.clone().detach().requires_grad_(True) if oct_image is not None else None
    clinical = clinical.clone().detach().requires_grad_(True) if clinical is not None else None
    outputs = model(fundus=fundus, oct_image=oct_image, tabular=clinical, modality_mask=modality_mask)
    outputs["ocular_biomarker_risk_score"].sum().backward()
    return {
        "fundus_saliency": None if fundus is None else _normalize_map(fundus.grad.detach().abs().amax(dim=1, keepdim=True)),
        "oct_saliency": None if oct_image is None else _normalize_map(oct_image.grad.detach().abs()),
    }


def oct_saliency_map(
    model: torch.nn.Module,
    fundus_image=None,
    oct_image=None,
    tabular_features=None,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    if oct_image is None:
        raise ValueError("oct_image is required for OCT saliency.")
    device = torch.device(device)
    model = model.to(device)
    model.eval()

    fundus = prepare_fundus_input(fundus_image)
    oct_tensor = prepare_oct_input(oct_image)
    tabular = prepare_tabular_input(tabular_features)
    fundus = fundus.to(device) if fundus is not None else None
    oct_tensor = oct_tensor.to(device).requires_grad_(True)
    tabular = tabular.to(device) if tabular is not None else None
    mask = torch.tensor(
        [
            1.0 if fundus is not None else 0.0,
            1.0,
            1.0 if tabular is not None else 0.0,
        ],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    model.zero_grad(set_to_none=True)
    outputs = model(fundus=fundus, oct_image=oct_tensor, tabular=tabular, modality_mask=mask)
    outputs["ocular_biomarker_risk_score"].sum().backward()
    heatmap = _normalize_map(oct_tensor.grad.detach().abs())[0, 0].cpu().numpy().astype(np.float32)
    original = _oct_tensor_to_rgb(oct_tensor)
    overlay = overlay_heatmap(original, heatmap, alpha=0.48, cmap_name="viridis")
    return {
        "original": original,
        "heatmap": heatmap,
        "overlay": overlay,
    }
