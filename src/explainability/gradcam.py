from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps

from src.models.predict import prepare_fundus_input, prepare_oct_input, prepare_tabular_input


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._forward_handle = target_layer.register_forward_hook(self._save_activation)
        self._backward_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _input, output) -> None:
        self.activations = output

    def _save_gradient(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0]

    def remove_hooks(self) -> None:
        self._forward_handle.remove()
        self._backward_handle.remove()

    def __call__(self, output_score: torch.Tensor, spatial_size: tuple[int, int]) -> torch.Tensor:
        if self.activations is None:
            raise RuntimeError("No activations captured. Run a forward pass before calling GradCAM.")
        self.model.zero_grad(set_to_none=True)
        output_score.sum().backward(retain_graph=True)
        if self.gradients is None:
            raise RuntimeError("No gradients captured for the target layer.")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=spatial_size, mode="bilinear", align_corners=False)
        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)
        return (cam - cam_min) / (cam_max - cam_min).clamp_min(1e-6)


def _tensor_to_rgb_image(tensor: torch.Tensor) -> np.ndarray:
    image = tensor.detach().cpu()[0]
    image = image.clamp(0, 1).permute(1, 2, 0).numpy()
    return image.astype(np.float32)


def _colorize_heatmap(heatmap: np.ndarray, cmap_name: str = "magma") -> np.ndarray:
    cmap = colormaps[cmap_name]
    return cmap(np.clip(heatmap, 0, 1))[..., :3].astype(np.float32)


def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.42,
    cmap_name: str = "magma",
) -> np.ndarray:
    color_heatmap = _colorize_heatmap(heatmap, cmap_name=cmap_name)
    return np.clip((1 - alpha) * image + alpha * color_heatmap, 0, 1).astype(np.float32)


def fundus_gradcam(
    model: torch.nn.Module,
    fundus_image,
    oct_image=None,
    tabular_features=None,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    fundus = prepare_fundus_input(fundus_image)
    if fundus is None:
        raise ValueError("fundus_image is required for fundus Grad-CAM.")
    oct_tensor = prepare_oct_input(oct_image)
    tabular = prepare_tabular_input(tabular_features)

    fundus = fundus.to(device).requires_grad_(True)
    oct_tensor = oct_tensor.to(device) if oct_tensor is not None else None
    tabular = tabular.to(device) if tabular is not None else None
    mask = torch.tensor(
        [
            1.0,
            1.0 if oct_tensor is not None else 0.0,
            1.0 if tabular is not None else 0.0,
        ],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    target_layer = model.fundus_encoder.features[-1]
    gradcam = GradCAM(model, target_layer)
    try:
        outputs = model(fundus=fundus, oct_image=oct_tensor, tabular=tabular, modality_mask=mask)
        cam = gradcam(outputs["ocular_biomarker_risk_score"], spatial_size=fundus.shape[-2:])
    finally:
        gradcam.remove_hooks()

    heatmap = cam.detach().cpu()[0, 0].numpy().astype(np.float32)
    original = _tensor_to_rgb_image(fundus)
    overlay = overlay_heatmap(original, heatmap)
    return {
        "original": original,
        "heatmap": heatmap,
        "overlay": overlay,
    }
