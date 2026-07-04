from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from src.models.encoders import FundusCNNEncoder, OCTCNNEncoder, TabularEncoder


class OcuFusionModel(nn.Module):
    def __init__(
        self,
        clinical_features: int = 7,
        tabular_features: int | None = None,
        fundus_embedding_dim: int = 128,
        oct_embedding_dim: int = 128,
        image_embedding_dim: int | None = None,
        tabular_embedding_dim: int = 64,
        fusion_hidden_dim: int = 192,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if image_embedding_dim is not None:
            fundus_embedding_dim = image_embedding_dim
            oct_embedding_dim = image_embedding_dim
        self.tabular_features = tabular_features or clinical_features
        self.fundus_embedding_dim = fundus_embedding_dim
        self.oct_embedding_dim = oct_embedding_dim
        self.image_embedding_dim = fundus_embedding_dim
        self.tabular_embedding_dim = tabular_embedding_dim
        self.fusion_hidden_dim = fusion_hidden_dim
        self.fusion_output_dim = max(32, fusion_hidden_dim // 2)
        self.fundus_encoder = FundusCNNEncoder(embedding_dim=fundus_embedding_dim)
        self.oct_encoder = OCTCNNEncoder(in_channels=1, embedding_dim=oct_embedding_dim)
        self.tabular_encoder = TabularEncoder(
            in_features=self.tabular_features,
            embedding_dim=tabular_embedding_dim,
            dropout=dropout,
        )
        self.clinical_encoder = self.tabular_encoder
        fused_dim = fundus_embedding_dim + oct_embedding_dim + tabular_embedding_dim + 3
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, self.fusion_output_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.score_head = nn.Linear(self.fusion_output_dim, 1)
        self.risk_head = nn.Linear(self.fusion_output_dim, 3)
        self.modality_gate = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 3),
        )

    def _infer_batch_context(
        self,
        fundus: torch.Tensor | None,
        oct_image: torch.Tensor | None,
        tabular: torch.Tensor | None,
        modality_mask: torch.Tensor | None,
    ) -> tuple[int, torch.device, torch.dtype]:
        for tensor in [fundus, oct_image, tabular, modality_mask]:
            if tensor is not None:
                return tensor.shape[0], tensor.device, tensor.dtype if tensor.is_floating_point() else torch.float32
        raise ValueError("At least one modality tensor or modality_mask is required.")

    def _zero_embedding(
        self,
        batch_size: int,
        dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return torch.zeros((batch_size, dim), device=device, dtype=dtype)

    def _prepare_mask(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        fundus: torch.Tensor | None,
        oct_image: torch.Tensor | None,
        tabular: torch.Tensor | None,
        modality_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if modality_mask is not None:
            return modality_mask.to(device=device, dtype=dtype)
        return torch.tensor(
            [
                1.0 if fundus is not None else 0.0,
                1.0 if oct_image is not None else 0.0,
                1.0 if tabular is not None else 0.0,
            ],
            device=device,
            dtype=dtype,
        ).repeat(batch_size, 1)

    def forward(
        self,
        fundus: torch.Tensor | None = None,
        oct_image: torch.Tensor | None = None,
        tabular: torch.Tensor | None = None,
        modality_mask: torch.Tensor | None = None,
        clinical: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if tabular is None and clinical is not None:
            tabular = clinical

        batch_size, device, dtype = self._infer_batch_context(fundus, oct_image, tabular, modality_mask)
        modality_mask = self._prepare_mask(batch_size, device, dtype, fundus, oct_image, tabular, modality_mask)

        if fundus is None:
            fundus_embedding = self._zero_embedding(batch_size, self.fundus_embedding_dim, device, dtype)
        else:
            fundus_embedding = self.fundus_encoder(fundus.to(device=device, dtype=dtype))

        if oct_image is None:
            oct_embedding = self._zero_embedding(batch_size, self.oct_embedding_dim, device, dtype)
        else:
            oct_embedding = self.oct_encoder(oct_image.to(device=device, dtype=dtype))

        if tabular is None:
            tabular_embedding = self._zero_embedding(batch_size, self.tabular_embedding_dim, device, dtype)
        else:
            tabular_embedding = self.tabular_encoder(tabular.to(device=device, dtype=dtype))

        fundus_embedding = fundus_embedding * modality_mask[:, 0:1]
        oct_embedding = oct_embedding * modality_mask[:, 1:2]
        tabular_embedding = tabular_embedding * modality_mask[:, 2:3]
        fused = torch.cat([fundus_embedding, oct_embedding, tabular_embedding, modality_mask], dim=1)
        embedding = self.fusion(fused)
        logit = self.score_head(embedding).squeeze(1)
        risk_logits = self.risk_head(embedding)
        risk_probabilities = F.softmax(risk_logits, dim=1)
        confidence = risk_probabilities.max(dim=1).values

        gate_logits = self.modality_gate(fused)
        any_available = modality_mask.sum(dim=1, keepdim=True) > 0
        safe_mask = torch.where(any_available, modality_mask, torch.ones_like(modality_mask))
        masked_gate_logits = gate_logits.masked_fill(safe_mask <= 0, -1.0e4)
        modality_contributions = F.softmax(masked_gate_logits, dim=1) * safe_mask
        modality_contributions = modality_contributions / modality_contributions.sum(dim=1, keepdim=True).clamp_min(1e-6)
        modality_contributions = torch.where(any_available, modality_contributions, torch.zeros_like(modality_contributions))
        score = torch.sigmoid(logit)
        return {
            "logit": logit,
            "score": score,
            "ocular_biomarker_risk_score": score,
            "risk_logits": risk_logits,
            "risk_class_probabilities": risk_probabilities,
            "confidence": confidence,
            "modality_contributions": modality_contributions,
            "embedding": embedding,
        }
