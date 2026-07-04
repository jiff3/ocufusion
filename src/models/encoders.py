from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, use_pool: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if use_pool:
            layers.append(nn.MaxPool2d(kernel_size=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ImageCNNEncoder(nn.Module):
    def __init__(self, in_channels: int, embedding_dim: int = 128) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128, use_pool=False),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, embedding_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.projection(x)


class FundusCNNEncoder(ImageCNNEncoder):
    def __init__(self, embedding_dim: int = 128) -> None:
        super().__init__(in_channels=3, embedding_dim=embedding_dim)


class OCTCNNEncoder(ImageCNNEncoder):
    def __init__(self, in_channels: int = 1, embedding_dim: int = 128) -> None:
        super().__init__(in_channels=in_channels, embedding_dim=embedding_dim)


class SimpleImageEncoder(ImageCNNEncoder):
    pass


class TabularEncoder(nn.Module):
    def __init__(self, in_features: int = 7, embedding_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, embedding_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
