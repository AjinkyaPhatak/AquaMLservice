import torch
from torch import nn
from torchvision import models


class RiskPredictionCNN(nn.Module):
    def __init__(self, num_classes: int = 3, pretrained_backbone: bool = False, dropout: float = 0.2) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained_backbone else None

        try:
            backbone = models.resnet18(weights=weights)
            self.using_pretrained_backbone = bool(pretrained_backbone)
        except Exception:
            backbone = models.resnet18(weights=None)
            self.using_pretrained_backbone = False

        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        self.network = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
