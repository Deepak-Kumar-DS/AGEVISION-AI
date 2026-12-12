import torch
from torch import nn
from torchvision import models

class AgeResNet18(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(self.backbone.fc.in_features, 1)
        )

    def forward(self, x):
        return self.backbone(x).squeeze(1)
