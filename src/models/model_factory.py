from __future__ import annotations
import torch
from torch import nn


class SmallCNN(nn.Module):
    """Fallback model for smoke tests if torchvision is unavailable."""
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(64, num_classes)
    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.classifier(x)


def create_model(model_name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    """Create an image classification model and replace final head.

    In normal use this relies on torchvision. If torchvision is broken in the
    environment, only 'small_cnn' is available for smoke tests.
    """
    name = model_name.lower()
    if name == "small_cnn":
        return SmallCNN(num_classes)
    try:
        from torchvision import models
    except Exception as e:
        raise RuntimeError(
            "torchvision could not be imported. Install matching torch/torchvision versions, "
            "or run smoke test with --model_name small_cnn. Original error: " + repr(e)
        )

    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif name == "convnext_tiny":
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    elif name == "vit_b_16":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT if pretrained else None)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    else:
        raise ValueError(f"Unknown model_name={model_name}. Supported: small_cnn, resnet18, resnet50, mobilenet_v3_small, efficientnet_b0, convnext_tiny, vit_b_16")
    return model
