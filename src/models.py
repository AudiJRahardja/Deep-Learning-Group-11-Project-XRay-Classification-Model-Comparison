"""Model factory: scratch baseline CNN and torchvision ImageNet-1k pretrained backbones."""
import torch.nn as nn
from torchvision import models as tvm


class BaselineCNN(nn.Module):
    """4 x [Conv3x3-BN-ReLU-MaxPool] (32-64-128-256) -> GAP -> Dropout(0.5) -> Linear(4)."""

    def __init__(self, num_classes=4):
        super().__init__()
        layers, c_in = [], 3
        for c in (32, 64, 128, 256):
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name: str, num_classes=4, pretrained=True):
    """All pretrained models expose `.features` (backbone) and `.classifier` (head)."""
    if name == "baseline_cnn":
        return BaselineCNN(num_classes)
    if name == "mobilenet_v2":
        m = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif name == "densenet121":
        m = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    else:
        raise ValueError(name)
    return m


def set_backbone_trainable(model, trainable: bool):
    for p in model.features.parameters():
        p.requires_grad = trainable


def count_params(model):
    return sum(p.numel() for p in model.parameters())
