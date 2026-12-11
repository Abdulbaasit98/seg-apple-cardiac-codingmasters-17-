"""Classification modellari.

simple_cnn: oldingi darslardagi kabi oddiy CNN (baseline, 0 dan o'qitiladi).
resnet18:   torchvision ResNet18. pretrained=True -> ImageNet og'irliklari, False -> 0 dan.
efficientnet_b0: torchvision EfficientNet-B0.
"""
import torch.nn as nn
from torchvision import models


class SimpleCNN(nn.Module):
    def __init__(self, n_cls, chs=(32, 64, 128, 256)):
        super().__init__()
        layers, c_in = [], 3
        for c in chs:
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c_in, n_cls))

    def forward(self, x):
        return self.head(self.features(x))


def get_model(name, n_cls, pretrained=False):
    if name == "simple_cnn":
        return SimpleCNN(n_cls)
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_cls)  # oxirgi qatlamni o'z class sonimizga almashtiramiz
        return m
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_cls)
        return m
    raise ValueError(name)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
