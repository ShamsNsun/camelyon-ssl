"""Shared model builder: the same ResNet-50 for every setup."""
import torch.nn as nn
import torchvision


def build_resnet50(num_classes=2, pretrained=False):
    """pretrained=False -> setup (a), random init.
    pretrained=True  -> setup (d), ImageNet weights."""
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = torchvision.models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
