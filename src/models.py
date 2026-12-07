"""Shared model builder: the same ResNet-50 for every setup."""
import torch.nn as nn  # neural-network layers (we need nn.Linear for the new output layer)
import torchvision  # library that contains the ResNet-50 architecture and its ImageNet weights


def build_resnet50(num_classes=2, pretrained=False):
    """pretrained=False -> setup (a), random init.
    pretrained=True  -> setup (d), ImageNet weights."""
    # Choose the starting weights: ImageNet weights for setup (d), none (random) for setup (a)
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    # Build the standard ResNet-50 network with those starting weights
    model = torchvision.models.resnet50(weights=weights)
    # ResNet-50 ends with a 1000-class ImageNet layer; replace it with a 2-class layer (normal / tumor).
    # model.fc.in_features = 2048, the size of the feature vector coming out of the network.
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    # Return the ready-to-train model
    return model
