"""Cell cycle classifier: EfficientNet-B0, 4 classes G1, S, G2, M."""
import torch
import torch.nn as nn

CLASSES = ["G1", "S", "G2", "M"]


def build_model(num_classes=4, pretrained=True):
    try:
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        # EfficientNet-B0 classifier is Sequential with Dropout and Linear
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model
    except Exception as e:
        raise ImportError(f"torchvision EfficientNet-B0 not available: {e}")


def build_resnet18(num_classes=4, pretrained=True):
    try:
        from torchvision.models import resnet18, ResNet18_Weights
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model
    except Exception as e:
        raise ImportError(f"torchvision ResNet18 not available: {e}")


if __name__ == "__main__":
    m = build_model(pretrained=False)
    x = torch.zeros(2, 3, 64, 64)
    print(m(x).shape, sum(p.numel() for p in m.parameters()))
