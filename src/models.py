import warnings
import torch.nn as nn
from torchvision import models
from src.config import CFG


class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, CFG.NUM_CLASSES)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def _safe_load(builder, weight_enum, model_label):
    """
    Try to load pretrained weights.
    If it fails because of missing internet/cache issues,
    fall back to random initialization.
    """
    try:
        model = builder(weights=weight_enum.DEFAULT)
        print(f"[INFO] Loaded pretrained weights for {model_label}.")
        return model, True
    except Exception as e:
        warnings.warn(
            f"Could not load pretrained weights for {model_label}. "
            f"Falling back to weights=None. Reason: {e}"
        )
        model = builder(weights=None)
        return model, False


def get_model(model_name: str):
    model_name = model_name.lower()

    if model_name == "baseline_cnn":
        return BaselineCNN()

    if model_name == "resnet18":
        model, _ = _safe_load(models.resnet18, models.ResNet18_Weights, "resnet18")
        model.fc = nn.Linear(model.fc.in_features, CFG.NUM_CLASSES)
        return model

    if model_name == "resnet50":
        model, _ = _safe_load(models.resnet50, models.ResNet50_Weights, "resnet50")
        model.fc = nn.Linear(model.fc.in_features, CFG.NUM_CLASSES)
        return model

    if model_name == "efficientnet_b0":
        model, _ = _safe_load(models.efficientnet_b0, models.EfficientNet_B0_Weights, "efficientnet_b0")
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, CFG.NUM_CLASSES)
        return model

    if model_name == "vit_b_16":
        model, pretrained_loaded = _safe_load(models.vit_b_16, models.ViT_B_16_Weights, "vit_b_16")
        model.heads.head = nn.Linear(model.heads.head.in_features, CFG.NUM_CLASSES)

        if not pretrained_loaded:
            print("[WARNING] ViT is running without pretrained weights. Expect weaker results.")
        return model

    raise ValueError(f"Unknown model name: {model_name}")


def freeze_backbone(model, model_name: str):
    if model_name == "baseline_cnn":
        for param in model.parameters():
            param.requires_grad = True
        return

    for param in model.parameters():
        param.requires_grad = False

    if "resnet" in model_name:
        for param in model.fc.parameters():
            param.requires_grad = True
    elif "efficientnet" in model_name:
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif "vit" in model_name:
        for param in model.heads.parameters():
            param.requires_grad = True


def unfreeze_all(model):
    for param in model.parameters():
        param.requires_grad = True