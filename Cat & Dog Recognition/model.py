import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_classifier(num_classes: int, pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    return build_classifier(num_classes, pretrained=pretrained)


def load_model(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    if not isinstance(checkpoint, dict) or "state" not in checkpoint or "classes" not in checkpoint:
        raise ValueError(f"Invalid classifier checkpoint: {checkpoint_path}")
   
    model = build_model(len(checkpoint["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["state"])
    
    return model.to(device).eval(), checkpoint


def restrict(logits: torch.Tensor, classes: list[str], species: list[str]) -> torch.Tensor:
    allowed = torch.tensor(
        [[label.startswith(f"{animal}/") for label in classes] for animal in species],
        dtype=torch.bool,
        device=logits.device,
    )
    if allowed.shape != logits.shape:
        raise ValueError("Species list and class list do not match logits")
    return logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
