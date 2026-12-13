"""MobileNetV3 Small preentrenado en ImageNet, adaptado a una clase por Pokémon."""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    # Cambia la última capa (1000 clases de ImageNet) por una salida por especie.
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model


def save_checkpoint(path: Path, model: nn.Module, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "names": names}, path)


def load_checkpoint(path: Path) -> tuple[nn.Module, list[str]]:
    """Devuelve el modelo listo para predecir y el nombre de cada clase."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(len(checkpoint["names"]), pretrained=False)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint["names"]
