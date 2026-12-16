"""Parte 2: modelo de segmentacion semantica de danos.

Se parte de DeepLabV3 preentrenado y se reemplaza la cabeza por una de dos
clases. Entrenar desde cero una red de segmentacion con unos cientos de
imagenes no converge a nada util; el backbone de ImageNet ya trae los filtros
de borde, textura y forma que la tarea necesita.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    deeplabv3_resnet50,
)
from torchvision.models.segmentation.deeplabv3 import DeepLabHead

from .config import NUM_CLASSES


def build_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    """DeepLabV3-ResNet50 con cabeza nueva de `num_classes` salidas.

    Tambien se reemplaza la cabeza auxiliar: si se deja la original, con sus 21
    clases de Pascal VOC, la perdida auxiliar empuja al backbone hacia un
    problema que ya no es el nuestro.
    """
    modelo = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
    modelo.classifier = DeepLabHead(2048, num_classes)
    if modelo.aux_classifier is not None:
        modelo.aux_classifier = DeepLabHead(1024, num_classes)
    return modelo


def param_groups(modelo: nn.Module, lr: float, escala: float) -> list[dict]:
    """Backbone con learning rate reducido, cabezas nuevas con el lr completo."""
    backbone, cabezas = [], []
    for nombre, p in modelo.named_parameters():
        (backbone if nombre.startswith("backbone") else cabezas).append(p)
    return [
        {"params": backbone, "lr": lr * escala},
        {"params": cabezas, "lr": lr},
    ]


class DiceLoss(nn.Module):
    """Perdida Dice, derivable, sobre la clase positiva.

    Optimiza directamente el solapamiento, que es lo que mide el IoU. La
    entropia cruzada, en cambio, optimiza el acierto por pixel: con el dano
    ocupando una fraccion pequena del cuadro, su minimo esta cerca de "todo es
    fondo". Por eso se combinan.
    """

    def __init__(self, suavizado: float = 1.0) -> None:
        super().__init__()
        self.suavizado = suavizado

    def forward(self, logits: torch.Tensor, objetivo: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        objetivo_1h = F.one_hot(objetivo, probs.shape[1]).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        interseccion = (probs * objetivo_1h).sum(dims)
        cardinalidad = probs.sum(dims) + objetivo_1h.sum(dims)
        dice = (2 * interseccion + self.suavizado) / (cardinalidad + self.suavizado)
        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    """Entropia cruzada ponderada + Dice.

    El fondo ocupa cerca del 59 % de los pixeles y las dos clases de carroceria
    se reparten el resto, asi que ambas reciben el doble de peso. El termino
    Dice empuja el solapamiento, que es lo que mide el IoU. La mezcla entrena
    mas estable que cualquiera sola.
    """

    def __init__(self, pesos_clase: tuple[float, ...] = (1.0, 2.0, 2.0), alfa: float = 0.5) -> None:
        super().__init__()
        pesos = torch.tensor(pesos_clase)
        self.ce = nn.CrossEntropyLoss(weight=pesos)
        self.dice = DiceLoss()
        self.alfa = alfa

    def to(self, *args, **kwargs):
        self.ce.weight = self.ce.weight.to(*args, **kwargs)
        return super().to(*args, **kwargs)

    def forward(self, logits: torch.Tensor, objetivo: torch.Tensor) -> torch.Tensor:
        return self.alfa * self.ce(logits, objetivo) + (1 - self.alfa) * self.dice(logits, objetivo)


def count_parameters(modelo: nn.Module) -> int:
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)
