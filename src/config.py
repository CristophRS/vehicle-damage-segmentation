"""Configuracion central del proyecto.

La clave de Roboflow NO se guarda aqui. Se lee de la variable de entorno
ROBOFLOW_API_KEY, para que el repositorio pueda ser publico sin exponerla.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Clases del dataset de segmentacion semantica de danos.
# El indice 0 es siempre el fondo: ni carroceria ni dano.
CLASSES = ["fondo", "dano"]
NUM_CLASSES = len(CLASSES)

# Identificador de la clase "car" en COCO, con la que YOLO y DeepLabV3 fueron
# preentrenados. DeepLabV3 usa Pascal VOC, donde el auto es la clase 7.
COCO_CAR_ID = 2
VOC_CAR_ID = 7


@dataclass
class Paths:
    root: Path = Path(__file__).resolve().parents[1]
    data: Path = field(init=False)
    dataset: Path = field(init=False)
    checkpoints: Path = field(init=False)
    assets: Path = field(init=False)
    samples: Path = field(init=False)

    def __post_init__(self) -> None:
        self.data = self.root / "data"
        self.dataset = self.data / "car-damages-5"
        self.checkpoints = self.root / "checkpoints"
        self.assets = self.root / "assets"
        self.samples = self.data / "samples"

    def ensure(self) -> None:
        for p in (self.data, self.checkpoints, self.assets, self.samples):
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class TrainConfig:
    """Hiperparametros del modelo de segmentacion de danos."""

    epochs: int = 25
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 1e-4
    # Paciencia del early stopping, en epocas sin mejora de IoU de la clase dano.
    patience: int = 6
    backbone_lr_scale: float = 0.1
    img_size: int = 384
    num_workers: int = 2
    seed: int = 42


# Normalizacion de ImageNet: es la que usaron los pesos preentrenados del
# backbone, cambiarla desperdicia el preentrenamiento.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ROBOFLOW_WORKSPACE = "project-p5nyc"
ROBOFLOW_PROJECT = "car-damages-v3gyz"
ROBOFLOW_VERSION = 5
ROBOFLOW_FORMAT = "png-mask-semantic"


def roboflow_api_key() -> str:
    """Devuelve la clave de Roboflow desde el entorno.

    Nunca se escribe la clave en el codigo. En Colab se carga asi:

        from google.colab import userdata
        os.environ["ROBOFLOW_API_KEY"] = userdata.get("ROBOFLOW_API_KEY")

    o, si no se usan los secretos de Colab:

        import getpass, os
        os.environ["ROBOFLOW_API_KEY"] = getpass.getpass("Clave de Roboflow: ")
    """
    key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "Falta ROBOFLOW_API_KEY. Definela como variable de entorno antes de "
            "descargar el dataset; no la escribas en el codigo."
        )
    return key


PATHS = Paths()
