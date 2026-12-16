"""Descarga del dataset de Roboflow y carga de pares imagen-mascara."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    VALOR_MASCARA_A_CLASE,
    PATHS,
    ROBOFLOW_FORMAT,
    ROBOFLOW_PROJECT,
    ROBOFLOW_VERSION,
    ROBOFLOW_WORKSPACE,
    TrainConfig,
    roboflow_api_key,
)

EXT_IMG = {".jpg", ".jpeg", ".png"}
SUFIJO_MASCARA = "_mask.png"


def descargar_dataset() -> Path:
    """Descarga el dataset de Roboflow en formato de mascaras semanticas.

    La clave viene de ROBOFLOW_API_KEY; si falta, `roboflow_api_key` lanza un
    error explicito en lugar de fallar con un 401 opaco.
    """
    from roboflow import Roboflow

    PATHS.ensure()
    if PATHS.dataset.exists() and any(PATHS.dataset.iterdir()):
        print(f"El dataset ya esta en {PATHS.dataset}")
        return PATHS.dataset

    rf = Roboflow(api_key=roboflow_api_key())
    proyecto = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    version = proyecto.version(ROBOFLOW_VERSION)
    destino = version.download(ROBOFLOW_FORMAT, location=str(PATHS.dataset))
    print(f"Dataset descargado en {destino.location}")
    return Path(destino.location)


def _pares(carpeta: Path) -> list[tuple[Path, Path]]:
    """Empareja cada imagen con su mascara.

    Roboflow nombra las mascaras con el sufijo `_mask.png` junto a la imagen.
    Se descartan los pares incompletos en lugar de romper a mitad del
    entrenamiento.
    """
    pares = []
    for img in sorted(carpeta.iterdir()):
        if img.suffix.lower() not in EXT_IMG or img.name.endswith(SUFIJO_MASCARA):
            continue
        mascara = img.with_name(img.stem + SUFIJO_MASCARA)
        if mascara.exists():
            pares.append((img, mascara))
    return pares


class CarDamageDataset(Dataset):
    """Pares imagen-mascara para segmentacion semantica de tres clases.

    Los valores crudos de la mascara (0, 3, 4) se remapean a indices
    consecutivos (0, 1, 2) con `VALOR_MASCARA_A_CLASE`. Sin ese remapeo,
    `CrossEntropyLoss` esperaria 5 clases y las posiciones 1 y 2 quedarian
    siempre vacias.

    No se binariza a {fondo, dano}: eso juntaria carroceria sana y carroceria
    dañada en una sola clase y el modelo acabaria segmentando autos, no danos.
    """

    def __init__(self, carpeta: Path, img_size: int, aumentar: bool = False) -> None:
        self.pares = _pares(carpeta)
        if not self.pares:
            raise RuntimeError(f"No se encontraron pares imagen-mascara en {carpeta}")
        self.img_size = img_size
        self.aumentar = aumentar

    def __len__(self) -> int:
        return len(self.pares)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        ruta_img, ruta_mask = self.pares[i]
        img = Image.open(ruta_img).convert("RGB")
        mask = Image.open(ruta_mask)

        # La imagen se interpola de forma bilineal y la mascara por vecino mas
        # cercano. Interpolar una mascara suavemente inventaria etiquetas
        # intermedias que no corresponden a ninguna clase.
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        arr_img = np.asarray(img, dtype=np.float32) / 255.0
        arr_mask = np.asarray(mask)
        if arr_mask.ndim == 3:
            arr_mask = arr_mask[..., 0]

        # Remapeo de valores crudos a indices de clase consecutivos.
        # Cualquier valor no previsto cae a fondo en lugar de romper el lote.
        remapeada = np.zeros_like(arr_mask, dtype=np.int64)
        for valor, clase in VALOR_MASCARA_A_CLASE.items():
            remapeada[arr_mask == valor] = clase
        arr_mask = remapeada

        if self.aumentar and np.random.rand() < 0.5:
            # Solo reflejo horizontal: un auto reflejado sigue siendo un auto
            # con el mismo dano. El reflejo vertical produce escenas imposibles.
            arr_img = arr_img[:, ::-1].copy()
            arr_mask = arr_mask[:, ::-1].copy()

        tensor_img = torch.from_numpy(arr_img).permute(2, 0, 1)
        media = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        desv = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        tensor_img = (tensor_img - media) / desv

        return tensor_img, torch.from_numpy(arr_mask)


def _buscar_split(raiz: Path, nombre: str) -> Path:
    """Localiza la carpeta de un split tolerando variaciones de nombre."""
    candidatos = [nombre, nombre.capitalize(), {"valid": "val", "val": "valid"}.get(nombre, nombre)]
    for c in candidatos:
        ruta = raiz / c
        if ruta.is_dir():
            return ruta
    disponibles = [p.name for p in raiz.iterdir() if p.is_dir()]
    raise FileNotFoundError(f"No hay split '{nombre}' en {raiz}. Hay: {disponibles}")


def build_loaders(cfg: TrainConfig, raiz: Path | None = None) -> tuple[DataLoader, DataLoader]:
    raiz = raiz or PATHS.dataset
    train_ds = CarDamageDataset(_buscar_split(raiz, "train"), cfg.img_size, aumentar=True)
    val_ds = CarDamageDataset(_buscar_split(raiz, "valid"), cfg.img_size, aumentar=False)

    print(f"Entrenamiento: {len(train_ds)} imagenes")
    print(f"Validacion   : {len(val_ds)} imagenes")

    comun = dict(num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available())
    return (
        DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True, **comun),
        DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, **comun),
    )


def proporcion_por_clase(ds: CarDamageDataset, muestras: int = 80) -> dict[str, float]:
    """Fraccion de pixeles de cada clase, para dimensionar el desbalance.

    Es lo que justifica ponderar la entropia cruzada y anadir el termino Dice:
    sin eso, la clase mayoritaria domina el gradiente.
    """
    from .config import CLASSES

    total = 0
    conteo = {i: 0 for i in range(len(CLASSES))}
    for i in range(min(muestras, len(ds))):
        _, m = ds[i]
        total += m.numel()
        for c in conteo:
            conteo[c] += int((m == c).sum())
    return {CLASSES[c]: conteo[c] / max(total, 1) for c in conteo}
