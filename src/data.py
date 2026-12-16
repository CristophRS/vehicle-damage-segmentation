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
    """Pares imagen-mascara para segmentacion semantica binaria.

    La mascara de Roboflow trae un indice por clase. Se binariza a
    {0 = fondo, 1 = dano}: el objetivo del proyecto es cuantificar area dañada,
    no distinguir tipos de daño, y agrupar clases escasas en una sola evita que
    el modelo se disperse con pocas muestras por categoria.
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
        arr_mask = (arr_mask > 0).astype(np.int64)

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


def proporcion_dano(ds: CarDamageDataset, muestras: int = 60) -> float:
    """Fraccion media de pixeles marcados como dano.

    Sirve para justificar la eleccion de la perdida: si el dano ocupa un
    porcentaje muy bajo del cuadro, la entropia cruzada sola tiende a predecir
    fondo en todas partes y conviene combinarla con Dice.
    """
    total, dano = 0, 0
    for i in range(min(muestras, len(ds))):
        _, m = ds[i]
        total += m.numel()
        dano += int(m.sum())
    return dano / max(total, 1)
