"""Parte 3: cuantificar el dano como porcentaje del area del vehiculo.

El numero que importa al peritaje no es cuantos pixeles estan danados, sino
que fraccion del auto lo esta. Un rayon de 5.000 pixeles sobre un auto que
ocupa medio cuadro no es lo mismo que sobre uno fotografiado de lejos.

Por eso el calculo combina los dos modelos:
  - YOLOv11-seg aisla el vehiculo y da el denominador.
  - El DeepLabV3 reentrenado marca el dano y da el numerador.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .car_segmentation import mascara_auto_deeplab, mascara_auto_yolo
from .config import IMAGENET_MEAN, IMAGENET_STD, PATHS, TrainConfig
from .damage_model import build_model
from .train import get_device

# Umbral entre dano menor y severo, en porcentaje del area del vehiculo.
# Es una convencion del proyecto, no un estandar pericial: se deja explicito y
# parametrizable para que quien lo use lo ajuste a su propio baremo.
UMBRAL_SEVERO = 10.0


@dataclass
class Peritaje:
    archivo: str
    area_auto_px: int
    area_dano_px: int
    porcentaje: float
    severidad: str
    auto_detectado_por: str

    def __str__(self) -> str:
        return (
            f"{self.archivo}: {self.porcentaje:.2f} % del vehiculo danado "
            f"-> {self.severidad}  (auto por {self.auto_detectado_por})"
        )


_modelo_dano = None


def cargar_modelo_dano(ruta: Path | None = None):
    global _modelo_dano
    if _modelo_dano is None:
        ruta = ruta or PATHS.checkpoints / "deeplabv3_dano.pt"
        dispositivo = get_device()
        modelo = build_model()
        ckpt = torch.load(ruta, map_location=dispositivo)
        modelo.load_state_dict(ckpt["model"])
        _modelo_dano = modelo.to(dispositivo).eval()
    return _modelo_dano


@torch.no_grad()
def mascara_dano(ruta: Path, img_size: int | None = None) -> np.ndarray:
    """Mascara binaria del dano, devuelta en la resolucion original."""
    img_size = img_size or TrainConfig.img_size
    modelo = cargar_modelo_dano()
    dispositivo = get_device()

    img = Image.open(ruta).convert("RGB")
    ancho, alto = img.size
    entrada = img.resize((img_size, img_size), Image.BILINEAR)

    arr = np.asarray(entrada, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    media = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    desv = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    tensor = ((tensor - media) / desv).unsqueeze(0).to(dispositivo)

    pred = modelo(tensor)["out"].argmax(1)[0].cpu().numpy().astype(np.uint8)
    return cv2.resize(pred, (ancho, alto), interpolation=cv2.INTER_NEAREST).astype(bool)


def calcular_dano(ruta: Path, umbral_severo: float = UMBRAL_SEVERO) -> Peritaje:
    """Porcentaje de area del vehiculo que presenta dano.

    Si YOLO no encuentra el auto se recurre a DeepLabV3, y si ninguno lo
    encuentra se usa el cuadro completo como denominador, dejando constancia.
    Esa constancia importa: el porcentaje sobre el cuadro completo NO es
    comparable con el porcentaje sobre el vehiculo.
    """
    m_auto, _ = mascara_auto_yolo(ruta)
    origen = "yolo"
    if m_auto is None:
        m_auto, _ = mascara_auto_deeplab(ruta)
        origen = "deeplab"
    if m_auto is None:
        bgr = cv2.imread(str(ruta))
        m_auto = np.ones(bgr.shape[:2], dtype=bool)
        origen = "cuadro completo (auto no detectado)"

    m_dano = mascara_dano(ruta)

    # El dano solo cuenta si cae dentro del vehiculo. Sin esta interseccion,
    # una sombra o un objeto del fondo marcado por error inflaria el resultado.
    m_dano_en_auto = np.logical_and(m_dano, m_auto)

    area_auto = int(m_auto.sum())
    area_dano = int(m_dano_en_auto.sum())
    porcentaje = 100.0 * area_dano / max(area_auto, 1)

    return Peritaje(
        archivo=Path(ruta).name,
        area_auto_px=area_auto,
        area_dano_px=area_dano,
        porcentaje=porcentaje,
        severidad="severo" if porcentaje >= umbral_severo else "menor",
        auto_detectado_por=origen,
    )


def visualizar(ruta: Path, umbral_severo: float = UMBRAL_SEVERO) -> Peritaje:
    """Muestra original, vehiculo aislado, dano y la composicion final."""
    resultado = calcular_dano(ruta, umbral_severo)

    bgr = cv2.imread(str(ruta))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    m_auto, _ = mascara_auto_yolo(ruta)
    if m_auto is None:
        m_auto, _ = mascara_auto_deeplab(ruta)
    if m_auto is None:
        m_auto = np.ones(rgb.shape[:2], dtype=bool)
    m_dano = np.logical_and(mascara_dano(ruta), m_auto)

    solo_auto = rgb.copy()
    solo_auto[~m_auto] = 0

    compuesta = rgb.copy()
    capa = np.zeros_like(rgb)
    capa[m_auto] = (0, 180, 0)
    capa[m_dano] = (255, 0, 0)
    compuesta = cv2.addWeighted(compuesta, 0.6, capa, 0.4, 0)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(rgb)
    axes[0].set_title("Original")
    axes[1].imshow(solo_auto)
    axes[1].set_title(f"Vehiculo aislado\n{resultado.area_auto_px:,} px")
    axes[2].imshow(m_dano, cmap="inferno")
    axes[2].set_title(f"Dano detectado\n{resultado.area_dano_px:,} px")
    axes[3].imshow(compuesta)
    axes[3].set_title(f"{resultado.porcentaje:.2f} % -> {resultado.severidad.upper()}")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(resultado.archivo, fontsize=12)
    fig.tight_layout()
    plt.show()
    return resultado


def procesar_carpeta(carpeta: Path | None = None, mostrar: bool = True) -> list[Peritaje]:
    carpeta = carpeta or PATHS.samples
    rutas = sorted(
        p for p in carpeta.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    resultados = [visualizar(r) if mostrar else calcular_dano(r) for r in rutas]

    print(f"\n{'archivo':<34} {'% dano':>9}  severidad   origen del auto")
    print("-" * 82)
    for r in resultados:
        print(f"{r.archivo:<34} {r.porcentaje:>8.2f}%  {r.severidad:<10}  {r.auto_detectado_por}")
    return resultados
