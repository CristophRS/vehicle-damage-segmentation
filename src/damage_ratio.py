"""Parte 3: cuantificar la extension del dano sobre la carroceria.

LIMITACION IMPORTANTE, Y HAY QUE LEERLA ANTES DE USAR ESTE MODULO.

El enunciado original pedia "que porcentaje del area del auto representa el
dano". El dataset NO permite responder eso: sus mascaras cubren la carroceria
COMPLETA y el valor del pixel codifica el veredicto del vehiculo (sin dano o
con dano severo). No hay una region de golpe anotada aparte de la region de
auto. Se verifico sobre las 598 mascaras y tambien de forma visual.

Por lo tanto este modulo NO devuelve superficie fisica de abolladura. Devuelve
la fraccion de la carroceria que el modelo clasifica como dañada, que es una
medida de extension y confianza del veredicto. En un auto claramente chocado
tiende a acercarse al 100 %, y en uno sano a 0 %.

El area del vehiculo sale de la propia prediccion: es la suma de las dos clases
de carroceria. YOLOv11-seg se mantiene como CONTRASTE INDEPENDIENTE del
denominador, no como su unica fuente, lo que permite detectar cuando el modelo
de danos esta inventando carroceria donde no la hay.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .car_segmentation import mascara_auto_yolo
from .metrics import iou_mascaras
from .config import CLASE_DANO, IMAGENET_MEAN, IMAGENET_STD, PATHS, TrainConfig
from .damage_model import build_model
from .train import get_device

# Umbral de veredicto, en porcentaje de la carroceria clasificada como dañada.
# Es una convencion del proyecto, no un estandar pericial: se deja explicito y
# parametrizable para que quien lo use lo ajuste a su propio baremo.
UMBRAL_SEVERO = 50.0


@dataclass
class Peritaje:
    archivo: str
    area_carroceria_px: int
    area_danada_px: int
    porcentaje: float
    veredicto: str
    area_yolo_px: int
    acuerdo_con_yolo: float

    def __str__(self) -> str:
        return (
            f"{self.archivo}: {self.porcentaje:.1f} % de la carroceria clasificada "
            f"como dañada -> {self.veredicto}  "
            f"(IoU carroceria contra YOLO: {self.acuerdo_con_yolo:.2f})"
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
def mapa_clases(ruta: Path, img_size: int | None = None) -> np.ndarray:
    """Mapa de clases predicho (0 fondo, 1 sin dano, 2 dano severo).

    Se devuelve en la resolucion original de la imagen, reescalado por vecino
    mas cercano para no inventar clases intermedias.
    """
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
    return cv2.resize(pred, (ancho, alto), interpolation=cv2.INTER_NEAREST)


def calcular_dano(ruta: Path, umbral_severo: float = UMBRAL_SEVERO) -> Peritaje:
    """Fraccion de la carroceria que el modelo clasifica como dañada.

    El denominador es la carroceria predicha por el propio modelo: clase
    "sin_dano" mas clase "dano_severo". No se toma de YOLO, porque mezclar el
    contorno de un modelo con la prediccion de otro produce porcentajes que no
    suman bien cuando ambos discrepan.

    YOLO entra como control: se reporta el IoU entre su mascara de auto y la
    carroceria predicha. Un acuerdo bajo avisa de que el modelo de danos esta
    marcando carroceria donde no la hay, y entonces el porcentaje no es fiable.
    """
    clases = mapa_clases(ruta)
    m_carroceria = clases > 0
    m_danada = clases == CLASE_DANO

    area_carroceria = int(m_carroceria.sum())
    area_danada = int(m_danada.sum())
    porcentaje = 100.0 * area_danada / max(area_carroceria, 1)

    m_yolo, _ = mascara_auto_yolo(ruta)
    area_yolo = int(m_yolo.sum()) if m_yolo is not None else 0
    acuerdo = iou_mascaras(m_carroceria, m_yolo) if m_yolo is not None else 0.0

    return Peritaje(
        archivo=Path(ruta).name,
        area_carroceria_px=area_carroceria,
        area_danada_px=area_danada,
        porcentaje=porcentaje,
        veredicto="dano severo" if porcentaje >= umbral_severo else "sin dano relevante",
        area_yolo_px=area_yolo,
        acuerdo_con_yolo=acuerdo,
    )


def visualizar(ruta: Path, umbral_severo: float = UMBRAL_SEVERO) -> Peritaje:
    """Muestra original, carroceria predicha, zona dañada y el contraste con YOLO."""
    resultado = calcular_dano(ruta, umbral_severo)

    bgr = cv2.imread(str(ruta))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    clases = mapa_clases(ruta)
    m_carroceria = clases > 0
    m_danada = clases == CLASE_DANO
    m_yolo, _ = mascara_auto_yolo(ruta)

    compuesta = rgb.copy()
    capa = np.zeros_like(rgb)
    capa[clases == 1] = (0, 180, 0)   # carroceria sin dano
    capa[m_danada] = (255, 0, 0)      # carroceria dañada
    compuesta = cv2.addWeighted(compuesta, 0.6, capa, 0.4, 0)

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(rgb)
    axes[0].set_title("Original")
    axes[1].imshow(m_carroceria, cmap="gray")
    axes[1].set_title(f"Carroceria predicha\n{resultado.area_carroceria_px:,} px")
    axes[2].imshow(m_yolo if m_yolo is not None else np.zeros(rgb.shape[:2]), cmap="gray")
    axes[2].set_title(f"Auto segun YOLO\nIoU {resultado.acuerdo_con_yolo:.2f}")
    axes[3].imshow(compuesta)
    axes[3].set_title(f"{resultado.porcentaje:.1f} % -> {resultado.veredicto.upper()}")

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

    print(f"\n{'archivo':<34} {'% dañada':>9}  {'veredicto':<20} {'IoU vs YOLO':>11}")
    print("-" * 82)
    for r in resultados:
        print(f"{r.archivo:<34} {r.porcentaje:>8.1f}%  {r.veredicto:<20} {r.acuerdo_con_yolo:>11.2f}")
    return resultados
