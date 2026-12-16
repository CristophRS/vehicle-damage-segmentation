"""Parte 1: segmentar el auto con dos enfoques distintos, sin reentrenar.

YOLOv11-seg hace segmentacion POR INSTANCIAS: devuelve una mascara separada
para cada objeto detectado, con su clase y su confianza. Sabe que hay dos autos
y cual es cual.

DeepLabV3 hace segmentacion SEMANTICA: asigna una clase a cada pixel, sin
separar objetos. Si hay dos autos pegados, los devuelve como una sola mancha.

Esa diferencia es la que decide cual conviene aqui: para calcular el porcentaje
de dano de UN vehiculo hay que poder aislar ese vehiculo.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .config import COCO_CAR_ID, IMAGENET_MEAN, IMAGENET_STD, VOC_CAR_ID
from .metrics import iou_mascaras


def _dispositivo() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------
# YOLOv11, segmentacion por instancias
# --------------------------------------------------------------------------

_yolo = None


def cargar_yolo(pesos: str = "yolo11n-seg.pt"):
    """Carga YOLOv11 de segmentacion preentrenado en COCO.

    Se usa la variante `n` (nano) por defecto: es la mas liviana y aqui solo se
    necesita localizar el auto, no detectar objetos dificiles. Cambiar a `s` o
    `m` mejora algo el contorno a costa de tiempo de inferencia.
    """
    global _yolo
    if _yolo is None:
        from ultralytics import YOLO

        _yolo = YOLO(pesos)
    return _yolo


def mascara_auto_yolo(ruta: Path, conf: float = 0.25) -> tuple[np.ndarray | None, dict]:
    """Devuelve la mascara del auto mas grande y los datos de la deteccion."""
    modelo = cargar_yolo()
    t0 = time.perf_counter()
    resultado = modelo.predict(str(ruta), conf=conf, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000

    alto, ancho = resultado.orig_shape
    info = {"ms": ms, "instancias": 0, "confianza": None}

    if resultado.masks is None:
        return None, info

    clases = resultado.boxes.cls.cpu().numpy().astype(int)
    confianzas = resultado.boxes.conf.cpu().numpy()
    mascaras = resultado.masks.data.cpu().numpy()

    indices = [i for i, c in enumerate(clases) if c == COCO_CAR_ID]
    info["instancias"] = len(indices)
    if not indices:
        return None, info

    # Si hay varios autos se toma el de mayor area: es el sujeto del peritaje.
    mejor = max(indices, key=lambda i: mascaras[i].sum())
    info["confianza"] = float(confianzas[mejor])

    mascara = cv2.resize(
        mascaras[mejor].astype(np.uint8), (ancho, alto), interpolation=cv2.INTER_NEAREST
    )
    return mascara.astype(bool), info


# --------------------------------------------------------------------------
# DeepLabV3, segmentacion semantica
# --------------------------------------------------------------------------

_deeplab = None


def cargar_deeplab():
    """Carga DeepLabV3 con backbone ResNet50, preentrenado en Pascal VOC."""
    global _deeplab
    if _deeplab is None:
        from torchvision.models.segmentation import (
            DeepLabV3_ResNet50_Weights,
            deeplabv3_resnet50,
        )

        _deeplab = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT)
        _deeplab.to(_dispositivo()).eval()
    return _deeplab


@torch.no_grad()
def mascara_auto_deeplab(ruta: Path, lado: int = 520) -> tuple[np.ndarray | None, dict]:
    """Devuelve la mascara de los pixeles clasificados como auto."""
    modelo = cargar_deeplab()
    dispositivo = _dispositivo()

    img = Image.open(ruta).convert("RGB")
    ancho, alto = img.size
    entrada = img.resize((lado, lado), Image.BILINEAR)

    arr = np.asarray(entrada, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    media = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    desv = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    tensor = ((tensor - media) / desv).unsqueeze(0).to(dispositivo)

    t0 = time.perf_counter()
    salida = modelo(tensor)["out"]
    ms = (time.perf_counter() - t0) * 1000

    pred = salida.argmax(1)[0].cpu().numpy().astype(np.uint8)
    mascara = cv2.resize(pred, (ancho, alto), interpolation=cv2.INTER_NEAREST)
    mascara = mascara == VOC_CAR_ID

    info = {"ms": ms, "instancias": None, "confianza": None}
    return (mascara if mascara.any() else None), info


# --------------------------------------------------------------------------
# Comparacion
# --------------------------------------------------------------------------


def comparar(rutas: list[Path], mostrar: bool = True) -> list[dict]:
    """Compara ambos enfoques sobre las mismas imagenes.

    No hay etiquetas de "auto" en este dataset, asi que no se puede medir el
    IoU contra la verdad. Lo que si se mide es el IoU ENTRE AMBOS MODELOS, que
    indica cuanto coinciden, y la fraccion de cuadro que cada uno atribuye al
    auto. Donde discrepan es donde conviene mirar a ojo.
    """
    filas = []
    for ruta in rutas:
        m_yolo, i_yolo = mascara_auto_yolo(ruta)
        m_deep, i_deep = mascara_auto_deeplab(ruta)

        bgr = cv2.imread(str(ruta))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pixeles = rgb.shape[0] * rgb.shape[1]

        fila = {
            "archivo": ruta.name,
            "yolo_detecto": m_yolo is not None,
            "yolo_instancias": i_yolo["instancias"],
            "yolo_confianza": i_yolo["confianza"],
            "yolo_area": float(m_yolo.sum() / pixeles) if m_yolo is not None else 0.0,
            "yolo_ms": round(i_yolo["ms"], 1),
            "deeplab_detecto": m_deep is not None,
            "deeplab_area": float(m_deep.sum() / pixeles) if m_deep is not None else 0.0,
            "deeplab_ms": round(i_deep["ms"], 1),
            "iou_entre_modelos": (
                iou_mascaras(m_yolo, m_deep) if m_yolo is not None and m_deep is not None else 0.0
            ),
        }
        filas.append(fila)

        if mostrar:
            _dibujar(rgb, m_yolo, m_deep, ruta.name, fila)

    return filas


def _superponer(rgb: np.ndarray, mascara: np.ndarray | None, color) -> np.ndarray:
    salida = rgb.copy()
    if mascara is None:
        return salida
    capa = np.zeros_like(rgb)
    capa[mascara] = color
    return cv2.addWeighted(salida, 0.65, capa, 0.35, 0)


def _dibujar(rgb, m_yolo, m_deep, nombre: str, fila: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    axes[0].imshow(rgb)
    axes[0].set_title("Original")

    axes[1].imshow(_superponer(rgb, m_yolo, (0, 255, 0)))
    conf = fila["yolo_confianza"]
    axes[1].set_title(
        f"YOLOv11-seg (instancias)\n"
        f"{fila['yolo_instancias']} auto(s), conf {conf:.2f}" if conf is not None
        else "YOLOv11-seg: sin deteccion"
    )

    axes[2].imshow(_superponer(rgb, m_deep, (255, 0, 0)))
    axes[2].set_title(f"DeepLabV3 (semantica)\narea {fila['deeplab_area']:.1%}")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"{nombre}  ·  IoU entre modelos: {fila['iou_entre_modelos']:.3f}", fontsize=12)
    fig.tight_layout()
    plt.show()


def tabla(filas: list[dict]) -> None:
    cols = ["archivo", "yolo_instancias", "yolo_confianza", "yolo_area",
            "deeplab_area", "iou_entre_modelos", "yolo_ms", "deeplab_ms"]
    print(" | ".join(c[:16].ljust(16) for c in cols))
    print("-+-".join("-" * 16 for _ in cols))
    for f in filas:
        valores = []
        for c in cols:
            v = f[c]
            valores.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        print(" | ".join(v[:16].ljust(16) for v in valores))
