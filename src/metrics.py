"""Metricas de segmentacion: IoU, Dice y matriz de confusion por pixel.

El IoU (Intersection over Union, o indice de Jaccard) es la metrica estandar de
segmentacion y deteccion. Mide cuanto se solapan la prediccion y la verdad:

    IoU = area de interseccion / area de union

Se prefiere al accuracy por pixel porque este ultimo engana cuando una clase
domina la imagen. En este dataset el dano ocupa una fraccion pequena del cuadro:
un modelo que prediga "fondo" en todas partes supera el 95 % de accuracy por
pixel y tiene IoU de dano igual a cero.
"""

from __future__ import annotations

import numpy as np
import torch


class SegmentationMeter:
    """Acumula una matriz de confusion por pixel y deriva las metricas de ahi.

    Acumular la matriz y calcular al final no es lo mismo que promediar los IoU
    de cada lote: el promedio por lote pondera mal las imagenes con poca area de
    la clase. Esta es la forma correcta.
    """

    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.reset()

    def reset(self) -> None:
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        """pred y target son mapas de etiquetas enteras de forma (N, H, W)."""
        p = pred.flatten().cpu().numpy()
        t = target.flatten().cpu().numpy()
        valido = (t >= 0) & (t < self.num_classes)
        indices = self.num_classes * t[valido].astype(int) + p[valido].astype(int)
        self.confusion += np.bincount(
            indices, minlength=self.num_classes ** 2
        ).reshape(self.num_classes, self.num_classes)

    def iou_por_clase(self) -> np.ndarray:
        """IoU de cada clase a partir de la matriz de confusion.

        Para la clase i:  IoU = TP / (TP + FP + FN)
        donde TP es la diagonal, FP la suma de su columna y FN la de su fila.
        """
        cm = self.confusion.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        union = tp + fp + fn
        return np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)

    def dice_por_clase(self) -> np.ndarray:
        """Coeficiente Dice (F1 por pixel): 2·TP / (2·TP + FP + FN).

        Es mas indulgente que el IoU con los errores pequenos; se reporta junto
        a el porque es la metrica habitual en segmentacion medica e industrial.
        """
        cm = self.confusion.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        den = 2 * tp + fp + fn
        return np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)

    def miou(self) -> float:
        """IoU medio sobre todas las clases."""
        return float(self.iou_por_clase().mean())

    def precision_recall_por_clase(self) -> tuple[np.ndarray, np.ndarray]:
        cm = self.confusion.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        return prec, rec

    def pixel_accuracy(self) -> float:
        cm = self.confusion
        return float(np.diag(cm).sum() / max(cm.sum(), 1))

    def resumen(self, nombres: list[str]) -> dict:
        iou = self.iou_por_clase()
        dice = self.dice_por_clase()
        prec, rec = self.precision_recall_por_clase()
        return {
            "pixel_accuracy": self.pixel_accuracy(),
            "miou": self.miou(),
            "por_clase": {
                n: {
                    "iou": float(iou[i]),
                    "dice": float(dice[i]),
                    "precision": float(prec[i]),
                    "recall": float(rec[i]),
                }
                for i, n in enumerate(nombres)
            },
        }


def iou_mascaras(a: np.ndarray, b: np.ndarray) -> float:
    """IoU entre dos mascaras binarias sueltas.

    Util para comparar la mascara de auto que produce YOLO contra la de
    DeepLabV3 sin necesidad de etiquetas: mide cuanto coinciden entre si.
    """
    a, b = a.astype(bool), b.astype(bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def imprimir_resumen(resumen: dict, titulo: str) -> None:
    print(f"=== {titulo} ===")
    print(f"Pixel accuracy : {resumen['pixel_accuracy']:.4f}")
    print(f"mIoU           : {resumen['miou']:.4f}\n")
    print(f"{'clase':<12} {'IoU':>8} {'Dice':>8} {'Prec':>8} {'Recall':>8}")
    print("-" * 46)
    for nombre, m in resumen["por_clase"].items():
        print(
            f"{nombre:<12} {m['iou']:>8.4f} {m['dice']:>8.4f} "
            f"{m['precision']:>8.4f} {m['recall']:>8.4f}"
        )
