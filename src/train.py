"""Entrenamiento del modelo de segmentacion de danos."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict

import numpy as np
import torch
from tqdm.auto import tqdm

from .config import CLASSES, NUM_CLASSES, PATHS, TrainConfig
from .damage_model import CombinedLoss, build_model, count_parameters, param_groups
from .data import build_loaders
from .metrics import SegmentationMeter, imprimir_resumen


def set_seed(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluar(modelo, loader, criterio, dispositivo) -> dict:
    modelo.eval()
    medidor = SegmentationMeter(NUM_CLASSES)
    perdida_total, lotes = 0.0, 0

    for imgs, mascaras in loader:
        imgs, mascaras = imgs.to(dispositivo), mascaras.to(dispositivo)
        logits = modelo(imgs)["out"]
        perdida_total += criterio(logits, mascaras).item()
        lotes += 1
        medidor.update(logits.argmax(1), mascaras)

    resumen = medidor.resumen(CLASSES)
    resumen["loss"] = perdida_total / max(lotes, 1)
    resumen["iou_dano"] = resumen["por_clase"]["dano_severo"]["iou"]
    return resumen


def entrenar_epoca(modelo, loader, criterio, optimizador, dispositivo) -> dict:
    modelo.train()
    medidor = SegmentationMeter(NUM_CLASSES)
    perdida_total, lotes = 0.0, 0

    for imgs, mascaras in tqdm(loader, leave=False, desc="train"):
        imgs, mascaras = imgs.to(dispositivo), mascaras.to(dispositivo)

        optimizador.zero_grad(set_to_none=True)
        salida = modelo(imgs)
        perdida = criterio(salida["out"], mascaras)
        # La cabeza auxiliar es una salida intermedia que regulariza el
        # backbone. Se pondera menos porque su prediccion es mas gruesa.
        if "aux" in salida:
            perdida = perdida + 0.4 * criterio(salida["aux"], mascaras)
        perdida.backward()
        optimizador.step()

        perdida_total += perdida.item()
        lotes += 1
        with torch.no_grad():
            medidor.update(salida["out"].argmax(1), mascaras)

    resumen = medidor.resumen(CLASSES)
    resumen["loss"] = perdida_total / max(lotes, 1)
    resumen["iou_dano"] = resumen["por_clase"]["dano_severo"]["iou"]
    return resumen


def fit(cfg: TrainConfig | None = None) -> dict:
    """Entrena y guarda el mejor checkpoint segun el IoU de la clase dano.

    El criterio NO es el mIoU ni el pixel accuracy: la clase que importa es
    `dano_severo`, y el fondo domina de tal manera que ambas metricas globales
    se ven bien aunque esa clase se prediga mal.
    """
    cfg = cfg or TrainConfig()
    set_seed(cfg.seed)
    PATHS.ensure()

    dispositivo = get_device()
    modelo = build_model().to(dispositivo)
    train_loader, val_loader = build_loaders(cfg)

    criterio = CombinedLoss().to(dispositivo)
    optimizador = torch.optim.AdamW(
        param_groups(modelo, cfg.lr, cfg.backbone_lr_scale), weight_decay=cfg.weight_decay
    )
    planificador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=cfg.epochs)

    print(f"Dispositivo : {dispositivo}")
    print(f"Parametros  : {count_parameters(modelo):,}")

    historial, mejor_iou, mejor_epoca, sin_mejora = [], -1.0, -1, 0
    ruta_ckpt = PATHS.checkpoints / "deeplabv3_dano.pt"
    t0 = time.time()

    for epoca in range(1, cfg.epochs + 1):
        tr = entrenar_epoca(modelo, train_loader, criterio, optimizador, dispositivo)
        va = evaluar(modelo, val_loader, criterio, dispositivo)
        planificador.step()

        historial.append({"epoch": epoca, "train": tr, "val": va})
        print(
            f"[{epoca:02d}/{cfg.epochs}] "
            f"train loss {tr['loss']:.4f} IoU_dano {tr['iou_dano']:.4f} | "
            f"val loss {va['loss']:.4f} IoU_dano {va['iou_dano']:.4f} mIoU {va['miou']:.4f}"
        )

        if va["iou_dano"] > mejor_iou:
            mejor_iou, mejor_epoca, sin_mejora = va["iou_dano"], epoca, 0
            torch.save({"model": modelo.state_dict(), "cfg": asdict(cfg)}, ruta_ckpt)
        else:
            sin_mejora += 1
            if sin_mejora >= cfg.patience:
                print(f"Early stopping en la epoca {epoca}: {cfg.patience} sin mejora.")
                break

    minutos = (time.time() - t0) / 60
    mejor_val = historial[mejor_epoca - 1]["val"]
    imprimir_resumen(mejor_val, f"Mejor epoca ({mejor_epoca})")

    resultado = {
        "mejor_iou_dano": mejor_iou,
        "mejor_epoca": mejor_epoca,
        "minutos": round(minutos, 1),
        "parametros": count_parameters(modelo),
        "config": asdict(cfg),
        "mejor_val": mejor_val,
        "historial": historial,
    }
    ruta_hist = PATHS.assets / "history_deeplabv3_dano.json"
    ruta_hist.write_text(json.dumps(resultado, indent=2), encoding="utf-8")

    print(f"\nMejor IoU de dano: {mejor_iou:.4f} (epoca {mejor_epoca}) en {minutos:.1f} min")
    print(f"Checkpoint : {ruta_ckpt}")
    print(f"Historial  : {ruta_hist}")
    return resultado


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena el segmentador de danos.")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--img-size", type=int, default=TrainConfig.img_size)
    args = parser.parse_args()

    fit(TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, img_size=args.img_size
    ))


if __name__ == "__main__":
    main()
