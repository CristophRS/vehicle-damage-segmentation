# Segmentación y cuantificación de daños en vehículos

Sistema de visión por computador que calcula **qué porcentaje de la carrocería
de un vehículo presenta daño**, a partir de una sola fotografía del siniestro.

El objetivo es reducir la subjetividad en la evaluación pericial: en lugar de
"daño leve" o "daño considerable", devuelve una cifra medible y reproducible.

---

## Cómo funciona

El problema real no es detectar el daño, sino **ponerlo en escala**. Cinco mil
píxeles dañados sobre un auto que ocupa medio encuadre no significan lo mismo
que sobre uno fotografiado de lejos. Por eso el sistema usa dos modelos:

| Etapa | Modelo | Qué aporta |
|---|---|---|
| Aislar el vehículo | **YOLOv11-seg** (preentrenado, COCO) | El denominador: cuántos píxeles son carrocería |
| Marcar el daño | **DeepLabV3-ResNet50** (reentrenado) | El numerador: cuántos de esos píxeles están dañados |

El daño solo cuenta **dentro** del vehículo. Sin esa intersección, una sombra o
un objeto del fondo marcado por error inflaría el resultado.

```
porcentaje = área de daño ∩ área de vehículo
             ───────────────────────────────  × 100
                    área de vehículo
```

---

## Por qué YOLO para el vehículo y no segmentación semántica

El proyecto compara los dos enfoques sobre las mismas imágenes:

- **YOLOv11-seg** hace segmentación **por instancias**: devuelve una máscara
  separada por cada objeto, con su clase y su confianza.
- **DeepLabV3** hace segmentación **semántica**: asigna una clase a cada píxel,
  sin separar objetos.

La diferencia decide el caso de uso. Para peritar **un** vehículo hay que poder
aislarlo: si en la foto hay dos autos, la segmentación semántica los devuelve
como una sola mancha y el denominador queda mal. Esa es la razón de fondo, por
encima de cualquier diferencia de exactitud entre los dos.

Como el dataset no trae etiquetas de "auto", la comparación no mide IoU contra
la verdad: mide el **IoU entre ambos modelos** —cuánto coinciden—, el área que
cada uno atribuye al vehículo y el tiempo de inferencia.

---

## Decisiones de diseño

**Métrica principal: IoU de la clase daño.** Ni pixel accuracy ni mIoU. El daño
ocupa una fracción pequeña del encuadre, de modo que un modelo que prediga
"fondo" en todas partes supera el 95 % de acierto por píxel con IoU de daño
igual a cero. El mejor checkpoint se elige por esa métrica.

**La matriz de confusión se acumula, no se promedia.** Promediar el IoU de cada
lote pondera mal las imágenes con poca área de la clase. Se acumula la matriz
por píxel sobre todo el conjunto y las métricas se derivan de ahí.

**Pérdida combinada: entropía cruzada ponderada + Dice.** La entropía cruzada
optimiza el acierto por píxel, y con esta proporción de clases su mínimo está
cerca de "todo es fondo". El término Dice optimiza directamente el solapamiento,
que es lo que mide el IoU. La mezcla entrena más estable que cualquiera sola.

**Fine-tuning, no entrenamiento desde cero.** Unos cientos de imágenes no
alcanzan para que una red de segmentación converja a nada útil. El backbone de
ImageNet ya trae los filtros de borde y textura que la tarea necesita, y recibe
una fracción del learning rate de la cabeza nueva para no destruirlos.

**Máscaras interpoladas por vecino más cercano.** Interpolar una máscara de
forma bilineal inventa etiquetas intermedias que no corresponden a ninguna
clase.

---

## Métricas implementadas

Todas se derivan de una matriz de confusión por píxel, en `src/metrics.py`:

| Métrica | Fórmula | Para qué |
|---|---|---|
| **IoU** (Jaccard) | TP / (TP + FP + FN) | Métrica estándar de segmentación y detección |
| **Dice** (F1 por píxel) | 2·TP / (2·TP + FP + FN) | Más indulgente con errores pequeños |
| **Precisión** | TP / (TP + FP) | Cuánto de lo marcado como daño lo era |
| **Recall** | TP / (TP + FN) | Cuánto del daño real se encontró |
| **mIoU** | media de IoU por clase | Resumen global |

---

## Estructura

```
.
├── notebooks/
│   └── vehicle_damage_segmentation.ipynb   Flujo completo, listo para Colab
├── src/
│   ├── config.py            Rutas, clases, hiperparámetros, clave por entorno
│   ├── data.py              Descarga de Roboflow y pares imagen-máscara
│   ├── car_segmentation.py  YOLOv11-seg frente a DeepLabV3 para el vehículo
│   ├── damage_model.py      DeepLabV3 con cabeza nueva, Dice y pérdida combinada
│   ├── train.py             Entrenamiento y métricas por época
│   ├── metrics.py           IoU, Dice, precisión, recall y matriz de confusión
│   └── damage_ratio.py      Cálculo del porcentaje de daño y severidad
├── assets/                  Figuras e historiales generados
├── requirements.txt
└── .gitignore
```

Datos, pesos y checkpoints están en `.gitignore`.

---

## Seguridad de credenciales

La clave de API de Roboflow **no está en el repositorio**. Se lee de la variable
de entorno `ROBOFLOW_API_KEY`, y el notebook la pide por teclado o la toma de
los secretos de Colab:

```python
from google.colab import userdata
os.environ["ROBOFLOW_API_KEY"] = userdata.get("ROBOFLOW_API_KEY")
```

Si falta, `src/config.py` lanza un error explícito en lugar de fallar con un 401
opaco.

---

## Cómo ejecutarlo

### Colab

Abrir `notebooks/vehicle_damage_segmentation.ipynb`, activar GPU T4 y ejecutar
en orden. El notebook clona el repositorio, instala dependencias, pide la clave
y descarga el dataset.

### Local

```bash
git clone https://github.com/CristophRS/vehicle-damage-segmentation.git
cd vehicle-damage-segmentation
pip install -r requirements.txt

export ROBOFLOW_API_KEY="tu_clave"
python -m src.train --epochs 25 --img-size 384
```

---

## Resultados

> Pendiente de completar tras ejecutar el notebook.

### Vehículo: YOLOv11-seg frente a DeepLabV3

| Imagen | Instancias YOLO | Confianza | Área YOLO | Área DeepLab | IoU entre modelos | ms YOLO | ms DeepLab |
|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — |

### Daño: DeepLabV3 reentrenado

| Clase | IoU | Dice | Precisión | Recall |
|---|---|---|---|---|
| fondo | — | — | — | — |
| daño | — | — | — | — |

### Cuantificación

| Imagen | Área vehículo (px) | Área daño (px) | % daño | Severidad |
|---|---|---|---|---|
| — | — | — | — | — |

---

## Stack

PyTorch · torchvision · Ultralytics YOLOv11 · OpenCV · Roboflow · scikit-learn · matplotlib

---

## Autor

**Cristopher Leonardo Rojas Sánchez** — Ingeniería Mecatrónica, UTEC
[LinkedIn](https://www.linkedin.com/in/cristopher-leonardo-rojas-sanchez)
