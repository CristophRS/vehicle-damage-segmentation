# Segmentación y cuantificación de daños en vehículos

Sistema de visión por computador que calcula **qué porcentaje de la carrocería
de un vehículo presenta daño**, a partir de una sola fotografía del siniestro.

El objetivo es reducir la subjetividad en la evaluación pericial: en lugar de
"daño leve" o "daño considerable", devuelve una cifra medible y reproducible.

---

## Hallazgo sobre el dataset, y qué se puede medir con él

Antes de entrenar nada, el proyecto auditó las 598 máscaras del dataset de
Roboflow. Aparecieron dos problemas que cambian lo que el sistema puede
afirmar:

**1. El `_classes.csv` no coincide con las máscaras.** El archivo declara los
valores `0 = background, 1 = No Damage, 2 = Severe Damage`. Las máscaras
exportadas usan **0, 3 y 4**. El mapeo real, confirmado también de forma
visual, es `3 = sin daño` y `4 = daño severo`. Tomar el CSV al pie de la letra
produce un modelo entrenado contra etiquetas inexistentes.

| Split | Imágenes | Valor 0 | Valor 3 | Valor 4 |
|---|---:|---:|---:|---:|
| train | 502 | 59,2 % px | 129 imgs · 15,5 % | 369 imgs · 25,3 % |
| valid | 68 | 56,0 % px | 19 imgs · 17,2 % | 49 imgs · 26,8 % |
| test | 28 | 55,4 % px | 14 imgs · 30,4 % | 14 imgs · 14,2 % |

**2. La anotación cubre la carrocería completa, no la zona golpeada.** En
train, 129 + 369 = 498 de 502 imágenes contienen el valor 3 *o* el 4, casi
nunca ambos. La máscara marca dónde está el vehículo y el valor del píxel
codifica el veredicto de ese vehículo.

**Consecuencia: el dataset no permite calcular qué porcentaje de la superficie
del auto está dañada.** No hay región de golpe anotada aparte de la región de
carrocería. Un sistema que dividiera píxeles de clase "daño" entre píxeles de
carrocería daría cerca del 100 % en autos chocados y 0 % en autos sanos: un
número con aspecto de métrica que solo repite la etiqueta.

Este repositorio se ajusta a lo que los datos sí sostienen, y lo deja escrito.

---

## Qué hace el sistema

Segmentación semántica de tres clases —**fondo**, **carrocería sin daño** y
**carrocería con daño severo**— que localiza el vehículo y emite un veredicto
de severidad.

El porcentaje que devuelve es **la fracción de la carrocería que el modelo
clasifica como dañada**: una medida de extensión y confianza del veredicto, no
la superficie física de la abolladura.

```
porcentaje = píxeles clase "daño severo"
             ──────────────────────────────────────  × 100
             píxeles "sin daño" + "daño severo"
```

El denominador sale de la propia predicción, no de YOLO: mezclar el contorno de
un modelo con la predicción de otro produce porcentajes que no cierran cuando
ambos discrepan.

**YOLOv11-seg entra como control independiente.** Se reporta el IoU entre su
máscara de auto y la carrocería predicha. Un acuerdo bajo avisa de que el
modelo de daños está marcando carrocería donde no la hay, y entonces el
porcentaje no es fiable. Es una comprobación cruzada entre dos modelos
entrenados por separado.

---

## YOLO frente a segmentación semántica para localizar el vehículo

El proyecto compara los dos enfoques sobre las mismas imágenes:

- **YOLOv11-seg** hace segmentación **por instancias**: una máscara separada
  por cada objeto, con clase y confianza.
- **DeepLabV3** hace segmentación **semántica**: una clase por píxel, sin
  separar objetos.

Si en la foto hay dos autos, la semántica los devuelve como una sola mancha.
Para peritar **un** vehículo hay que poder aislarlo. Esa es la razón de fondo,
por encima de cualquier diferencia de exactitud.

Como el dataset no trae etiquetas de "auto", la comparación no mide IoU contra
la verdad: mide el **IoU entre ambos modelos**, el área que cada uno atribuye
al vehículo y el tiempo de inferencia.

---

## Decisiones de diseño

**Métrica principal: IoU de la clase `dano_severo`.** Ni pixel accuracy ni
mIoU. El fondo ocupa cerca del 59 % de los píxeles, así que ambas métricas
globales se ven bien aunque la clase que importa se prediga mal. El mejor
checkpoint se elige por el IoU de esa clase.

**La matriz de confusión se acumula, no se promedia.** Promediar el IoU de cada
lote pondera mal las imágenes con poca área de la clase. Se acumula la matriz
por píxel sobre todo el conjunto y las métricas se derivan de ahí.

**Pérdida combinada: entropía cruzada ponderada + Dice.** El fondo domina, así
que las dos clases de carrocería reciben el doble de peso. El término Dice
optimiza directamente el solapamiento, que es lo que mide el IoU. La mezcla
entrena más estable que cualquiera sola.

**Remapeo explícito de valores de máscara.** Los valores crudos 0, 3 y 4 se
convierten a índices consecutivos 0, 1 y 2. Sin ese paso, `CrossEntropyLoss`
esperaría cinco clases y dos quedarían siempre vacías.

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

### Daño: DeepLabV3 reentrenado, tres clases

Entrenamiento en Colab sobre GPU Tesla T4. DeepLabV3-ResNet50 con cabeza nueva,
48.158.278 parámetros, 502 imágenes de entrenamiento y 68 de validación,
entradas de 384 px. Parada temprana en la época 12, con el mejor punto en la
**época 6**. Tiempo total: 25 minutos.

**Pixel accuracy 0,8619 · mIoU 0,7492**

| Clase | IoU | Dice | Precisión | Recall |
|---|---:|---:|---:|---:|
| fondo | 0,7811 | 0,8771 | 0,8906 | 0,8640 |
| sin daño | 0,7581 | 0,8624 | 0,8011 | **0,9339** |
| daño severo | **0,7084** | 0,8293 | 0,8485 | 0,8110 |

### Qué dicen estos números

**El modelo se inclina a declarar los autos sanos.** La clase `sin daño` tiene
recall 0,9339 con precisión 0,8011: encuentra casi todo lo sano, pero marca
como sano cosas que no lo son. `Daño severo` va al revés, precisión 0,8485 y
recall 0,8110: cuando dice que hay daño suele acertar, pero se le escapa casi
una quinta parte.

Esa asimetría importa por el caso de uso. En un peritaje de seguros, el falso
negativo —declarar sano un auto dañado— cuesta más que el falso positivo, que
a lo sumo gatilla una revisión manual. Corregirlo pasa por subir el peso de la
clase `dano_severo` en la pérdida o mover el umbral de decisión, aceptando
perder algo de precisión a cambio de recall.

**El pixel accuracy habría contado otra historia.** 0,8619 suena bien, pero el
fondo ocupa el 56 % de los píxeles: buena parte de ese acierto es gratis. El
IoU de la clase que importa es 0,7084, quince puntos por debajo. Es la razón de
elegir el checkpoint por esa métrica y no por el acierto global.

**La parada temprana confirmó que 12 épocas bastaban.** El mejor punto fue la
época 6 y las seis siguientes no mejoraron, mientras el IoU de entrenamiento
seguía subiendo hasta 0,8451 contra 0,7018 en validación: sobreajuste claro a
partir de ahí.

### Vehículo: YOLOv11-seg frente a DeepLabV3

> Pendiente de ejecutar.

### Veredicto por imagen

> Pendiente de ejecutar.

---

## Stack

PyTorch · torchvision · Ultralytics YOLOv11 · OpenCV · Roboflow · scikit-learn · matplotlib

---

## Autor

**Cristopher Leonardo Rojas Sánchez** — Ingeniería Mecatrónica, UTEC
[LinkedIn](https://www.linkedin.com/in/cristopher-leonardo-rojas-sanchez)
