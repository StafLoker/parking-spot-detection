---
license: other
language:
  - es
library_name: pytorch
pipeline_tag: object-detection
datasets:
  - StafLoker/Meta-PKLot-mini
tags:
  - object-detection
  - faster-rcnn
  - layout-proposal-network
  - parking
  - parking-lot
  - parking-space
  - occupancy-recognition
model-index:
  - name: LPN-FasterRCNN-parking-spot
    results:
      - task:
          type: object-detection
        dataset:
          name: Meta-PKLot-mini (test)
          type: StafLoker/Meta-PKLot-mini
          split: test
        metrics:
          - type: mean_average_precision
            name: mAP@0.5
            value: 0.425
          - type: mean_average_precision
            name: mAP@0.5:0.95
            value: 0.163
          - type: f1
            name: F1 por plaza
            value: 0.523
---

# LPN-FasterRCNN-parking-spot

Detector de plazas de aparcamiento **libres** y **ocupadas**. Dada una foto de un aparcamiento, devuelve una caja por plaza con su clase (`empty` u `occupied`) y una confianza.

Es un Faster R-CNN ResNet-50 FPN v2 con pesos de COCO, ajustado con [Meta-PKLot-mini](https://huggingface.co/datasets/StafLoker/Meta-PKLot-mini) y con la pérdida del RPN de la *Layout Proposal Network* ([Hsieh et al., 2017](https://arxiv.org/abs/1707.05972v3)).

![Predicciones en tres fotos de test](assets/predictions.png)

*Arriba, predicciones del modelo (score ≥ 0,5). Abajo, anotaciones del dataset. Verde: libre. Rojo: ocupada.*

## Descripción del modelo

| Propiedad    | Valor                                                                                                         |
| ------------ | ------------------------------------------------------------------------------------------------------------- |
| Arquitectura | Faster R-CNN ResNet-50 FPN v2 (`torchvision`), pesos iniciales COCO                                           |
| Parámetros   | 43,3 M (41,8 M entrenados)                                                                                    |
| Entrada      | foto entera **preprocesada** (ver [Uso](#uso)), reescalada a lado corto 720 y largo máximo 1280               |
| Salida       | hasta 300 cajas con clase (`1 = empty`, `2 = occupied`) y score                                               |
| Anchors      | 20, 40, 80, 160 y 320 px (uno por nivel de la FPN), proporciones alto/ancho 0,4, 0,7 y 1,1                    |
| Pesos        | `weights/LPN-FasterRCNN-parking-spot.pt`, 165 MB: `{'model': state_dict}` de la época con mejor mAP@0.5 en validation |

**Layout Proposal Network.** En un aparcamiento las plazas se repiten en filas y columnas, así que un anchor con muchas plazas vecinas alineadas es más fiable que uno aislado. Durante el entrenamiento, la pérdida de *objectness* del RPN multiplica cada anchor positivo por un score de patrón espacial K (una gaussiana sobre las plazas cercanas, vista desde 8 giros). Una plaza aislada vale K = 1, como en la pérdida normal. La inferencia no cambia: el modelo publicado es un Faster R-CNN estándar.

## Uso

Instala `torch`, `torchvision`, `opencv-python-headless`, `numpy` y `huggingface_hub`.

El modelo se entrenó con fotos preprocesadas (balance de blancos, CLAHE, gamma y bordes Canny superpuestos). **Pasa tus fotos por el mismo preprocesado**: sin él, el modelo rinde peor. La función está en [`tools/preprocessing.py`](tools/preprocessing.py) de este repositorio.

```python
import sys

import cv2
import torch
from huggingface_hub import snapshot_download
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# Preprocesado y pesos de este repositorio
repo = snapshot_download('StafLoker/LPN-FasterRCNN-parking-spot', allow_patterns=['tools/*.py', 'weights/*.pt'])
sys.path.insert(0, f'{repo}/tools')
from preprocessing import preprocess

# Modelo: la pérdida LPN solo se usa al entrenar
model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, min_size=720, max_size=1280,
                                   box_detections_per_img=300, box_score_thresh=0.05)
sizes = (20, 40, 80, 160, 320)
model.rpn.anchor_generator = AnchorGenerator(sizes=tuple((s,) for s in sizes), aspect_ratios=((0.4, 0.7, 1.1),) * len(sizes))
model.roi_heads.box_predictor = FastRCNNPredictor(1024, 3)   # fondo, empty, occupied
model.load_state_dict(torch.load(f'{repo}/weights/LPN-FasterRCNN-parking-spot.pt', map_location='cpu')['model'])
model.eval()

# Predicción
photo = preprocess(cv2.imread('parking.jpg'))                       # BGR -> BGR
tensor = torch.from_numpy(photo[..., ::-1].copy()).permute(2, 0, 1).float() / 255
with torch.no_grad():
    out = model([tensor])[0]

for (x1, y1, x2, y2), score, label in zip(out['boxes'].tolist(), out['scores'].tolist(), out['labels'].tolist()):
    if score >= 0.5:
        print(('empty', 'occupied')[label - 1], round(score, 2), (x1, y1, x2, y2))
```

Las cajas salen en píxeles de la foto original. Para reentrenar el modelo de principio a fin, usa el notebook [`notebooks/LPN-FasterRCNN-parking-spot.ipynb`](notebooks/LPN-FasterRCNN-parking-spot.ipynb) de este repositorio.

## Entrenamiento

| Parámetro        | Valor                                                                                                                                                                                          |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Datos            | [Meta-PKLot-mini](https://huggingface.co/datasets/StafLoker/Meta-PKLot-mini) 3.1, conjunto `train`: los `parkXXX` más las fotos de los `mixXXX` con al menos 5 plazas y plazas de hasta 160 px |
| Validación       | `park005` entero y el 10 % de las fotos de cada `mixXXX`                                                                                                                                       |
| Capas entrenadas | `layer3` y `layer4` del ResNet-50, FPN, RPN y cabeza de cajas. El resto, congelado                                                                                                             |
| Optimizador      | AdamW, `weight_decay` 0,05, `lr` 1e-5 en el backbone y 1e-4 en el resto, con *warmup* y *cosine annealing*                                                                                     |
| Augmentation     | rotación ±20°, inclinación ±10°, perspectiva, flip, brillo, desenfoque y *cutout* que respeta las plazas vecinas                                                                               |
| Épocas           | máximo 35; paró en la 21 (paciencia 5). La mejor, la 16, con mAP@0.5 de validation de 0,767                                                                                                    |
| Configuración    | 4 fotos por GPU (lote de 8 con las 2 T4), precisión mixta, semilla 99                                                                                                                          |
| Hardware         | 2 × NVIDIA T4                                                                                                                                                                                  |

![Pérdidas de entrenamiento y validación](assets/loss.png)

![mAP@0.5 en validation por época](assets/val_map.png)

## Resultados

Evaluación en `test`: 293 fotos de ACPDS (`mix001`), un aparcamiento que el modelo no ha visto en train ni en validation. `test_without_cross` quita las plazas con una cruz pintada en el suelo.

| Métrica            |  test | test_without_cross |
| ------------------ | ----: | -----------------: |
| mAP@0.5            | 0,425 |              0,421 |
| mAP@0.5:0.95       | 0,163 |              0,163 |
| Accuracy por plaza | 0,356 |              0,351 |
| Recall por plaza   | 0,359 |              0,354 |
| F1 por plaza       | 0,523 |              0,518 |

Una plaza anotada es un acierto si el modelo predice una caja con IoU ≥ 0,6, score ≥ 0,5 y su misma clase. Si no hay caja, cuenta como `no_detectada` y es un error. Por eso la accuracy y el recall son bajos aunque la clasificación sea buena.

![mAP y métricas por plaza](assets/metrics.png)

![Matriz de confusión en test](assets/confusion_matrix.png)

Matriz de confusión en `test` (11 236 plazas):

| Real \ Predicha | `empty` | `occupied` | `no_detectada` |
| --------------- | ------: | ---------: | -------------: |
| `empty`         |   1 803 |         65 |          3 992 |
| `occupied`      |      15 |      2 201 |          3 160 |

El modelo detecta 4 084 plazas (36,4 %) y acierta la clase en 4 004 de ellas (98,0 %). No detecta 7 152 (63,7 %).

### Comparación con modelos preentrenados

Los tres modelos de abajo son de terceros (se usan los pesos publicados, no los de este proyecto) y se evaluaron **sin reentrenar** en las mismas 293 fotos de test y con las mismas métricas.

![Comparación con modelos preentrenados](assets/comparison.png)

Modelos comparados (pesos publicados por terceros):

- YOLO26m: [simahanyan/parking-lot-yolo26m](https://huggingface.co/simahanyan/parking-lot-yolo26m)
- RT-DETR-L: [GaryFer/smart-parking-weights](https://huggingface.co/GaryFer/smart-parking-weights) (`rtdetr/run_123`)
- Faster R-CNN v2: [GaryFer/smart-parking-weights](https://huggingface.co/GaryFer/smart-parking-weights) (`fasterrcnnv2/best_seed789.pt`)

- Con YOLO26m hay un empate en mAP@0.5 (0,427 frente a 0,425). Este modelo clasifica mejor cada plaza: +0,080 de accuracy y +0,092 de F1.
- RT-DETR-L y Faster R-CNN v2 casi no aciertan ninguna plaza en este test.

## Limitaciones

- **No detecta la mayoría de las plazas de un aparcamiento nuevo**: en test no encuentra el 63,7 % (ver la matriz de confusión). Cuando las detecta, la clase es correcta casi siempre (98,0 %).
- **No se recomienda su uso comercial.** Los datos de entrenamiento mezclan licencias distintas (ver [Licencia](#licencia)).
- **Si las plazas ya están anotadas, hay una alternativa mejor**: recortar cada plaza y clasificarla (libre u ocupada) con un clasificador de imágenes, sin detectar nada. Es el enfoque basado en *patches* de [Revising deep learning methods in parking lot occupancy detection](https://arxiv.org/abs/2306.04288).
- Necesita el preprocesado descrito en [Uso](#uso). Sin él, el rendimiento baja.

## Licencia

Licencia: `other` (ver abajo).

El modelo parte de pesos COCO de `torchvision` y se entrenó con Meta-PKLot-mini, que reúne datasets con licencias distintas (CC BY 4.0, ODbL, MIT y uno sin licencia conocida, ACMPS).

## Referencias

- Hsieh, M.-R., Lin, Y.-L., Hsu, W. H. (2017). *Drone-based Object Counting by Spatially Regularized Regional Proposal Network*. ICCV. [arXiv:1707.05972](https://arxiv.org/abs/1707.05972v3).
- Dataset: [StafLoker/Meta-PKLot-mini](https://huggingface.co/datasets/StafLoker/Meta-PKLot-mini).
- Li et al. (2021). *Benchmarking Detection Transfer Learning with Vision Transformers*. [arXiv:2111.11429](https://arxiv.org/abs/2111.11429). Faster R-CNN v2 de `torchvision`.
- Martynova, A., Kuznetsov, M., Porvatov, V. et al. (2023). *Revising deep learning methods in parking lot occupancy detection*. [arXiv:2306.04288](https://arxiv.org/abs/2306.04288).

## Autores

Anthony Manzueta Difo, Stefan Oshchypok y Marina Ruiz Izu. Proyecto de Procesamiento de Imágenes por Computador, Máster Universitario en Robótica y Automatización, Universidad Carlos III de Madrid (curso 2026-27).
