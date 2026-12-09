<img src="https://www.hazfundacion.org/wp-content/uploads/2022/11/U-Carlos-III.png" width="300" alt="Universidad Carlos III de Madrid">

**Máster Universitario en Robótica y Automatización**

Asignatura: Procesamiento de Imágenes por Computador

Curso: 2026-27

Autores:
- Anthony Manzueta Difo
- Stefan Oshchypok
- Marina Ruiz Izu

# Reconocimiento de ocupación de plazas de aparcamiento mediante fine-tuning de redes preentrenadas

Dada una foto de un aparcamiento, el sistema localiza cada plaza y dice si está **libre** u **ocupada**. El proyecto reúne un dataset propio, la comparación de varias redes preentrenadas y ajustadas, y un modelo final publicado.

![Predicciones del modelo final en tres fotos de test](huggingface/model/assets/predictions.png)

*Arriba, predicciones del modelo final. Abajo, anotaciones del dataset. Verde: libre. Rojo: ocupada.*

## Publicado en Hugging Face

| Recurso | Enlace                                                                                                | Contenido                                                                                                                                        |
| ------- | ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| Dataset | [StafLoker/Meta-PKLot-mini](https://huggingface.co/datasets/StafLoker/Meta-PKLot-mini)                | 4 648 fotos de 11 datasets públicos de aparcamientos, 196 829 plazas anotadas como libres u ocupadas, en formato COCO                            |
| Modelo  | [StafLoker/LPN-FasterRCNN-parking-spot](https://huggingface.co/StafLoker/LPN-FasterRCNN-parking-spot) | Faster R-CNN ResNet-50 FPN v2 ajustado con la pérdida de la *Layout Proposal Network* ([Hsieh et al., 2017](https://arxiv.org/abs/1707.05972v3)) |

## Resultados

Todos los modelos se evalúan en las mismas 293 fotos de test (ACPDS), un aparcamiento que no se usa en train ni en validation.

![Ranking de modelos en test](results/global/ranking_test.png)

Preentrenado frente al mejor fine-tuning de cada familia (mAP@0.5 en test):

![Preentrenado frente a fine-tuning](results/global/pretrained_vs_finetuning.png)

El modelo publicado, `LPN-FasterRCNN-parking-spot`, es el fine-tuning con mejor F1 por plaza (0,523; mAP@0.5 0,425). El YOLO26m preentrenado iguala su mAP@0.5 (0,427), pero clasifica peor cada plaza.

## Estructura del repositorio

| Carpeta                | Contenido                                                                         |
| ---------------------- | --------------------------------------------------------------------------------- |
| `notebooks/`           | Un notebook por experimento: preentrenados, fine-tuning, dos pasos y preprocesado |
| `results/fine_tuning/` | Métricas y predicciones de cada experimento                                       |
| `results/global/`      | Rankings, comparaciones y predicciones de todos los modelos                       |
| `scripts/`             | `global_metrics.py`: genera las figuras de `results/global/`                      |
| `huggingface/`         | Tarjetas, herramientas y notebook que se publican en Hugging Face                 |

