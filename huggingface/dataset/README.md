---
pretty_name: Meta-PKLot-mini
license: other
language:
  - es
size_categories:
  - 1K<n<10K
task_categories:
  - object-detection
tags:
  - computer-vision
  - parking
  - parking-lot
  - occupancy-recognition
  - coco
---

# Meta-PKLot-mini

Dataset para detectar plazas de aparcamiento libres y ocupadas, en formato COCO. Reúne 4 648 fotos de 11 datasets públicos (PKLot, CNRPark-EXT, ACPDS, ACMPS y siete de Roboflow Universe) con 196 829 plazas anotadas. Cada foto lleva su reparto en `train`, `validation` o `test`. Versión 3.1.

![Una imagen por subset, con sus plazas](assets/example_photos.png)

*Verde: plaza libre. Naranja: plaza ocupada. Cada título lleva el nombre del subset (`parkXXX` o `mixXXX`), su dataset y su split.*

## Origen

| Dataset                 | Fotos | Licencia   | Fuente                                                                                                                                                          |
| ----------------------- | ----: | ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| PKLot                   | 1 050 | CC BY 4.0  | [MetaPKLot](https://huggingface.co/datasets/DSBD-Research/MetaPKLot-Dataset)                                                                                    |
| CNRPark-EXT             | 1 440 | ODbL v1.0  | [MetaPKLot](https://huggingface.co/datasets/DSBD-Research/MetaPKLot-Dataset)                                                                                    |
| ACPDS                   |   293 | MIT        | [Eighonet/parking-research](https://github.com/Eighonet/parking-research)                                                                                       |
| ACMPS                   |   650 | No se sabe | [Eighonet/parking-research](https://github.com/Eighonet/parking-research)                                                                                       |
| taa-Parking             |     5 | CC BY 4.0  | [Roboflow Universe: taahaa/parking-9iiqh](https://universe.roboflow.com/taahaa/parking-9iiqh)                                                                   |
| uas-Space-Detection     |   650 | CC BY 4.0  | [Roboflow Universe: uasml-heuvm/space-detection-pwnni](https://universe.roboflow.com/uasml-heuvm/space-detection-pwnni)                                         |
| chu-Parking-Area        |   222 | MIT        | [Roboflow Universe: chungneung-lee/parking-area-envyz](https://universe.roboflow.com/chungneung-lee/parking-area-envyz)                                         |
| nyc-ParkingOccupancy    |   143 | CC BY 4.0  | [Roboflow Universe: nycu-7eryh/parkingoccupancy](https://universe.roboflow.com/nycu-7eryh/parkingoccupancy)                                                     |
| ang-My-First-Project    |    92 | CC BY 4.0  | [Roboflow Universe: angusliu/my-first-project-jy7p9](https://universe.roboflow.com/angusliu/my-first-project-jy7p9)                                             |
| par-Parking-Lot         |    30 | CC BY 4.0  | [Roboflow Universe: parking-lot-mttit/parking-lot-egjcr](https://universe.roboflow.com/parking-lot-mttit/parking-lot-egjcr)                                     |
| hel-Parking-Lot-Project |    73 | CC BY 4.0  | [Roboflow Universe: hello-world-allison-kanabay/parking-lot-project-akaxh](https://universe.roboflow.com/hello-world-allison-kanabay/parking-lot-project-akaxh) |

PKLot, CNRPark-EXT, ACPDS y ACMPS salen de [Meta-PKLot-mini 2.0](https://huggingface.co/datasets/StafLoker/Meta-PKLot-mini). Los siete de Roboflow se usan sin data augmentation; cuatro de ellos (`taa-Parking`, `nyc-ParkingOccupancy`, `ang-My-First-Project` y `hel-Parking-Lot-Project`) se descargan de una copia propia en Roboflow, porque el original solo ofrece versiones con augmentation. Cada dataset guarda en `annotations.json` su enlace original (`url`) y el de descarga (`download_url`).

Referencias:

- Marek (2021). *Image-Based Parking Space Occupancy Classification: Dataset and Baseline*. [arXiv:2107.12207](https://arxiv.org/abs/2107.12207). Origen de ACPDS.
- Martynova et al. (2023). *Revising deep learning methods in parking lot occupancy detection*. [arXiv:2306.04288](https://arxiv.org/abs/2306.04288). Reúne ACPDS, ACMPS, PKLot, CNRPark y SPKL.

## Contenido

| Propiedad         | Valor                                                                                   |
| ----------------- | --------------------------------------------------------------------------------------- |
| Imágenes          | 4 648 de 11 datasets                                                                    |
| Plazas anotadas   | 196 829 (116 380 libres y 80 449 ocupadas)                                              |
| Plazas truncadas  | 5 400 (cortadas por el borde de la foto o por el recorte)                               |
| Plazas con cruz   | 221 (X pintada en el suelo, solo en ACPDS)                                              |
| Subsets de origen | 22 (`park001`–`park008`: un solo aparcamiento; `mix001`–`mix006`: varios aparcamientos) |
| Entorno           | 4 190 de exterior y 458 de interior                                                     |
| Días distintos    | 136, de 2012-09-11 a 2022-11-17 (2 930 fotos con fecha)                                 |
| Climas            | Overcast (1 107), Rainy (607), Sunny (1 439) y Fog (50); 1 445 imágenes sin clima       |
| Franjas horarias  | morning (986), midday (1 344), afternoon (570) y night (72); 1 676 sin franja           |
| Condiciones       | Occlusion_tree (1 137), Perspective_distortion (293), Occlusion_car (102) y Glare (14)  |

Lo que no se sabe es `null`: los datasets de Roboflow casi nunca traen fecha, hora ni clima.

| Dataset                 | Subset  | Original | Imágenes | Días | Plazas libres | Plazas ocupadas | Tamaño de imagen     |
| ----------------------- | ------- | -------- | -------: | ---: | ------------: | --------------: | -------------------- |
| PKLot                   | park001 | pucpr    |      200 |   37 |        26 729 |          12 271 | 1280×580             |
| PKLot                   | park002 | ufpr04   |      500 |   30 |        12 664 |           5 462 | 1280×720             |
| PKLot                   | park003 | ufpr05   |      350 |   33 |        10 723 |           5 377 | 1280×720             |
| CNRPark-EXT             | park004 | camera1  |      160 |   23 |         3 074 |           2 526 | 922×592              |
| CNRPark-EXT             | park004 | camera2  |      160 |   23 |           764 |             836 | 1000×750             |
| CNRPark-EXT             | park004 | camera3  |      160 |   23 |         2 064 |           1 616 | 1000×750             |
| CNRPark-EXT             | park004 | camera4  |      160 |   23 |         3 999 |           2 881 | 1000×750             |
| CNRPark-EXT             | park004 | camera5  |      160 |   23 |         5 319 |           3 481 | 1000×750             |
| CNRPark-EXT             | park004 | camera6  |      160 |   23 |         5 516 |           3 284 | 1000×750             |
| CNRPark-EXT             | park004 | camera7  |      160 |   23 |         5 393 |           3 087 | 1000×750             |
| CNRPark-EXT             | park004 | camera8  |      160 |   23 |         5 200 |           3 600 | 1000×750             |
| CNRPark-EXT             | park004 | camera9  |      160 |   23 |         3 517 |           2 403 | 825×750              |
| ACPDS                   | mix001  | –        |      293 |    – |         5 860 |           5 376 | 1280×960             |
| ACMPS                   | park005 | –        |      250 |    – |         3 668 |           3 832 | 641×281              |
| ACMPS                   | park006 | –        |      400 |    – |        14 683 |          12 701 | 1158×470             |
| taa-Parking             | park007 | –        |        5 |    – |           305 |             205 | 640×233              |
| uas-Space-Detection     | mix002  | –        |      650 |    9 |         2 176 |           1 410 | 640×640              |
| chu-Parking-Area        | mix003  | –        |      222 |    4 |           378 |             199 | 416×416              |
| nyc-ParkingOccupancy    | mix004  | –        |      143 |    – |           195 |             207 | 4000×2250            |
| ang-My-First-Project    | mix005  | –        |       92 |    1 |           212 |             562 | 1702×1276 y otros 13 |
| par-Parking-Lot         | park008 | –        |       30 |    – |         3 792 |           8 048 | 1920×1080            |
| hel-Parking-Lot-Project | mix006  | –        |       73 |    – |           149 |           1 085 | 888×720 y otros 70   |

`Original` es el nombre del subset en PKLot y CNRPark-EXT. Un subset `parkXXX` es un único aparcamiento (`park004` son 9 cámaras del mismo aparcamiento) y uno `mixXXX` mezcla aparcamientos distintos, por lo que no tiene `camera` (`null`). En un `parkXXX`, `camera` es el número de cámara (1 si el aparcamiento se ve desde un solo punto).

### Reparto en train, validation y test

Cada foto lleva su `split`. Un `parkXXX` (un solo aparcamiento) va entero a un único split, porque sus fotos se parecen mucho. Un `mixXXX` mezcla sitios distintos, así que se reparte foto a foto.

| Split        | Qué lo forma                                                                        | Imágenes | % imágenes | Plazas libres | Plazas ocupadas | % libres | % ocupadas |
| ------------ | ----------------------------------------------------------------------------------- | -------: | ---------: | ------------: | --------------: | -------: | ---------: |
| `train`      | los `parkXXX` salvo `park005`, y el resto de las fotos de los mix                   |    3 988 |     85.8 % |       106 538 |          71 079 |   60.0 % |     40.0 % |
| `validation` | `park005` entero (250 fotos) y el 10 % de las fotos de cada mix (`mix002`–`mix006`) |      367 |      7.9 % |         3 982 |           3 994 |   49.9 % |     50.1 % |
| `test`       | `mix001` entero (ACPDS)                                                             |      293 |      6.3 % |         5 860 |           5 376 |   52.2 % |     47.8 % |

- `test` es ACPDS entero y `park005` es un aparcamiento entero de `validation`: el modelo no ve en `train` ninguna foto de ellos.
- Las fotos de los mixes se eligen una a una entre todos a la vez, cada vez la que acerca más `validation` al 50 % de plazas libres.

### Estructura

```text
Meta-PKLot-mini/
├── annotations.json          # COCO único con las 4 648 imágenes
├── annotations.schema.json   # JSON Schema de annotations.json
├── images/                   # 00001.jpg ... 04648.jpg (nombre = id COCO de la imagen)
├── assets/                   # figuras de este README
└── tools/                    # librería de lectura, preprocesado y data augmentation opcionales
```

### Formato de las anotaciones

JSON tipo COCO con un esquema propio, descrito en `annotations.schema.json` (JSON Schema, versión 2020-12). Dataset, subset, entorno, clima, franja horaria, condiciones y tipo de plaza son listas de consulta, y cada imagen o plaza guarda solo el id. Todos los ids empiezan en 1.

```json
{
  "info": {},          // descripción, versión (3.0) y origen
  "licenses": [],      // CC BY 4.0, ODbL v1.0, MIT, not stated
  "categories": [],    // 1 = empty, 2 = occupied
  "environments": [],  // 1 outdoor, 2 indoor
  "climates": [],      // 1 Overcast, 2 Rainy, 3 Sunny, 4 Fog (el Cloudy de PKLot es Overcast)
  "times_of_day": [],  // 1 morning, 2 midday, 3 afternoon, 4 night
  "conditions": [],    // 1 Glare, 2 Occlusion_car, 3 Occlusion_tree, 4 Perspective_distortion
  "spot_types": [],    // 1 normal, 2 cross (X pintada en el suelo)
  "datasets": [],      // los 11 datasets de origen, con licencia y enlaces
  "subsets": [],       // parkXXX (un aparcamiento) o mixXXX (varios), con su nombre original y cámara
  "images": [],
  "annotations": []
}
```

Listas de consulta. `images[].subset_id` apunta a `subsets`, `subsets[].dataset_id` a `datasets` y `datasets[].license_id` a `licenses`:

```json
"datasets": [
  {"id": 1, "name": "PKLot", "license_id": 1,
   "url": "https://web.inf.ufpr.br/vri/databases/parking-lot-database/",
   "download_url": "https://huggingface.co/datasets/DSBD-Research/MetaPKLot-Dataset"},
  {"id": 8, "name": "nyc-ParkingOccupancy", "license_id": 1,
   "url": "https://universe.roboflow.com/nycu-7eryh/parkingoccupancy",
   "download_url": "https://universe.roboflow.com/stafloker/parkingoccupancy-inie6"},
  ...
],
"subsets": [
  {"id": 1,  "dataset_id": 1, "parking": "park001", "original": "pucpr",   "camera": 1},
  {"id": 4,  "dataset_id": 2, "parking": "park004", "original": "camera1", "camera": 1},
  {"id": 13, "dataset_id": 3, "parking": "mix001",  "original": null,      "camera": null}
]
```

Cada imagen (`images`):

```json
{
  "id": 1,
  "file_name": "images/00001.jpg",
  "width": 922, "height": 592,
  "subset_id": 4,
  "split": "train",
  "environment_id": 1,
  "date": "2015-12-19", "hour": 9,
  "time_of_day_id": 1,
  "climate_id": 1,
  "condition_ids": [3],
  "original": {
    "file_name": "CNRPark-EXT/camera1/OVERCAST/2015-12-19/2015-12-19_09_18_00.jpg",
    "crop": [78, 158, 922, 592]
  }
}
```

- `file_name`: ruta relativa a la raíz del dataset.
- `subset_id`: el dataset se obtiene de `subsets[].dataset_id`.
- `split`: `train`, `validation` o `test`.
- `environment_id`: siempre tiene valor (exterior o interior).
- `date`, `hour`: `null` si el nombre de la foto no los dice.
- `time_of_day_id`: `morning` de 6 a 10 h, `midday` de 11 a 15 h, `afternoon` de 16 a 19 h y `night` de 20 a 5 h. Sin hora, la franja sale de la etiqueta de la foto cuando la tiene (`night` en ACPDS y ACMPS, `midday` en `taa-Parking`); si no, es `null`.
- `climate_id`: `null` si no se sabe.
- `condition_ids`: etiquetas de escena. Vacío casi siempre fuera de CNRPark-EXT, ACPDS y ACMPS.
- `original`: de dónde sale la foto. `file_name` es el nombre de la foto en el dataset de origen. `crop = [x, y, w, h]` es el recorte aplicado, en coordenadas de la foto original, y es `null` si no se recorta.

Cada anotación (`annotations`):

```json
{
  "id": 1,
  "image_id": 1,
  "category_id": 1,
  "segmentation": [[313.4, 170.6, 357.0, 199.4, 269.0, 261.5, 218.0, 234.4]],
  "bbox": [218.0, 170.6, 139.0, 90.9],
  "area": 5540.55,
  "truncated": 0,
  "spot_type_id": 1
}
```

- `segmentation`: polígono de la plaza, en coordenadas de la foto. En los datasets de Roboflow que solo traen caja es la propia `bbox`.
- `bbox`: `[x, y, ancho, alto]`, con `(x, y)` en la esquina superior izquierda.
- `area`: área del polígono.
- `truncated`: 1 si el borde de la foto o el recorte cortó la plaza.
- `spot_type_id`: `2` (`cross`) para las plazas con una X pintada en el suelo.

## Análisis

### Balance de clases

Hay un 59 % de plazas libres y un 41 % de ocupadas.

![Porcentaje de plazas libres y ocupadas por subset](assets/class_balance.png)

### Ocupación según franja horaria y clima

Porcentaje de plazas ocupadas en cada condición, por dataset. `sin etiqueta` agrupa las fotos sin franja horaria o sin clima, que son la mayoría de las de los datasets de Roboflow.

![Ocupación por franja horaria y clima](assets/occupancy.png)

### Imágenes por subset, franja y clima

Las casillas a 0 indican condiciones que el modelo no verá en ese subset.

![Imágenes por subset, franja y clima](assets/coverage.png)

### Condiciones

Imágenes con cada etiqueta de escena, por dataset.

![Imágenes por condición](assets/conditions.png)

### Tamaño de las plazas

Ancho y alto de la `bbox` en píxeles, en escala logarítmica.

![Tamaño de las bbox](assets/spot_sizes.png)

### Recortes de plazas

Plazas recortadas por su `bbox`.

![Plazas libres y ocupadas](assets/spot_crops.png)

## Uso

### Con la librería de `tools/`

- `meta_pklot_mini.py` lee y valida el dataset: la estructura contra `annotations.schema.json` (necesita `jsonschema`), y después las referencias entre tablas, la geometría y las fotos (necesita Pillow).
- `meta_pklot_mini_prep.py` es opcional: preprocesa todas las fotos una sola vez (necesita OpenCV). Las anotaciones siguen valiendo, porque el tamaño no cambia.
- `meta_pklot_mini_aug.py` es opcional: data augmentation que transforma los polígonos de las plazas con la foto (rotación, perspectiva, inclinación, flip, brillo, desenfoque, aplastado vertical, ojo de pez, mosaic y cutout). Necesita numpy y OpenCV.

```python
import sys
from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id='StafLoker/Meta-PKLot-mini',
    repo_type='dataset',
    local_dir='Meta-PKLot-mini',
)
sys.path.insert(0, f'{path}/tools')

from meta_pklot_mini import MetaPKLotMini

ds = MetaPKLotMini(path)                          # valida el JSON y las imágenes al cargar
train = ds.photos(split='train')                  # las fotos de cada split
validation = ds.photos(split='validation')
test = ds.photos(split='test')
indoor = ds.photos(environment='indoor')          # los filtros se combinan
photos = ds.photos(dataset='PKLot', climate='Sunny')
photo = ds.photo(1)                               # por id COCO
photo.image(), photo.spots                        # imagen PIL y plazas (label, bbox, polygon...)
```

#### Filtros de `ds.photos(...)`

Todos son opcionales, van por nombre y se combinan. Un nombre que no existe lanza `UnknownNameError`.

| Filtro                                                                                   | Qué deja                                                                                                                                                                                         | Ejemplo                                                         |
| ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------- |
| `dataset`, `parking`, `split`, `environment`, `climate`, `time_of_day`, `camera`, `date` | Igualdad con ese valor                                                                                                                                                                           | `ds.photos(dataset='PKLot', climate='Sunny')`                   |
| `condition`                                                                              | Fotos que tienen esa condición                                                                                                                                                                   | `ds.photos(condition='Glare')`                                  |
| `kind`                                                                                   | `'park'`: todos los `parkXXX`; `'mix'`: todos los `mixXXX`                                                                                                                                       | `ds.photos(split='train', kind='park')`                         |
| `original_subset`                                                                        | Nombre del subconjunto original (parking de PKLot, cámara de CNRPark-EXT)                                                                                                                        | `ds.photos(original_subset='pucpr')`                            |
| `min_spots`, `max_spots`                                                                 | Número de plazas entre esos límites                                                                                                                                                              | `ds.photos(min_spots=5, max_spots=50)`                          |
| `max_spot_size`, `rescale`                                                               | Mediana de √(ancho·alto) de las plazas de hasta ese tamaño en píxeles; con `rescale=(lado_corto, lado_largo)` se mide en la foto reescalada como lo hace torchvision. Quita las fotos sin plazas | `ds.photos(kind='mix', max_spot_size=160, rescale=(720, 1280))` |
| `hours`                                                                                  | Hora de la foto entre esos valores, ambos incluidos. Quita las fotos sin hora                                                                                                                    | `ds.photos(hours=(6, 11))`                                      |
| `occupancy`                                                                              | Fracción de plazas ocupadas entre esos valores. Quita las fotos sin plazas                                                                                                                       | `ds.photos(occupancy=(0, 0.2))`                                 |
| `with_cross`                                                                             | `False`: fotos sin plazas de tipo `cross`; `True`: fotos que tienen alguna                                                                                                                       | `ds.photos(split='test', with_cross=False)`                     |

Cada foto ofrece también `photo.median_spot_size(rescale)`, `photo.occupancy` y `photo.has_cross`.

```python
from meta_pklot_mini_prep import preprocess_dataset

preprocess_dataset(path, 'Meta-PKLot-mini-prep')  # copia preprocesada, con su annotations.json
```

Si `annotations.json` está mal formado, la carga lanza `SchemaError`, `IntegrityError`, `GeometryError` o `ImageFileError` con la lista de problemas.

### Data augmentation

Solo sobre `train`: `validation` y `test` no se aumentan. Valores de partida en `AUGMENTATION`:

| Técnica             | Valor                                                              | Para qué                                                                                                                                      |
| ------------------- | ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Mosaic              | probabilidad 0,3                                                   | cambia el entorno de cada plaza, útil con cámaras fijas que repiten siempre el mismo encuadre                                                 |
| Aplastado vertical  | siempre, alto entre el 60 % y el 100 %                             | acerca la forma de las plazas a la de cámaras más oblicuas                                                                                    |
| Rotación            | siempre, ángulo entre -20° y 20°                                   | cámaras que no miran igual de recto                                                                                                           |
| Inclinación (shear) | siempre, ángulo entre -10° y 10°, horizontal y vertical            | deforma las plazas como otro punto de vista                                                                                                   |
| Perspectiva         | siempre, coeficiente entre -0,0005 y 0,0005, horizontal y vertical | cambia cómo se estrechan las filas hacia el fondo                                                                                             |
| Ojo de pez          | siempre, fuerza `k` entre 0 y 0,35                                 | imita el gran angular de algunas cámaras: curva las líneas y deja las esquinas grises                                                         |
| Flip horizontal     | probabilidad 0,5                                                   | duplica los puntos de vista sin cambiar las plazas                                                                                            |
| Desenfoque          | siempre, sigma entre 0 y 2 px                                      | fotos movidas o de menor calidad                                                                                                              |
| Brillo              | siempre, factor entre 0,4 y 1,6                                    | interiores con luz artificial, y noche y niebla, que son pocas fotos                                                                          |
| Cutout              | probabilidad 0,55 por plaza, solo en fotos con 10 plazas o más     | tapa plazas enteras y quita su etiqueta, para que el modelo no memorice la disposición; deja siempre al menos 2 vecinas visibles a cada plaza |

Se aplican en el orden de la tabla (el mosaic se sortea aparte y antes que el resto).

```python
from meta_pklot_mini_aug import AUGMENTATION, augment, cutout, to_boxes

photo, polygons, keep = augment(photo, polygons, AUGMENTATION, rng)   # rng: np.random.default_rng(seed)
photo, keep2 = cutout(photo, polygons, AUGMENTATION, rng)
```

### Solo el JSON

```python
import json

coco = json.load(open(f'{path}/annotations.json'))
train_ids = [im['id'] for im in coco['images'] if im['split'] == 'train']
```

## Licencia

Meta-PKLot-mini mezcla recursos con condiciones distintas, por lo que usa `license: other`:

- **PKLot, `taa-Parking`, `uas-Space-Detection`, `nyc-ParkingOccupancy`, `ang-My-First-Project`, `par-Parking-Lot` y `hel-Parking-Lot-Project`:** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **CNRPark-EXT:** Open Data Commons Open Database License (ODbL) v1.0.
- **ACPDS y `chu-Parking-Area`:** MIT.
- **ACMPS:** no se sabe la licencia de los datos.

Consulta las condiciones de cada dataset original antes de reutilizar las imágenes. El `subset_id` de cada imagen indica a qué dataset pertenece y `datasets[].license_id`, su licencia.

## Autores

Anthony Manzueta Difo, Stefan Oshchypok, Marina Ruiz Izu.
