"""Validated reader for Meta-PKLot-mini 3.1. Needs `jsonschema` (the structure is checked
against annotations.schema.json); Pillow is imported when needed (checking image sizes,
opening images). Data comes out as plain, immutable types so any framework can use it.

    from meta_pklot_mini import MetaPKLotMini

    ds = MetaPKLotMini('Meta-PKLot-mini')              # validates everything on load
    ds.photos(dataset='PKLot', climate='Sunny')         # filters are keyword-only
    ds.photo(1)                                         # by COCO image id
    train = ds.photos(split='train')                    # the split of every photo is in the data
    validation = ds.photos(split='validation', environment='indoor')
    ds.photos(split='train', kind='mix', min_spots=5)   # every mixXXX; by original subset, by number of spots

    for photo in train:
        for spot in photo.spots:
            spot.label, spot.bbox_xyxy, spot.polygon
"""
from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

__all__ = [
    'MetaPKLotMini', 'Photo', 'Spot', 'SPLITS',
    'DatasetError', 'AnnotationsNotFoundError', 'SchemaError', 'IntegrityError',
    'GeometryError', 'ImageFileError', 'UnknownNameError',
]

_ERRORS_SHOWN = 10
# Coordinates are rounded to 2 decimals, so exact comparisons would reject good data.
_COORD_TOL = 0.02
SPLITS = ('train', 'validation', 'test')
_KINDS = ('park', 'mix')
_LOOKUPS = ('categories', 'environments', 'climates', 'times_of_day',
            'conditions', 'spot_types', 'datasets')
_TABLES = (*_LOOKUPS, 'subsets', 'images', 'annotations')   # the ones whose ids other tables point to


class DatasetError(Exception):
    """Base class. `problems` lists every failure of the stage, not just the first."""

    def __init__(self, problems: list[str]):
        shown = '\n  '.join(problems[:_ERRORS_SHOWN])
        more = len(problems) - _ERRORS_SHOWN
        tail = f'\n  ... and {more} more' if more > 0 else ''
        self.problems = problems
        self.message = f'{type(self).__name__}: {len(problems)} problem(s)\n  {shown}{tail}'
        super().__init__(self.message)


class SchemaError(DatasetError):
    """Unreadable JSON, or one that does not match `annotations.schema.json`."""


class IntegrityError(DatasetError):
    """Duplicate ids and ids pointing to nothing."""


class GeometryError(DatasetError):
    """Degenerate or non-finite polygons and bboxes, or ones outside the image."""


class ImageFileError(DatasetError):
    """Image missing, unreadable, or with a size different from the annotated one."""


class AnnotationsNotFoundError(DatasetError):
    """`annotations.json` is not in the dataset root."""


class UnknownNameError(ValueError):
    """A filter used a name the dataset does not have. Not a DatasetError: the data
    is fine, the call is wrong."""


def _fail_on(problems: list[str], error: type[DatasetError]) -> None:
    if problems:
        raise error(problems)


def _check_schema(coco: dict, schema_path: Path) -> None:
    """Structure, types and ranges of every table, against annotations.schema.json. What
    points to other tables or depends on several fields is not in the schema: it is checked
    by `_check_integrity` and `_check_geometry`."""
    from jsonschema import Draft202012Validator

    if not schema_path.is_file():
        raise SchemaError([f'{schema_path} does not exist'])
    schema = json.loads(schema_path.read_text(encoding='utf-8'))
    validator = Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)
    errors = sorted(validator.iter_errors(coco), key=lambda e: [str(p) for p in e.path])
    _fail_on([f'{"/".join(map(str, e.path)) or "<root>"}: {e.message}' for e in errors],
             SchemaError)


def _check_integrity(coco: dict) -> None:
    """Duplicate ids and ids that point to a row that does not exist."""
    ids = {t: Counter(r['id'] for r in coco[t]) for t in _TABLES}
    problems = [f'{table}: id {i} is duplicated'
                for table, counts in ids.items() for i, n in counts.items() if n > 1]

    pointers = (  # (table, field, table it points to)
        ('subsets', 'dataset_id', 'datasets'),
        ('images', 'subset_id', 'subsets'),
        ('images', 'environment_id', 'environments'),
        ('images', 'climate_id', 'climates'),
        ('images', 'time_of_day_id', 'times_of_day'),
        ('annotations', 'image_id', 'images'),
        ('annotations', 'category_id', 'categories'),
        ('annotations', 'spot_type_id', 'spot_types'),
    )
    for table, field, target in pointers:
        problems += [f'{table} id={row["id"]}: {field} {row[field]} does not exist'
                     for row in coco[table] if row[field] is not None and row[field] not in ids[target]]
    problems += [f'images id={i["id"]}: condition_id {c} does not exist'
                 for i in coco['images'] for c in i['condition_ids'] if c not in ids['conditions']]
    _fail_on(problems, IntegrityError)


def _check_geometry(coco: dict) -> None:
    """Even polygon length, finite values, a bbox inside the image and a bbox that is the one of the polygon."""
    problems: list[str] = []
    sizes = {i['id']: (i['width'], i['height']) for i in coco['images']}

    for a in coco['annotations']:
        where = f'annotations id={a["id"]}'
        poly, bbox = a['segmentation'][0], a['bbox']
        if len(poly) % 2:
            problems.append(f'{where}: polygon has an odd number of coordinates')
            continue
        if not all(map(math.isfinite, [*poly, *bbox, a['area']])):
            problems.append(f'{where}: has non-finite values')
            continue
        x, y, w, h = bbox
        width, height = sizes[a['image_id']]
        if w <= 0 or h <= 0:
            problems.append(f'{where}: bbox {bbox} not positive')
        if x < -_COORD_TOL or y < -_COORD_TOL or x + w > width + _COORD_TOL or y + h > height + _COORD_TOL:
            problems.append(f'{where}: bbox {bbox} falls outside the image {width}x{height}')
        xs, ys = poly[0::2], poly[1::2]
        drift = max(abs(min(xs) - x), abs(min(ys) - y), abs(max(xs) - x - w), abs(max(ys) - y - h))
        if drift > _COORD_TOL:
            problems.append(f'{where}: bbox does not match the polygon (off by {drift:.2f}px)')
    _fail_on(problems, GeometryError)


def _check_files(root: Path, images: list[dict]) -> None:
    from PIL import Image

    problems: list[str] = []

    for i in images:
        path = root / i['file_name']
        expected = (i['width'], i['height'])
        try:
            with Image.open(path) as im:
                if im.size != expected:
                    problems.append(
                        f'{i["file_name"]}: is {im.size}, annotated {expected}')
        except FileNotFoundError:
            problems.append(f'{i["file_name"]}: does not exist')
        except OSError as e:
            problems.append(f'{i["file_name"]}: unreadable ({e})')
    _fail_on(problems, ImageFileError)


@dataclass(frozen=True)
class Spot:
    id: int
    category_id: int  # as in the JSON: 1 empty, 2 occupied
    label: str
    bbox: tuple[float, float, float, float]  # x, y, width, height
    polygon: tuple[tuple[float, float], ...]
    area: float
    truncated: bool
    spot_type: str  # normal or cross

    @property
    def bbox_xyxy(self) -> tuple[float, float, float, float]:
        x, y, w, h = self.bbox
        return (x, y, x + w, y + h)

    def crop(self, image: Image.Image) -> Image.Image:
        x, y, w, h = self.bbox
        left, top = math.floor(x), math.floor(y)
        right = min(max(math.ceil(x + w), left + 1), image.width)
        bottom = min(max(math.ceil(y + h), top + 1), image.height)
        return image.crop((left, top, right, bottom))


@dataclass(frozen=True)
class Photo:
    id: int
    path: Path
    width: int
    height: int
    dataset: str
    parking: str  # parkXXX (one parking) or mixXXX (several parkings)
    original_subset: str | None  # PKLot parking or CNRPark-EXT camera name, if any
    camera: int | None
    split: str  # train, validation or test
    environment: str  # outdoor or indoor
    climate: str | None
    time_of_day: str | None
    date: str | None
    hour: int | None
    conditions: tuple[str, ...]
    original_file: str  # file name in the source dataset
    # x, y, w, h cut from the original; None if uncropped
    crop: tuple[int, int, int, int] | None
    spots: tuple[Spot, ...]

    def median_spot_size(self, rescale: tuple[int, int] | None = None) -> float:
        """Median of sqrt(width * height) of the spots, in pixels; 0.0 without spots. With
        `rescale = (min_size, max_size)` it is measured in the photo resized as torchvision does
        (shorter side to min_size unless the longer side would pass max_size)."""
        scale = 1.0 if rescale is None else min(rescale[0] / min(self.width, self.height),
                                                 rescale[1] / max(self.width, self.height))
        return scale * statistics.median(math.sqrt(s.bbox[2] * s.bbox[3]) for s in self.spots) if self.spots else 0.0

    @property
    def occupancy(self) -> float | None:
        """Fraction of the spots that are occupied; None without spots."""
        return len(self.occupied_spots) / len(self.spots) if self.spots else None

    @property
    def has_cross(self) -> bool:
        return any(s.spot_type == 'cross' for s in self.spots)

    @property
    def empty_spots(self) -> tuple[Spot, ...]:
        return tuple(s for s in self.spots if s.label == 'empty')

    @property
    def occupied_spots(self) -> tuple[Spot, ...]:
        return tuple(s for s in self.spots if s.label == 'occupied')

    def image(self) -> Image.Image:
        from PIL import Image

        with Image.open(self.path) as im:
            return im.convert('RGB')

    def draw(self) -> Image.Image:
        """Image with the spots drawn: green empty, orange occupied."""
        from PIL import ImageDraw

        img = self.image()
        pen = ImageDraw.Draw(img)
        for s in self.spots:
            pen.polygon(s.polygon, outline='limegreen' if s.label ==
                        'empty' else 'orange')
        return img


class MetaPKLotMini:
    """Loads `annotations.json` and validates it in stages (SchemaError, IntegrityError,
    GeometryError, ImageFileError). `check_files=False` skips opening the ~4 600 images."""

    def __init__(self, root: str | Path, *, check_files: bool = True):
        self.root = Path(root)
        ann_path = self.root / 'annotations.json'
        if not ann_path.is_file():
            raise AnnotationsNotFoundError([f'{ann_path} does not exist'])

        try:
            with open(ann_path, encoding='utf-8') as f:
                coco = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise SchemaError([f'{ann_path} is not valid JSON: {e}']) from e

        _check_schema(coco, self.root / 'annotations.schema.json')
        _check_integrity(coco)
        _check_geometry(coco)
        if check_files:
            _check_files(self.root, coco['images'])

        names = {table: {row['id']: row['name'] for row in coco[table]} for table in _LOOKUPS}
        labels, spot_types = names['categories'], names['spot_types']
        environments, climates, times = names['environments'], names['climates'], names['times_of_day']
        conditions, datasets = names['conditions'], names['datasets']
        subsets = {s['id']: s for s in coco['subsets']}

        spots: dict[int, list[Spot]] = {}
        for a in coco['annotations']:
            seg = a['segmentation'][0]
            spots.setdefault(a['image_id'], []).append(Spot(
                id=a['id'],
                category_id=a['category_id'],
                label=labels[a['category_id']],
                bbox=tuple(a['bbox']),
                polygon=tuple(zip(seg[0::2], seg[1::2])),
                area=a['area'],
                truncated=bool(a['truncated']),
                spot_type=spot_types[a['spot_type_id']],
            ))

        self.datasets = tuple(datasets.values())
        self.parkings = tuple(dict.fromkeys(s['parking'] for s in subsets.values()))
        self.original_subsets = tuple(dict.fromkeys(s['original'] for s in subsets.values() if s['original']))
        self.environments = tuple(environments.values())
        self.splits = SPLITS
        self.climates = tuple(climates.values())
        self.times_of_day = tuple(times.values())
        self.conditions = tuple(conditions.values())
        photos = []
        for i in coco['images']:
            subset = subsets[i['subset_id']]
            photos.append(Photo(
                id=i['id'],
                path=self.root / i['file_name'],
                width=i['width'],
                height=i['height'],
                dataset=datasets[subset['dataset_id']],
                parking=subset['parking'],
                original_subset=subset['original'],
                camera=subset['camera'],
                split=i['split'],
                environment=environments[i['environment_id']],
                climate=climates.get(i['climate_id']),
                time_of_day=times.get(i['time_of_day_id']),
                date=i['date'],
                hour=i['hour'],
                conditions=tuple(conditions[c] for c in i['condition_ids']),
                original_file=i['original']['file_name'],
                crop=tuple(i['original']['crop']) if i['original']['crop'] else None,
                spots=tuple(spots.get(i['id'], ())),
            ))
        self._photos = tuple(photos)
        self._by_id = {p.id: p for p in self._photos}

    def __len__(self) -> int:
        return len(self._photos)

    def __iter__(self):
        return iter(self._photos)

    def __repr__(self) -> str:
        return f'MetaPKLotMini(root={str(self.root)!r}, photos={len(self._photos)})'

    def photo(self, image_id: int) -> Photo:
        """By COCO image id (they start at 1). Raises KeyError if there is none."""
        return self._by_id[image_id]

    def photos(
        self,
        *,
        dataset: str | None = None,
        parking: str | None = None,
        kind: str | None = None,
        original_subset: str | None = None,
        camera: int | None = None,
        split: str | None = None,
        environment: str | None = None,
        climate: str | None = None,
        time_of_day: str | None = None,
        date: str | None = None,
        condition: str | None = None,
        min_spots: int | None = None,
        max_spots: int | None = None,
        hours: tuple[int, int] | None = None,
        occupancy: tuple[float, float] | None = None,
        with_cross: bool | None = None,
        max_spot_size: float | None = None,
        rescale: tuple[int, int] | None = None,
    ) -> list[Photo]:
        """Filters by equality; `None` means no filter. `condition` requires the photo to have it.
        `kind` is 'park' (every parkXXX) or 'mix' (every mixXXX). `min_spots` / `max_spots` bound the
        number of spots. `hours = (from, to)` keeps photos taken in that hour range, both included
        (photos without hour are dropped). `occupancy = (low, high)` bounds the fraction of occupied
        spots (photos without spots are dropped). `with_cross` True keeps photos that have a cross spot,
        False those that have none. `max_spot_size` keeps photos whose `median_spot_size(rescale)` is at
        most that value (photos without spots are dropped). `rescale` goes with it. An unknown dataset, parking, kind, original subset, split, environment, climate,
        time of day or condition raises UnknownNameError; `camera` and `date` are open values and just
        match nothing."""
        if rescale is not None and max_spot_size is None:
            raise ValueError('rescale only applies together with max_spot_size')
        bad = [
            f'{value!r} is not in {valid}'
            for value, valid in (
                (dataset, self.datasets),
                (parking, self.parkings),
                (kind, _KINDS),
                (original_subset, self.original_subsets),
                (split, self.splits),
                (environment, self.environments),
                (climate, self.climates),
                (time_of_day, self.times_of_day),
                (condition, self.conditions),
            )
            if value is not None and value not in valid
        ]
        if bad:
            raise UnknownNameError('; '.join(bad))

        wanted = {
            'dataset': dataset, 'parking': parking, 'original_subset': original_subset, 'camera': camera,
            'split': split, 'environment': environment, 'climate': climate, 'time_of_day': time_of_day, 'date': date,
        }
        wanted = {k: v for k, v in wanted.items() if v is not None}
        return [
            p for p in self._photos
            if all(getattr(p, k) == v for k, v in wanted.items())
            and (kind is None or p.parking.startswith(kind))
            and (condition is None or condition in p.conditions)
            and (min_spots is None or len(p.spots) >= min_spots)
            and (max_spots is None or len(p.spots) <= max_spots)
            and (hours is None or (p.hour is not None and hours[0] <= p.hour <= hours[1]))
            and (occupancy is None or (p.spots and occupancy[0] <= p.occupancy <= occupancy[1]))
            and (with_cross is None or p.has_cross == with_cross)
            and (max_spot_size is None or (p.spots and p.median_spot_size(rescale) <= max_spot_size))
        ]

