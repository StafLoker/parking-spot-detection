"""Optional preprocessing for Meta-PKLot-mini. Needs numpy and opencv (`opencv-python-headless`).

Pipeline: gray-world white balance, CLAHE and gamma on the luminance, Canny edges, soft
dilation and the edges drawn over the photo. Colour and size stay the same, so the
annotations are still valid on the result.

    from meta_pklot_mini_prep import PREPROCESSING, preprocess, preprocess_dataset

    preprocess_dataset('Meta-PKLot-mini', 'Meta-PKLot-mini-prep')      # every photo, once
    preprocess(cv2.imread('photo.jpg'), {**PREPROCESSING, 'gamma': 1.0})
"""
from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path

import cv2
import numpy as np

__all__ = ['PREPROCESSING', 'preprocess', 'preprocess_dataset']

PREPROCESSING = {
    'white_balance': 0.5,   # strength of the gray-world white balance (0 = off)
    'clahe_clip': 1.4,
    'clahe_tile': 8,
    'gamma': 1.3,           # > 1 darkens
    'edge_sigma': 1.25,     # Gaussian smoothing before Canny
    'dilation': 0.5,        # strength of the soft dilation of the edges
    'alpha': 0.25,          # weight of the edges drawn over the image
    'jpeg_quality': 95,
}
_MARKER = 'preprocessing.json'


def _gray_world(img: np.ndarray, strength: float) -> np.ndarray:
    means = np.maximum(img.reshape(-1, 3).mean(axis=0), 1e-6)   # a black channel must not divide by zero
    corrected = np.clip(img * (means.mean() / means), 0, 255)
    return ((1 - strength) * img + strength * corrected).astype(np.uint8)


def _on_luminance(img: np.ndarray, fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = fn(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess(img: np.ndarray, cfg: dict = PREPROCESSING) -> np.ndarray:
    """BGR photo (as `cv2.imread` returns it) -> BGR photo of the same size."""
    clahe = cv2.createCLAHE(clipLimit=cfg['clahe_clip'], tileGridSize=(cfg['clahe_tile'], cfg['clahe_tile']))
    gamma_table = (255 * (np.arange(256) / 255) ** cfg['gamma']).astype(np.uint8)

    balanced = _gray_world(img, cfg['white_balance'])
    tone = _on_luminance(_on_luminance(balanced, clahe.apply), partial(cv2.LUT, lut=gamma_table))

    smooth = cv2.GaussianBlur(cv2.cvtColor(tone, cv2.COLOR_BGR2GRAY), (0, 0), cfg['edge_sigma'])
    edges = cv2.Canny(smooth, 50, 150).astype(np.float32) / 255
    soft = (1 - cfg['dilation']) * edges + cfg['dilation'] * cv2.dilate(edges, np.ones((3, 3), np.uint8))

    weight = (cfg['alpha'] * soft)[..., None]
    return ((1 - weight) * tone + weight * 255).astype(np.uint8)


def preprocess_dataset(
    src: str | Path,
    dst: str | Path,
    cfg: dict = PREPROCESSING,
    *,
    progress: Callable[[Iterable], Iterable] = iter,
) -> int:
    """Preprocesses every photo of `src` once and saves it in `dst` with a copy of
    `annotations.json` and `annotations.schema.json`. If `dst` was made with the same `cfg`, photos that are already
    there are kept; with another `cfg` all of them are made again. `progress` wraps the
    list of photos, e.g. `partial(tqdm, desc='Preprocessing')`. Returns the number of photos."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ('annotations.json', 'annotations.schema.json'):
        if (src / name).is_file():
            shutil.copy(src / name, dst / name)

    marker = dst / _MARKER
    up_to_date = marker.is_file() and json.loads(marker.read_text()) == cfg
    marker.unlink(missing_ok=True)   # an interrupted run leaves no marker, so the next one starts over
    names = [im['file_name'] for im in json.loads((src / 'annotations.json').read_text())['images']]

    for name in progress(names):
        out = dst / name
        if up_to_date and out.is_file():
            continue
        photo = cv2.imread(str(src / name))
        if photo is None:
            raise FileNotFoundError(f'Cannot read {src / name}')
        out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out), preprocess(photo, cfg), [cv2.IMWRITE_JPEG_QUALITY, cfg['jpeg_quality']]):
            raise OSError(f'Cannot write {out}')

    marker.write_text(json.dumps(cfg))
    return len(names)
