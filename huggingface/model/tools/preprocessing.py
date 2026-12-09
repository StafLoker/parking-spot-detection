"""Pipeline: gray-world white balance, CLAHE and gamma on the luminance, Canny edges, soft
dilation and the edges drawn over the photo. Colour and size stay the same, so the
annotations are still valid on the result.

    from preprocessing import PREPROCESSING, preprocess

    preprocess(cv2.imread('photo.jpg'))
    preprocess(cv2.imread('photo.jpg'), {**PREPROCESSING, 'gamma': 1.0})
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

import cv2
import numpy as np

__all__ = ['PREPROCESSING', 'preprocess']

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
