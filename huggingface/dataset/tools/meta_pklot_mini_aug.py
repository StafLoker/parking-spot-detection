"""Optional data augmentation for Meta-PKLot-mini. Needs numpy and opencv (`opencv-python-headless`).

Works on polygons: every spot is transformed with the photo and the box the model needs comes
out at the end with `to_boxes`. Use it on `train` only.

    from meta_pklot_mini_aug import AUGMENTATION, augment, cutout, mosaic, to_boxes

    photo, polygons, keep = augment(photo, polygons, AUGMENTATION, rng)   # rng: np.random.Generator
    classes = classes[keep]
    photo, keep = cutout(photo, polygons, AUGMENTATION, rng)              # after augment
    polygons, classes = [polygons[i] for i in keep], classes[keep]
    boxes = to_boxes(polygons, photo.shape[1::-1])                        # xyxy, what the model gets

`mosaic` is drawn outside: `if rng.random() < cfg['mosaic']: photo, polygons, classes = mosaic(four, rng, cfg['mosaic_min_visible'])`,
and its result goes through `augment` like any photo.
"""
from __future__ import annotations

import cv2
import numpy as np

__all__ = ['AUGMENTATION', 'sample_params', 'apply_params', 'augment', 'cutout', 'mosaic', 'to_boxes']

AUGMENTATION = {
    'degrees': 20.0,        # rotation: always, uniform angle in [-20, 20] degrees
    'fliplr': 0.5,          # horizontal flip: with this probability
    'blur': 2.0,            # gaussian blur: always, uniform sigma in [0, 2] px
    'perspective': 0.0005,  # perspective: always, uniform coefficient in [-0.0005, 0.0005] (useful range 0-0.001)
    'shear': 10.0,          # shear: always, uniform angle in [-10, 10] degrees
    'hsv_v': 0.6,           # brightness: always, uniform factor in [0.4, 1.6]
    'mosaic': 0.3,          # mosaic: with this probability the example is a crop of 4 photos pasted 2x2
    'mosaic_min_visible': 0.55,   # mosaic: a box cut by the crop stays if at least this fraction of its area is left
    'cutout': 0.55,         # cutout: probability of erasing each spot (painted gray, its label removed)
    'cutout_scale': 1.10,   # cutout: size of the hole relative to the spot polygon
    'cutout_min_spots': 10, # cutout: only on photos with at least this many spots (fewer would be left almost empty)
}

def sample_params(cfg, rng):
    """Draws the concrete value of every technique. It is the only place that uses random numbers."""
    return {
        'angle': rng.uniform(-cfg['degrees'], cfg['degrees']),
        'persp': tuple(rng.uniform(-cfg['perspective'], cfg['perspective'], 2)),
        'shear': tuple(rng.uniform(-cfg['shear'], cfg['shear'], 2)),
        'flip': bool(rng.random() < cfg['fliplr']),
        'brightness': max(0.0, 1 + rng.uniform(-cfg['hsv_v'], cfg['hsv_v'])),
        'blur': rng.uniform(0, cfg['blur']),
    }


def to_boxes(polygons, size=None):
    """xyxy rectangle that contains each polygon (list of (k, 2) arrays) -> (N, 4).
    With size = (width, height) it is clipped to the photo: this is the box the model gets."""
    boxes = np.array([[*poly.min(0), *poly.max(0)] for poly in polygons], float).reshape(-1, 4)
    return boxes if size is None else np.clip(boxes, 0, [*size, *size])


def apply_params(img, polygons, p, imgsz=1280):
    """BGR photo (as `cv2.imread` returns it) + spot polygons (list of (k, 2) arrays) + drawn values
    -> (photo, polygons, indices of the spots that survive).
    Order: geometry (rotation, shear, perspective, flip), blur and colour.
    Every polygon is transformed with the photo; the training box comes out last with `to_boxes`.
    A spot that ends almost outside the photo is dropped: less than 10 % of its rectangle or less than 2 px is visible."""
    h, w = img.shape[:2]

    # Perspective is measured in pixels of the network input image (imgsz = 1280, as in the fine-tuning)
    to_center, persp, rot, shear, back = (np.eye(3) for _ in range(5))
    to_center[:2, 2] = -w / 2, -h / 2
    persp[2, :2] = np.array(p['persp']) * imgsz / max(h, w)
    rot[:2] = cv2.getRotationMatrix2D((0, 0), p['angle'], 1)
    shear[0, 1], shear[1, 0] = np.tan(np.radians(p['shear']))
    back[:2, 2] = w / 2, h / 2
    M = back @ shear @ rot @ persp @ to_center

    out = cv2.warpPerspective(img, M, (w, h), borderValue=(114, 114, 114))
    moved = []
    for poly in polygons:
        q = np.c_[poly, np.ones(len(poly))] @ M.T
        moved.append(q[:, :2] / q[:, 2:3])

    if p['flip']:
        out = cv2.flip(out, 1)
        moved = [np.c_[w - q[:, 0], q[:, 1]] for q in moved]

    whole, visible = to_boxes(moved), to_boxes(moved, (w, h))
    area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    keep = np.flatnonzero((visible[:, 2] - visible[:, 0] > 2) & (visible[:, 3] - visible[:, 1] > 2)
                          & (area(visible) / np.maximum(area(whole), 1e-9) > 0.1))

    if p['blur'] > 0:
        out = cv2.GaussianBlur(out, (0, 0), p['blur'])
    out = cv2.convertScaleAbs(out, alpha=p['brightness'])
    return out, [moved[i] for i in keep], keep


def augment(img, polygons, cfg, rng):
    return apply_params(img, polygons, sample_params(cfg, rng))


def cutout(img, polygons, cfg, rng):
    """Each spot is erased with probability cfg['cutout']: its polygon, enlarged cfg['cutout_scale'] times around its
    centre, is painted gray and its box and class are removed: for the model that spot does not exist, and the layout
    of the spots changes in every example. The margin keeps any part of the erased spot from staying visible.
    Only applied if the photo has at least cfg['cutout_min_spots'] spots.
    Returns (photo, indices of the spots that are kept), like apply_params: classes[keep]."""
    if len(polygons) < cfg['cutout_min_spots']:
        return img, np.arange(len(polygons))
    out = img.copy()
    hidden = rng.random(len(polygons)) < cfg['cutout']
    for poly in (polygons[i] for i in np.flatnonzero(hidden)):
        center = poly.mean(0)
        cv2.fillPoly(out, [np.round(center + cfg['cutout_scale'] * (poly - center)).astype(np.int32)], (114, 114, 114))
    return out, np.flatnonzero(~hidden)


def mosaic(items, rng, min_visible):
    """4 x (photo, polygons, classes) -> (photo, polygons, classes) of the size of the first photo.
    Pastes the 4 on a 2x2 canvas and cuts a window that always crosses all of them. Each photo is
    scaled to fit its cell keeping its aspect ratio and centred; the rest of the cell stays gray."""
    h, w = items[0][0].shape[:2]
    canvas = np.full((2 * h, 2 * w, 3), 114, np.uint8)
    polygons, classes = [], []
    for k, (img, polys, c) in enumerate(items):
        ih, iw = img.shape[:2]
        scale = min(w / iw, h / ih)
        fit_w, fit_h = min(w, round(iw * scale)), min(h, round(ih * scale))
        ox, oy = (k % 2) * w + (w - fit_w) // 2, (k // 2) * h + (h - fit_h) // 2
        canvas[oy:oy + fit_h, ox:ox + fit_w] = cv2.resize(img, (fit_w, fit_h))
        polygons += [q * [fit_w / iw, fit_h / ih] + [ox, oy] for q in polys]
        classes.append(c)

    x0, y0 = rng.integers(w // 4, 3 * w // 4 + 1), rng.integers(h // 4, 3 * h // 4 + 1)
    polygons, classes = [q - [x0, y0] for q in polygons], np.concatenate(classes)
    whole, visible = to_boxes(polygons), to_boxes(polygons, (w, h))
    area = lambda b: np.maximum(b[:, 2] - b[:, 0], 0) * np.maximum(b[:, 3] - b[:, 1], 0)
    keep = area(visible) >= min_visible * np.maximum(area(whole), 1e-9)
    keep &= (visible[:, 2] - visible[:, 0] > 2) & (visible[:, 3] - visible[:, 1] > 2)
    return canvas[y0:y0 + h, x0:x0 + w], [polygons[i] for i in np.flatnonzero(keep)], classes[keep]
