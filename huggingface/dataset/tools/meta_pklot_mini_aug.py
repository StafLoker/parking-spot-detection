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
    'squash': 0.6,          # vertical squash: always, uniform height factor in [0.6, 1]
    'fisheye': 0.35,        # fisheye (barrel distortion): always, uniform strength k in [0, 0.35]
    'mosaic': 0.3,          # mosaic: with this probability the example is a crop of 4 photos pasted 2x2
    'mosaic_min_visible': 0.55,   # mosaic: a box cut by the crop stays if at least this fraction of its area is left
    'cutout': 0.55,         # cutout: probability of erasing each spot (painted gray, its label removed)
    'cutout_scale': 1.10,   # cutout: size of the hole relative to the spot polygon
    'cutout_min_spots': 10, # cutout: only on photos with at least this many spots (fewer would be left almost empty)
    'cutout_radius': 2.5,   # cutout: two spots are neighbours if their centres are closer than this many spot sizes
    'cutout_keep_neighbors': 2,   # cutout: every spot that stays keeps at least this many visible neighbours
}

def sample_params(cfg, rng):
    """Draws the concrete value of every technique. It is the only place that uses random numbers.
    A cfg without 'squash' or 'fisheye' draws 1 and 0 (no change)."""
    return {
        'angle': rng.uniform(-cfg['degrees'], cfg['degrees']),
        'persp': tuple(rng.uniform(-cfg['perspective'], cfg['perspective'], 2)),
        'shear': tuple(rng.uniform(-cfg['shear'], cfg['shear'], 2)),
        'flip': bool(rng.random() < cfg['fliplr']),
        'brightness': max(0.0, 1 + rng.uniform(-cfg['hsv_v'], cfg['hsv_v'])),
        'blur': rng.uniform(0, cfg['blur']),
        'squash': rng.uniform(cfg.get('squash', 1.0), 1.0),
        'fisheye': rng.uniform(0, cfg.get('fisheye', 0.0)),
    }


def to_boxes(polygons, size=None):
    """xyxy rectangle that contains each polygon (list of (k, 2) arrays) -> (N, 4).
    With size = (width, height) it is clipped to the photo: this is the box the model gets."""
    boxes = np.array([[*poly.min(0), *poly.max(0)] for poly in polygons], float).reshape(-1, 4)
    return boxes if size is None else np.clip(boxes, 0, [*size, *size])


def fisheye(img, polygons, k):
    """Barrel distortion r' = r / (1 + k r^2), r = distance to the centre / half the diagonal (0 <= k <= 1).
    The centre keeps its scale and the corners are pulled in (gray). Every polygon edge is split in 8 so it bends too.
    -> (photo, polygons)."""
    h, w = img.shape[:2]
    centre = np.array([w / 2, h / 2], np.float32)
    half_diagonal = np.hypot(w, h) / 2

    # output pixel -> source pixel: the inverse of r', written without dividing by k
    off = (np.mgrid[0:h, 0:w][::-1].transpose(1, 2, 0).astype(np.float32) - centre) / half_diagonal
    r_out = np.hypot(off[..., 0], off[..., 1])
    disc = 1 - 4 * k * r_out**2
    r_in = 2 * r_out / (1 + np.sqrt(np.maximum(disc, 0)))
    src = (centre + off * (r_in / np.maximum(r_out, 1e-9))[..., None] * half_diagonal).astype(np.float32)
    src[disc < 0] = -1
    out = cv2.remap(img, src, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))

    t = np.linspace(0, 1, 8, endpoint=False)[None, :, None]
    moved = []
    for poly in polygons:
        q = (poly[:, None] * (1 - t) + np.roll(poly, -1, axis=0)[:, None] * t).reshape(-1, 2) - centre
        r = np.maximum(np.hypot(q[:, 0], q[:, 1]) / half_diagonal, 1e-9)
        reach = np.minimum(r, 1 / np.sqrt(max(k, 1e-9)))   # r' stops growing past this: a far vertex must not fold back
        moved.append(centre + q * (reach / (1 + k * reach**2) / r)[:, None])
    return out, moved


def shown(polygons, w, h):
    """Per polygon: more than 10 % of its rectangle and more than 2 px of it lie inside the photo."""
    whole, visible = to_boxes(polygons), to_boxes(polygons, (w, h))
    area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return (visible[:, 2] - visible[:, 0] > 2) & (visible[:, 3] - visible[:, 1] > 2) & (area(visible) / np.maximum(area(whole), 1e-9) > 0.1)


def apply_params(img, polygons, p, imgsz=1280):
    """BGR photo (as `cv2.imread` returns it) + spot polygons (list of (k, 2) arrays) + drawn values
    -> (photo, polygons, indices of the spots that survive).
    Order: squash (height x p['squash'], gray below), rotation, shear, perspective, fisheye (strength p['fisheye']), flip, blur and colour.
    Every polygon is transformed with the photo; the training box comes out last with `to_boxes`.
    A spot that ends almost outside the photo is dropped: less than 10 % of its rectangle or less than 2 px is visible."""
    h, w = img.shape[:2]

    # Perspective is measured in pixels of the network input image (imgsz = 1280, as in the fine-tuning)
    to_center, squash, persp, rot, shear, back = (np.eye(3) for _ in range(6))
    squash[1, 1] = p.get('squash', 1.0)
    to_center[:2, 2] = -w / 2, -h / 2
    persp[2, :2] = np.array(p['persp']) * imgsz / max(h, w)
    rot[:2] = cv2.getRotationMatrix2D((0, 0), p['angle'], 1)
    shear[0, 1], shear[1, 0] = np.tan(np.radians(p['shear']))
    back[:2, 2] = w / 2, h / 2
    M = back @ shear @ rot @ persp @ to_center @ squash

    out = cv2.warpPerspective(img, M, (w, h), borderValue=(114, 114, 114))
    moved = []
    for poly in polygons:
        q = np.c_[poly, np.ones(len(poly))] @ M.T
        moved.append(q[:, :2] / q[:, 2:3])

    seen = shown(moved, w, h)   # before fisheye: it pulls a spot that left the photo back over gray pixels
    if p.get('fisheye', 0.0) > 0:
        out, moved = fisheye(out, moved, p['fisheye'])

    if p['flip']:
        out = cv2.flip(out, 1)
        moved = [np.c_[w - q[:, 0], q[:, 1]] for q in moved]

    keep = np.flatnonzero(seen & shown(moved, w, h))

    if p['blur'] > 0:
        out = cv2.GaussianBlur(out, (0, 0), p['blur'])
    out = cv2.convertScaleAbs(out, alpha=p['brightness'])
    return out, [moved[i] for i in keep], keep


def augment(img, polygons, cfg, rng):
    return apply_params(img, polygons, sample_params(cfg, rng))


def cutout(img, polygons, cfg, rng):
    """Each spot is a candidate to be erased with probability cfg['cutout']: its polygon, enlarged cfg['cutout_scale']
    times around its centre, is painted gray and its box and class are removed. A spot is erased only if every visible
    spot near it keeps at least cfg['cutout_keep_neighbors'] visible neighbours (or all it had, if fewer): rows stay rows,
    with holes. Neighbours: centres closer than cfg['cutout_radius'] times the median spot size (sqrt of the area).
    Without those two keys every candidate is erased. Only applied to photos with at least cfg['cutout_min_spots'] spots.
    Returns (photo, indices of the spots that are kept), like apply_params: classes[keep]."""
    n = len(polygons)
    if n < cfg['cutout_min_spots']:
        return img, np.arange(n)

    centres = np.array([p.mean(0) for p in polygons])
    size = np.median([np.sqrt(cv2.contourArea(p.astype(np.float32))) for p in polygons])
    near = np.linalg.norm(centres[:, None] - centres[None], axis=2) < cfg.get('cutout_radius', 2.5) * size
    np.fill_diagonal(near, False)
    visible_neighbours = near.sum(1)
    need = np.minimum(cfg.get('cutout_keep_neighbors', 0), visible_neighbours)
    hidden = np.zeros(n, bool)

    for i in rng.permutation(n):
        if rng.random() < cfg['cutout']:
            hidden[i] = True
            visible_neighbours[near[i]] -= 1
            if np.any(~hidden[near[i]] & (visible_neighbours[near[i]] < need[near[i]])):
                hidden[i] = False
                visible_neighbours[near[i]] += 1

    out = img.copy()
    for i in np.flatnonzero(hidden):
        cv2.fillPoly(out, [np.round(centres[i] + cfg['cutout_scale'] * (polygons[i] - centres[i])).astype(np.int32)], (114, 114, 114))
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
