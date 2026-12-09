"""Global comparison of all models on the test set. Run it with `uv run global-metrics [annotations.json]`.

Reads results/{pretrained_models,fine_tuning}/*/prediction_test_*.csv and the ground truth, and writes to results/global/:
  test_metrics.csv            mAP@0.5, mAP@0.5:0.95, accuracy, recall, F1 per model and test set
  ranking_test.png            ranking by mAP@0.5 and F1
  heatmap_test.png            all metrics per model
  pretrained_vs_finetuning.png  best fine-tuning vs pretrained per family
  comparison_graph.png        NxN graph of statistical differences (Friedman test, then Wilcoxon/Holm per pair)

Metrics follow ModelEvaluator (notebooks/PIC_Proyecto.template.ipynb): detections with score >= SCORE_THR,
a spot is detected when the best IoU >= IOU_THR, accuracy/recall/F1 per spot, mAP with pycocotools over all detections.
Older runs numbered the same 293 test photos from another offset (OLD_ID_OFFSET); their ids are shifted.
"""
import argparse
import ast
import contextlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/global'
DEFAULT_ANNOTATIONS = ROOT / 'data/Meta-PKLot-mini/annotations.json'
GROUPS = ('pretrained_models', 'fine_tuning')
FAMILIES = ('FasterRCNN', 'RetinaNet', 'RTDETR', 'YOLO11m', 'YOLO26m')
CATEGORIES = {1: 'empty', 2: 'occupied'}
MISSED = 'no_detectada'
IOU_THR = 0.6
SCORE_THR = 0.5
ALPHA = 0.05
OLD_ID_OFFSET = 910
COLORS = {'pretrained': '#1f77b4', 'fine_tuning': '#ff7f0e'}
# Compared: the 3 generic pretrained detectors plus the direct 2-class (empty / occupied) detectors.
# YOLO11m pretrained is a parking-spot model; the 1-class models need a second stage to classify; the Seg one is segmentation.
EXCLUDED = {'pretrained_models/YOLO11m', 'fine_tuning/FasterRCNN_LPN_1C', 'fine_tuning/FasterRCNN_LPN_1C_CLS',
            'fine_tuning/YOLO26mSeg_1CLASE_ResNet50_(G)', 'fine_tuning/YOLO26mSeg_1CLASE_960_S99_ResNet50'}


class TestSetMismatch(ValueError):
    """The predictions do not belong to the ground-truth test split."""


@dataclass
class GroundTruth:
    spots: dict[int, list[dict]]
    sizes: dict[int, tuple[int, int]]
    test_sets: dict[str, list[int]]


@dataclass
class Model:
    name: str
    group: str
    family: str
    csv: Path


def load_ground_truth(path: Path) -> GroundTruth:
    gt = json.loads(path.read_text())
    cross = next(t['id'] for t in gt['spot_types'] if t['name'] == 'cross')
    with_cross = {a['image_id'] for a in gt['annotations'] if a['spot_type_id'] == cross}
    test = [im['id'] for im in gt['images'] if im['split'] == 'test']
    spots = {i: [] for i in test}
    for a in gt['annotations']:
        if a['image_id'] in spots:
            spots[a['image_id']].append(a)
    return GroundTruth(spots, {im['id']: (im['width'], im['height']) for im in gt['images'] if im['id'] in spots},
                       {'test': test, 'test_without_cross': [i for i in test if i not in with_cross]})


def discover_models() -> list[Model]:
    models = []
    for group in GROUPS:
        for folder in sorted(p for p in (ROOT / 'results' / group).iterdir() if p.is_dir()):
            csvs = [c for c in folder.glob('prediction_test_*.csv') if 'without_cross' not in c.name]
            family = next((f for f in FAMILIES if folder.name.startswith(f)), None)
            if len(csvs) == 1 and family is not None and f'{group}/{folder.name}' not in EXCLUDED:
                models.append(Model(folder.name, group, family, csvs[0]))
    return models


def load_predictions(model: Model, test_ids: set[int]) -> pd.DataFrame:
    """Predictions with the ids of the current test split and the box as four columns x, y, w, h."""
    table = pd.read_csv(model.csv)
    if not set(table['image_id']) <= test_ids:
        table['image_id'] -= OLD_ID_OFFSET
    if not set(table['image_id']) <= test_ids:
        raise TestSetMismatch(f'{model.name}: image_ids do not match the test split')
    boxes = pd.DataFrame([ast.literal_eval(b) for b in table['bbox']], columns=['x', 'y', 'w', 'h'])
    return pd.concat([table[['image_id', 'category_id', 'score']], boxes], axis=1)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between XYWH boxes: a (N, 4) against b (M, 4) -> (N, M)."""
    iw = np.minimum((a[:, 0] + a[:, 2])[:, None], (b[:, 0] + b[:, 2])[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None])
    ih = np.minimum((a[:, 1] + a[:, 3])[:, None], (b[:, 1] + b[:, 3])[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    return inter / np.maximum((a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter, 1e-9)


def spot_table(gt: GroundTruth, preds: pd.DataFrame) -> pd.DataFrame:
    """One row per real spot: image, real class, predicted class (or MISSED)."""
    kept = preds[preds['score'] >= SCORE_THR]
    by_image = {i: g for i, g in kept.groupby('image_id')}
    rows = []
    for image_id, spots in gt.spots.items():
        real = np.array([s['category_id'] for s in spots])
        predicted = np.full(len(spots), MISSED, dtype=object)
        dets = by_image.get(image_id)
        if dets is not None and len(spots) > 0:
            iou = iou_matrix(np.array([s['bbox'] for s in spots], float), dets[['x', 'y', 'w', 'h']].to_numpy(float))
            best = iou.argmax(axis=1)
            found = iou[np.arange(len(spots)), best] >= IOU_THR
            predicted[found] = [CATEGORIES[c] for c in dets['category_id'].to_numpy()[best[found]]]
        rows.append(pd.DataFrame({'image_id': image_id, 'real': [CATEGORIES[c] for c in real], 'prediction': predicted}))
    return pd.concat(rows, ignore_index=True)


def classification_scores(table: pd.DataFrame) -> tuple[float, float, float]:
    """Accuracy, macro recall and macro F1 over the classes; MISSED counts as a miss."""
    recalls, f1s = [], []
    for c in CATEGORIES.values():
        tp = ((table['real'] == c) & (table['prediction'] == c)).sum()
        recall = tp / max((table['real'] == c).sum(), 1)
        precision = tp / max((table['prediction'] == c).sum(), 1)
        recalls.append(recall)
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float((table['real'] == table['prediction']).mean()), float(np.mean(recalls)), float(np.mean(f1s))


def mean_ap(gt: GroundTruth, image_ids: list[int], preds: pd.DataFrame, iou_thrs: np.ndarray) -> float:
    """Mean AP over the classes and the given IoU thresholds (pycocotools)."""
    dets = preds[preds['image_id'].isin(image_ids)]
    gt_dict = {
        'images': [{'id': i, 'width': gt.sizes[i][0], 'height': gt.sizes[i][1]} for i in image_ids],
        'annotations': [{'id': s['id'], 'image_id': i, 'category_id': s['category_id'], 'bbox': s['bbox'],
                         'area': s['bbox'][2] * s['bbox'][3], 'iscrowd': 0} for i in image_ids for s in gt.spots[i]],
        'categories': [{'id': k, 'name': v} for k, v in CATEGORIES.items()],
    }
    result = 0.0
    if len(dets) > 0:
        coco_dets = [{'image_id': int(r.image_id), 'category_id': int(r.category_id), 'bbox': [r.x, r.y, r.w, r.h],
                      'score': float(r.score)} for r in dets.itertuples()]
        with contextlib.redirect_stdout(io.StringIO()):
            truth = COCO()
            truth.dataset = gt_dict
            truth.createIndex()
            ev = COCOeval(truth, truth.loadRes(coco_dets), 'bbox')
            ev.params.imgIds = list(image_ids)
            ev.params.iouThrs = iou_thrs
            ev.params.maxDets = [1, 10, 300]
            ev.evaluate()
            ev.accumulate()
        precision = ev.eval['precision'][:, :, :, 0, -1]
        precision = precision[precision > -1]
        result = float(precision.mean()) if precision.size else 0.0
    return result


def evaluate_model(m: Model, gt: GroundTruth) -> tuple[list[dict], pd.Series]:
    """Metrics rows (one per test set) and per-image accuracy of one model."""
    rows = []
    preds = load_predictions(m, set(gt.test_sets['test']))
    table = spot_table(gt, preds)
    per_image = table.groupby('image_id').apply(lambda t: (t['real'] == t['prediction']).mean(), include_groups=False)
    for name, ids in gt.test_sets.items():
        acc, recall, f1 = classification_scores(table[table['image_id'].isin(ids)])
        rows.append({'model': m.name, 'group': 'pretrained' if m.group == 'pretrained_models' else 'fine_tuning',
                     'family': m.family, 'test_set': name,
                     'map50': mean_ap(gt, ids, preds, np.array([0.5])),
                     'map50_95': mean_ap(gt, ids, preds, np.linspace(0.5, 0.95, 10)),
                     'accuracy': acc, 'recall': recall, 'f1': f1})
    return rows, per_image


def evaluate(models: list[Model], gt: GroundTruth) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics table (long format) and per-image accuracy (images x models) on the full test set.
    One process per model: pycocotools is single-threaded and the models are independent."""
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(evaluate_model, models, [gt] * len(models)))
    rows = [row for model_rows, _ in results for row in model_rows]
    return pd.DataFrame(rows), pd.DataFrame({m.name: series for m, (_, series) in zip(models, results)})


def plot_ranking(metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(22, 0.55 * len(metrics) + 1.5), layout='constrained')
    for ax, col, title in zip(axes, ['map50', 'f1'], ['mAP@0.5', 'F1']):
        s = metrics.sort_values(col)
        bars = ax.barh(s['model'], s[col], color=[COLORS[g] for g in s['group']])
        ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_title(title)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()],
                   labels=['Preentrenado', 'Fine-tuning'], loc='lower right')
    fig.suptitle('Ranking de modelos en test (más alto = mejor)', fontsize=15)
    fig.savefig(OUT / 'ranking_test.png', dpi=150)
    plt.close(fig)


def plot_heatmap(metrics: pd.DataFrame) -> None:
    columns = ['map50', 'map50_95', 'accuracy', 'recall', 'f1']
    s = metrics.sort_values('map50', ascending=False).set_index('model')[columns]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(s) + 1.5))
    image = ax.imshow(s.values, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    for i in range(s.shape[0]):
        for j in range(s.shape[1]):
            ax.text(j, i, f'{s.iat[i, j]:.2f}', ha='center', va='center', fontsize=9)
    ax.set_xticks(range(len(columns)), ['mAP@0.5', 'mAP@0.5:0.95', 'Accuracy', 'Recall', 'F1'])
    ax.set_yticks(range(len(s)), s.index)
    fig.colorbar(image, ax=ax, shrink=0.6)
    ax.set_title('Todas las métricas en test')
    fig.savefig(OUT / 'heatmap_test.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_pretrained_vs_finetuning(metrics: pd.DataFrame) -> None:
    width = 0.35
    fig, ax = plt.subplots(figsize=(11, 6))
    for k, (group, label) in enumerate([('pretrained', 'Preentrenado'), ('fine_tuning', 'Mejor fine-tuning')]):
        best = [metrics[(metrics['family'] == f) & (metrics['group'] == group)].sort_values('map50').tail(1) for f in FAMILIES]
        bars = ax.bar(np.arange(len(FAMILIES)) + (k - 0.5) * width, [b['map50'].iloc[0] if len(b) else 0 for b in best],
                      width, label=label, color=COLORS[group])
        for bar, b in zip(bars, best):
            if len(b) > 0:
                ax.annotate(f"{b['map50'].iloc[0]:.3f}\n{b['model'].iloc[0]}", (bar.get_x() + width / 2, bar.get_height()),
                            ha='center', va='bottom', fontsize=7, xytext=(0, 2), textcoords='offset points')
    ax.set_xticks(range(len(FAMILIES)), FAMILIES)
    ax.set_ylabel('mAP@0.5 (test)')
    ax.set_ylim(0, 0.6)
    ax.legend()
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('Preentrenado vs mejor fine-tuning por familia')
    fig.savefig(OUT / 'pretrained_vs_finetuning.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    order = np.argsort(p)
    adjusted = np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.maximum.accumulate(adjusted)
    return out


def plot_graph(scores: pd.DataFrame) -> None:
    """Models on a circle (best rank first); an edge joins two models with no significant difference."""
    avg_rank = pd.Series(np.apply_along_axis(lambda r: rankdata(-r), 1, scores.values).mean(axis=0),
                         index=scores.columns).sort_values()
    names = list(avg_rank.index)
    n = len(names)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    # Friedman needs 3+ models; nan (every model tied on every image) also means no difference
    friedman_p = friedmanchisquare(*[scores[name] for name in names]).pvalue if n >= 3 else 1.0
    raw = np.array([1.0 if not friedman_p < ALPHA or np.all(scores[names[i]] == scores[names[j]])
                    else wilcoxon(scores[names[i]], scores[names[j]]).pvalue for i, j in pairs])
    angle = np.pi / 2 - 2 * np.pi * (np.arange(n) + 0.5) / n
    xy = np.c_[np.cos(angle), np.sin(angle)]
    quality = 1 - np.arange(n) / max(n - 1, 1)
    t = np.linspace(0, 1, 40)[:, None]
    fig, ax = plt.subplots(figsize=(14, 11))
    for (i, j), p in zip(pairs, holm(raw)):
        if p >= ALPHA:
            curve = (1 - t) ** 2 * xy[i] + t ** 2 * xy[j] + 2 * t * (1 - t) * 0.15 * (xy[i] + xy[j])
            ax.plot(*curve.T, color='#4a4a4a', alpha=0.4, lw=1.5, zorder=1, solid_capstyle='round')
    nodes = ax.scatter(xy[:, 0], xy[:, 1], s=130 + 800 * quality, c=avg_rank.values, cmap='coolwarm_r',
                       edgecolor='white', linewidth=1.5, zorder=2)
    fig.colorbar(nodes, ax=ax, shrink=0.55, pad=0.01, label='Rank medio (menor = mejor)').ax.invert_yaxis()
    for i, name in enumerate(names):
        stagger = 0.3 * (i % 2) * (xy[i, 1] < -0.8)
        ax.annotate(f'{name} ({avg_rank.iloc[i]:.2f})', (1.1 + stagger) * xy[i],
                    ha='left' if xy[i, 0] > 0 else 'right', va='center', fontsize=8.5)
    ax.set_xlim(-2.1, 2.9)
    ax.set_ylim(-1.6, 1.35)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(f'Grafo NxN de diferencias entre modelos · {len(scores)} imágenes de test\n'
                 f'Friedman {'p<0.001' if friedman_p < 0.001 else f'p={friedman_p:.3f}'}\n'
                 f'arista = sin diferencias significativas (Wilcoxon + Holm, α={ALPHA}) · '
                 'tamaño y color (más cálido) = mejor rank medio', fontsize=11)
    fig.savefig(OUT / 'comparison_graph.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description='Global metrics and comparison plots of all models.')
    parser.add_argument('annotations', nargs='?', type=Path, default=DEFAULT_ANNOTATIONS, help='annotations.json of the dataset')
    gt = load_ground_truth(parser.parse_args().annotations)
    models = discover_models()
    metrics, per_image = evaluate(models, gt)
    metrics.to_csv(OUT / 'test_metrics.csv', index=False, float_format='%.3f')
    on_test = metrics[metrics['test_set'] == 'test']
    plot_ranking(on_test)
    plot_heatmap(on_test)
    plot_pretrained_vs_finetuning(on_test)
    plot_graph(per_image)
    print(f'{len(models)} models, {len(per_image)} test images -> {OUT}')


if __name__ == '__main__':
    main()
