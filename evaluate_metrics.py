import os
import argparse
import csv
from typing import List, Optional, Dict, Any, Tuple

import numpy as np
import cv2

# Optional dependency for nice metrics; fallback implemented if missing
try:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

from full_pipeline import process_image_file

CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]


def _binarize(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    return (arr > 0).astype(np.uint8)


def _resize_mask(mask: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    return cv2.resize(mask.astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST)


def compute_binary_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    accuracy = (tp + tn) / max(1, len(y_true))
    precision = tp / max(1, (tp + fp))
    recall = tp / max(1, (tp + fn))
    f1 = (2 * precision * recall) / max(1e-9, (precision + recall))

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def compute_multiclass_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    # Restrict labels to known classes; others become "Unknown"
    norm = lambda x: x if x in CLASSES else "Unknown"
    y_true_n = [norm(x) for x in y_true]
    y_pred_n = [norm(x) for x in y_pred]

    labels = sorted(list(set(y_true_n) | set(y_pred_n)))

    if SKLEARN_AVAILABLE:
        acc = float(accuracy_score(y_true_n, y_pred_n))
        p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(y_true_n, y_pred_n, average='macro', zero_division=0)
        p_weighted, r_weighted, f_weighted, _ = precision_recall_fscore_support(y_true_n, y_pred_n, average='weighted', zero_division=0)
        report = classification_report(y_true_n, y_pred_n, zero_division=0)
        return {
            "accuracy": acc,
            "precision_macro": float(p_macro), "recall_macro": float(r_macro), "f1_macro": float(f_macro),
            "precision_weighted": float(p_weighted), "recall_weighted": float(r_weighted), "f1_weighted": float(f_weighted),
            "labels": labels, "report": report,
        }
    else:
        # Simple macro-averaged precision/recall/f1
        labels = sorted(labels)
        per_label = {}
        for lbl in labels:
            tp = sum((yt == lbl and yp == lbl) for yt, yp in zip(y_true_n, y_pred_n))
            fp = sum((yt != lbl and yp == lbl) for yt, yp in zip(y_true_n, y_pred_n))
            fn = sum((yt == lbl and yp != lbl) for yt, yp in zip(y_true_n, y_pred_n))
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = (2 * prec * rec) / max(1e-9, (prec + rec))
            per_label[lbl] = {"precision": prec, "recall": rec, "f1": f1}
        acc = sum(yt == yp for yt, yp in zip(y_true_n, y_pred_n)) / max(1, len(y_true_n))
        p_macro = np.mean([v["precision"] for v in per_label.values()])
        r_macro = np.mean([v["recall"] for v in per_label.values()])
        f_macro = np.mean([v["f1"] for v in per_label.values()])
        return {
            "accuracy": float(acc), "precision_macro": float(p_macro), "recall_macro": float(r_macro), "f1_macro": float(f_macro),
            "per_label": per_label, "labels": labels,
        }


def compute_segmentation_metrics(gt_mask: np.ndarray, pred_mask: np.ndarray) -> Dict[str, float]:
    gt = _binarize(gt_mask)
    pr = _binarize(pred_mask)

    # Align shapes
    if gt.shape != pr.shape:
        pr = _resize_mask(pr, (gt.shape[1], gt.shape[0]))

    tp = int(((gt == 1) & (pr == 1)).sum())
    fp = int(((gt == 0) & (pr == 1)).sum())
    fn = int(((gt == 1) & (pr == 0)).sum())
    tn = int(((gt == 0) & (pr == 0)).sum())

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall) / max(1e-9, (precision + recall))
    iou = tp / max(1, tp + fp + fn)
    dice = (2 * tp) / max(1, (2 * tp + fp + fn))
    accuracy = (tp + tn) / max(1, (tp + tn + fp + fn))

    return {
        "accuracy": float(accuracy), "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "iou": float(iou), "dice": float(dice), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def load_csv(csv_path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    return rows


def evaluate(csv_path: str, tasks: List[str]) -> Dict[str, Any]:
    rows = load_csv(csv_path)

    det_true, det_pred = [], []
    cls_true, cls_pred = [], []

    seg_metrics_list: List[Dict[str, float]] = []

    for r in rows:
        img_path = r.get('image_path') or r.get('path') or r.get('image')
        if not img_path:
            continue
        if not os.path.isabs(img_path):
            img_path = os.path.join(os.path.dirname(csv_path), img_path)

        gt_tumor_present = r.get('tumor_present')  # '0' or '1'
        gt_tumor_type = r.get('tumor_type')  # in CLASSES or 'No Tumor'
        gt_mask_path = r.get('mask_path')

        result = process_image_file(img_path, show_plots=False)
        if result is None:
            continue

        # Detection
        if 'detection' in tasks and gt_tumor_present is not None:
            y_true = int(gt_tumor_present)
            y_pred = 1 if bool(result.get('detected')) else 0
            det_true.append(y_true)
            det_pred.append(y_pred)

        # Classification
        if 'classification' in tasks and gt_tumor_type is not None:
            cls_true.append(gt_tumor_type)
            cls_pred.append(str(result.get('class', 'Unknown')))

        # Segmentation
        if 'segmentation' in tasks and gt_mask_path:
            if not os.path.isabs(gt_mask_path):
                gt_mask_path = os.path.join(os.path.dirname(csv_path), gt_mask_path)
            if os.path.exists(gt_mask_path) and result.get('segmented') and ('mask_display' in result):
                gt_mask = cv2.imread(gt_mask_path, cv2.IMREAD_GRAYSCALE)
                if gt_mask is None:
                    continue
                pred_mask = result['mask_display']
                m = compute_segmentation_metrics(gt_mask, pred_mask)
                seg_metrics_list.append(m)

    metrics: Dict[str, Any] = {}

    if det_true:
        metrics['detection'] = compute_binary_metrics(det_true, det_pred)

    if cls_true:
        metrics['classification'] = compute_multiclass_metrics(cls_true, cls_pred)

    if seg_metrics_list:
        # Aggregate pixel metrics
        keys = seg_metrics_list[0].keys()
        agg = {k: float(np.mean([m[k] for m in seg_metrics_list])) for k in keys}
        metrics['segmentation'] = agg

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate model performance on a labeled dataset CSV.")
    parser.add_argument('--csv', required=True, help="Path to CSV with columns: image_path, tumor_present(0/1), tumor_type, mask_path(optional)")
    parser.add_argument('--tasks', nargs='+', default=['detection', 'classification', 'segmentation'],
                        choices=['detection', 'classification', 'segmentation'],
                        help="Which tasks to evaluate")
    args = parser.parse_args()

    print("\n=== Loading models and evaluating... ===")
    metrics = evaluate(args.csv, args.tasks)

    print("\n=== Results ===")
    for section, vals in metrics.items():
        print(f"\n[{section.upper()}]")
        if isinstance(vals, dict):
            for k, v in vals.items():
                if isinstance(v, float):
                    print(f"{k}: {v:.4f}")
                else:
                    print(f"{k}: {v}")
        else:
            print(vals)

    if not metrics:
        print("No metrics produced. Check your CSV columns/paths and selected tasks.")


if __name__ == '__main__':
    main()
