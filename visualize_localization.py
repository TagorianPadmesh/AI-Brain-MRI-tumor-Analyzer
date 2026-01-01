import os
import argparse
import cv2
import numpy as np
from typing import Dict, Tuple, List

from full_pipeline import process_image_file, run_segmentation

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def to_uint8_mask(mask_like) -> np.ndarray:
    m = np.array(mask_like)
    if m.max() <= 1:
        m = (m * 255).astype(np.uint8)
    else:
        m = m.astype(np.uint8)
    return m


def overlay_mask_on_image(img_bgr: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
    img = cv2.resize(img_bgr, (mask_u8.shape[1], mask_u8.shape[0]))
    heat = np.zeros_like(img)
    heat[:, :, 2] = mask_u8
    out = cv2.addWeighted(img, 0.7, heat, 0.3, 0)
    cnts, _ = cv2.findContours((mask_u8 > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 0, 255), 2)
    return out


def dice_coefficient(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = (np.squeeze(y_true) > 0).astype(np.uint8)
    y_pred = (np.squeeze(y_pred) > 0).astype(np.uint8)
    intersection = np.sum(y_true * y_pred)
    denom = np.sum(y_true) + np.sum(y_pred)
    if denom == 0:
        return 1.0 if np.sum(y_true) == 0 and np.sum(y_pred) == 0 else 0.0
    return (2.0 * intersection) / denom


def iou_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = (np.squeeze(y_true) > 0).astype(np.uint8)
    y_pred = (np.squeeze(y_pred) > 0).astype(np.uint8)
    intersection = np.sum(y_true * y_pred)
    union = np.sum(((y_true + y_pred) > 0).astype(np.uint8))
    if union == 0:
        return 1.0 if np.sum(y_true) == 0 and np.sum(y_pred) == 0 else 0.0
    return intersection / union


def precision_recall(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    y_true = (np.squeeze(y_true) > 0).astype(np.uint8)
    y_pred = (np.squeeze(y_pred) > 0).astype(np.uint8)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall


def visualize(image_path: str, output_dir: str, gt_mask_path: str = ""):
    img = cv2.imread(image_path)
    if img is None:
        return

    res: Dict = process_image_file(image_path, show_plots=False)
    pred_overlay = None
    if res and res.get('segmented') and ('mask_display' in res):
        pred_mask = to_uint8_mask(res['mask_display'])
        pred_overlay = overlay_mask_on_image(img, pred_mask)

    # Ground truth overlay if provided
    gt_overlay = None
    if gt_mask_path and os.path.exists(gt_mask_path):
        gt_mask = cv2.imread(gt_mask_path, cv2.IMREAD_GRAYSCALE)
        if gt_mask is not None:
            gt_mask = to_uint8_mask(gt_mask)
            gt_overlay = overlay_mask_on_image(img, gt_mask)

    # If we have both GT and prediction, compute metrics and print
    if gt_overlay is not None and pred_overlay is not None:
        # Align sizes
        gt_shape = gt_mask.shape if gt_mask is not None else None
        pred_mask_bin = (to_uint8_mask(res['mask_display']) > 0).astype(np.uint8)
        if gt_shape and pred_mask_bin.shape != gt_shape:
            pred_mask_bin = cv2.resize(pred_mask_bin, (gt_shape[1], gt_shape[0]), interpolation=cv2.INTER_NEAREST)
        d = dice_coefficient(gt_mask, pred_mask_bin)
        j = iou_score(gt_mask, pred_mask_bin)
        p, r = precision_recall(gt_mask, pred_mask_bin)
        print(f"Metrics for {os.path.basename(image_path)} -> Dice: {d:.4f}, IoU: {j:.4f}, Prec: {p:.4f}, Rec: {r:.4f}")

    # Compose visualization
    tiles = []
    tiles.append(img)
    if pred_overlay is not None:
        tiles.append(pred_overlay)
    if gt_overlay is not None:
        tiles.append(gt_overlay)

    if len(tiles) == 1:
        canvas = tiles[0]
    else:
        # Resize all to the smallest width for clean hconcat
        min_h = min(t.shape[0] for t in tiles)
        tiles = [cv2.resize(t, (int(t.shape[1] * (min_h / t.shape[0])), min_h)) for t in tiles]
        canvas = cv2.hconcat(tiles)

    base = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(output_dir, f"{base}_viz.jpg")
    cv2.imwrite(out_path, canvas)


def main():
    parser = argparse.ArgumentParser(description="Run localization visualization + metrics on a CSV dataset.")
    parser.add_argument('--csv', required=True, help='Path to CSV produced by build_dataset_csv.py')
    parser.add_argument('--output', default='loc_outputs', help='Folder to save visualizations')
    parser.add_argument('--image-col', default='image_path', help='CSV column for image path')
    parser.add_argument('--mask-col', default='mask_path', help='CSV column for ground truth mask path')
    args = parser.parse_args()

    ensure_dir(args.output)

    import csv
    with open(args.csv, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = row.get(args.image_col)
            if not img_path:
                continue
            if not os.path.isabs(img_path):
                img_path = os.path.join(os.path.dirname(args.csv), img_path)
            mask_path = row.get(args.mask_col) or ''
            if mask_path and not os.path.isabs(mask_path):
                mask_path = os.path.join(os.path.dirname(args.csv), mask_path)
            visualize(img_path, args.output, mask_path)

    print(f"Saved visualizations to {args.output}")


if __name__ == '__main__':
    main()
