import os
import csv
import argparse
from typing import List, Optional

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMAGE_EXTS


def infer_label_from_path(path: str) -> str:
    # Use immediate parent folder name as class label
    parent = os.path.basename(os.path.dirname(path))
    label = parent.strip()
    # Normalize common variations for No Tumor
    if label in {"No_Tumor", "no_tumor", "NoTumor", "no-tumor"}:
        label = "No Tumor"
    return label


def find_mask_for_image(masks_root: str, image_path: str, mask_suffix: str = "") -> Optional[str]:
    """Try to find a mask file matching the image base name.
    Looks in either masks_root/<class>/file or anywhere under masks_root.
    """
    if not masks_root:
        return None
    if not os.path.isdir(masks_root):
        return None

    img_dir, img_name = os.path.split(image_path)
    base, _ = os.path.splitext(img_name)
    if mask_suffix:
        base_with_suffix = base + mask_suffix
    else:
        base_with_suffix = base

    # Prefer class subfolder
    cls = infer_label_from_path(image_path)
    candidates = []
    class_dir = os.path.join(masks_root, cls)
    if os.path.isdir(class_dir):
        candidates.append(class_dir)
    candidates.append(masks_root)  # fallback: search whole masks_root

    for cand in candidates:
        for root, _, files in os.walk(cand):
            for fn in files:
                bn, ext = os.path.splitext(fn)
                if ext.lower() not in IMAGE_EXTS:
                    continue
                if bn == base_with_suffix or bn == base:
                    return os.path.join(root, fn)
    return None


def scan_folder(root: str, masks_root: Optional[str], mask_suffix: str) -> List[dict]:
    rows = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            full = os.path.join(dirpath, fn)
            if not is_image(full):
                continue
            tumor_type = infer_label_from_path(full)
            tumor_present = 0 if tumor_type == "No Tumor" else 1
            mask_path = find_mask_for_image(masks_root, full, mask_suffix) if masks_root else None
            rows.append({
                "image_path": os.path.relpath(full, start=os.path.dirname(root)),
                "tumor_present": tumor_present,
                "tumor_type": tumor_type,
                "mask_path": os.path.relpath(mask_path, start=os.path.dirname(root)) if mask_path else ""
            })
    return rows


def write_csv(csv_path: str, rows: List[dict]) -> None:
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "tumor_present", "tumor_type", "mask_path"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    parser = argparse.ArgumentParser(description="Build dataset CSV from a folder organized by class subdirectories.")
    parser.add_argument('--input', required=True, help="Path to root folder (e.g., combined)")
    parser.add_argument('--output', default='dataset_combined.csv', help="Output CSV path")
    parser.add_argument('--masks', default=None, help="Optional masks root folder to enable localization metrics")
    parser.add_argument('--mask-suffix', default='', help="Suffix added to mask filenames (e.g., _mask)")
    args = parser.parse_args()

    root = os.path.abspath(args.input)
    masks_root = os.path.abspath(args.masks) if args.masks else None
    rows = scan_folder(root, masks_root, args.mask_suffix)
    if not rows:
        print("No images found. Ensure your folder contains class subdirectories with images.")
        return

    write_csv(args.output, rows)
    with_masks = sum(1 for r in rows if r.get('mask_path'))
    print(f"Wrote {len(rows)} rows to {args.output} (with {with_masks} masks)")


if __name__ == '__main__':
    main()
