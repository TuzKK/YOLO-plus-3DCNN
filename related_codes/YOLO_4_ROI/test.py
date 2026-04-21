import argparse
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np


def _load_yolo_labels(label_path: Path) -> List[Tuple[float, float, float, float]]:
    if not label_path.exists():
        return []
    txt = label_path.read_text(encoding="utf-8").strip()
    if not txt:
        return []
    out = []
    for line in txt.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        _, xc, yc, w, h = parts
        out.append((float(xc), float(yc), float(w), float(h)))
    return out


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    axc, ayc, aw, ah = a
    bxc, byc, bw, bh = b
    ax1, ay1, ax2, ay2 = axc - aw / 2, ayc - ah / 2, axc + aw / 2, ayc + ah / 2
    bx1, by1, bx2, by2 = bxc - bw / 2, byc - bh / 2, bxc + bw / 2, byc + bh / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO ROI model on val split and write yolo_outcome.md.")
    parser.add_argument("--project-dir", type=str, default="D:/DLP_dataset/related_codes/YOLO_4_ROI")
    parser.add_argument("--model-path", type=str, default="D:/DLP_dataset/models/yolov8n_roi_best.pt")
    parser.add_argument("--conf", type=float, default=0.2)
    parser.add_argument("--iou-match", type=float, default=0.1)
    parser.add_argument("--out-md", type=str, default="D:/DLP_dataset/my_log/yolo_outcome.md")
    args = parser.parse_args()

    project_dir = Path(args.project_dir)
    os.environ["YOLO_CONFIG_DIR"] = str((project_dir / ".ultralytics").resolve())

    from ultralytics import YOLO

    model_path = Path(args.model_path) if args.model_path else (project_dir / "best.pt")
    data_root = project_dir / "yolo_dataset"
    images_dir = data_root / "images" / "val"
    labels_dir = data_root / "labels" / "val"

    if not model_path.exists():
        raise RuntimeError(f"Model not found: {model_path}")
    if not images_dir.exists():
        raise RuntimeError(f"Val images not found: {images_dir}")

    model = YOLO(str(model_path))

    image_files = sorted([p for p in images_dir.glob("*.png")])

    tp = fp = fn = tn = 0
    rows = []

    for img_path in image_files:
        label_path = labels_dir / (img_path.stem + ".txt")
        gts = _load_yolo_labels(label_path)

        pred = model.predict(
            source=str(img_path),
            conf=float(args.conf),
            iou=0.7,
            verbose=False,
            imgsz=640,
        )[0]

        preds = []
        if pred.boxes is not None and len(pred.boxes) > 0:
            xywhn = pred.boxes.xywhn.cpu().numpy()
            confs = pred.boxes.conf.cpu().numpy()
            for (xc, yc, w, h), c in zip(xywhn, confs):
                preds.append(((float(xc), float(yc), float(w), float(h)), float(c)))

        best_iou = 0.0
        best_conf = float(max([c for _, c in preds], default=0.0))
        matched = False

        if gts:
            for gt in gts:
                for pb, _c in preds:
                    best_iou = max(best_iou, _iou(gt, pb))
            matched = best_iou >= float(args.iou_match)
            if matched:
                tp += 1
            else:
                fn += 1
        else:
            if preds:
                fp += 1
            else:
                tn += 1

        rows.append((img_path.name, len(gts), len(preds), best_conf, best_iou, int(matched)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else float("nan")
    acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else float("nan")

    out_lines = []
    out_lines.append("# YOLO ROI 检测评估结果")
    out_lines.append("")
    out_lines.append(f"- 模型：`{model_path}`")
    out_lines.append(f"- 评估集：`{images_dir}`")
    out_lines.append(f"- conf：`{args.conf}`")
    out_lines.append(f"- iou_match：`{args.iou_match}`")
    out_lines.append("")
    out_lines.append(f"- TP/FP/FN/TN：`{tp}/{fp}/{fn}/{tn}`")
    out_lines.append(f"- Precision：`{precision:.6f}`")
    out_lines.append(f"- Recall：`{recall:.6f}`")
    out_lines.append(f"- F1：`{f1:.6f}`")
    out_lines.append(f"- Accuracy：`{acc:.6f}`")
    out_lines.append("")
    out_lines.append("| image | gt_boxes | pred_boxes | best_conf | best_iou | matched |")
    out_lines.append("|---|---:|---:|---:|---:|---:|")
    for name, n_gt, n_pred, bc, bi, m in rows:
        out_lines.append(f"| {name} | {n_gt} | {n_pred} | {bc:.6f} | {bi:.6f} | {m} |")
    out_lines.append("")

    Path(args.out_md).write_text("\n".join(out_lines), encoding="utf-8")
    print("Saved:", args.out_md)


if __name__ == "__main__":
    main()
