import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


def _save(fig, out_path: Path, dpi: int = 300) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)


def _best_tile_with_blue_overlay(img: np.ndarray, grid: Tuple[int, int]) -> Tuple[int, int, np.ndarray]:
    h, w = img.shape[:2]
    nrows, ncols = grid
    th = h // nrows
    tw = w // ncols
    best = (-1.0, 0, 0, None)
    for r in range(nrows):
        for c in range(ncols):
            y1, y2 = r * th, (r + 1) * th
            x1, x2 = c * tw, (c + 1) * tw
            tile = img[y1:y2, x1:x2]
            b = tile[:, :, 2].astype(np.int16)
            g = tile[:, :, 1].astype(np.int16)
            rr = tile[:, :, 0].astype(np.int16)
            mask = (b > 160) & (b - rr > 40) & (b - g > 20)
            score = float(mask.mean())
            if score > best[0]:
                best = (score, r, c, tile)
    if best[3] is None:
        return 0, 0, img
    return int(best[1]), int(best[2]), best[3]


def _crop_roi_from_overlay(tile: np.ndarray) -> np.ndarray:
    b = tile[:, :, 2].astype(np.int16)
    g = tile[:, :, 1].astype(np.int16)
    r = tile[:, :, 0].astype(np.int16)
    mask = (b > 160) & (b - r > 40) & (b - g > 20)
    ys, xs = np.where(mask)
    if len(xs) < 50:
        h, w = tile.shape[:2]
        cy, cx = h // 2, w // 2
        s = int(round(0.45 * min(h, w)))
        y1, y2 = max(0, cy - s // 2), min(h, cy + s // 2)
        x1, x2 = max(0, cx - s // 2), min(w, cx + s // 2)
        return tile[y1:y2, x1:x2]
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    h, w = tile.shape[:2]
    pad_y = int(round(0.25 * max(1, y2 - y1)))
    pad_x = int(round(0.25 * max(1, x2 - x1)))
    y1 = max(0, y1 - pad_y)
    y2 = min(h, y2 + pad_y)
    x1 = max(0, x1 - pad_x)
    x2 = min(w, x2 + pad_x)
    return tile[y1:y2, x1:x2]


def make_pipeline_overview(out_dir: Path) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
        }
    )

    fig = plt.figure(figsize=(12.5, 2.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    def box(x, y, w, h, title, subtitle, fc, ec):
        p = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            linewidth=1.2,
            facecolor=fc,
            edgecolor=ec,
        )
        ax.add_patch(p)
        ax.text(x + 0.03 * w, y + 0.70 * h, title, ha="left", va="center", weight="bold", color="#111111")
        ax.text(x + 0.03 * w, y + 0.32 * h, subtitle, ha="left", va="center", color="#111111")
        return p

    def arrow(x1, y1, x2, y2):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#222222")
        ax.add_patch(a)

    ax.text(0.02, 0.94, "Pipeline Overview (YOLO ROI → 3D ResNet-18)", ha="left", va="center", weight="bold")

    b1 = box(
        0.03,
        0.18,
        0.21,
        0.62,
        "Input & Preprocess",
        "DICOM decode\nIntensity normalize",
        fc="#F4F6FA",
        ec="#5066A9",
    )
    for i in range(5):
        ax.add_patch(Rectangle((0.05 + i * 0.012, 0.62 - i * 0.012), 0.07, 0.10, lw=0.8, ec="#5066A9", fc="none"))

    b2 = box(
        0.30,
        0.18,
        0.21,
        0.62,
        "YOLOv8 ROI",
        "Slice sampling\nBBox → center (z,y,x)",
        fc="#F1FBF7",
        ec="#1B8E5A",
    )
    ax.add_patch(Rectangle((0.32, 0.60), 0.09, 0.13, lw=1.2, ec="#1B8E5A", fc="none"))
    ax.add_patch(Rectangle((0.345, 0.635), 0.04, 0.06, lw=1.2, ec="#1B8E5A", fc="none"))

    b3 = box(
        0.57,
        0.18,
        0.21,
        0.62,
        "ROI Crop & Resize",
        "3D crop around center\nTrilinear resize",
        fc="#FFF7EE",
        ec="#C97B2B",
    )
    ax.add_patch(Rectangle((0.60, 0.58), 0.11, 0.16, lw=1.0, ec="#C97B2B", fc="none"))
    ax.add_patch(Rectangle((0.615, 0.595), 0.11, 0.16, lw=1.0, ec="#C97B2B", fc="none"))
    ax.add_patch(Rectangle((0.63, 0.61), 0.11, 0.16, lw=1.0, ec="#C97B2B", fc="none"))

    b4 = box(
        0.84,
        0.18,
        0.13,
        0.62,
        "3D ResNet-18",
        "Sigmoid → P(any)\nThreshold → 0/1",
        fc="#F7F3FF",
        ec="#6A3FA0",
    )
    ax.add_patch(Rectangle((0.86, 0.58), 0.09, 0.13, lw=1.0, ec="#6A3FA0", fc="none"))
    for k in range(4):
        ax.add_patch(Rectangle((0.865 + k * 0.018, 0.59 + k * 0.01), 0.075 - k * 0.01, 0.11 - k * 0.01, lw=0.9, ec="#6A3FA0", fc="none"))

    arrow(0.25, 0.49, 0.30, 0.49)
    arrow(0.52, 0.49, 0.57, 0.49)
    arrow(0.79, 0.49, 0.84, 0.49)

    _save(fig, out_dir / "pipeline_overview.svg", dpi=300)
    _save(fig, out_dir / "pipeline_overview.png", dpi=300)
    plt.close(fig)


def make_pipeline_example(out_dir: Path, val_batch_pred: Path) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12})

    img = np.asarray(Image.open(val_batch_pred).convert("RGB"))
    _r, _c, tile = _best_tile_with_blue_overlay(img, (4, 4))
    roi = _crop_roi_from_overlay(tile)

    fig = plt.figure(figsize=(12.5, 3.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(0.02, 0.94, "Pipeline Example (Single Slice Illustration)", ha="left", va="center", weight="bold")

    def framed_image(x, y, w, h, arr, title, edge):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", lw=1.2, ec=edge, fc="white")
        ax.add_patch(box)
        ax.text(x, y + h + 0.03, title, ha="left", va="bottom", weight="bold")
        ax_in = fig.add_axes([x + 0.01, y + 0.01, w - 0.02, h - 0.02])
        ax_in.imshow(arr)
        ax_in.set_axis_off()

    framed_image(0.03, 0.14, 0.26, 0.70, tile, "1) Input slice", edge="#5066A9")
    framed_image(0.34, 0.14, 0.26, 0.70, tile, "2) YOLO ROI (bbox)", edge="#1B8E5A")
    framed_image(0.65, 0.14, 0.18, 0.70, roi, "3) ROI crop", edge="#C97B2B")

    out_box = FancyBboxPatch((0.86, 0.14), 0.11, 0.70, boxstyle="round,pad=0.01,rounding_size=0.02", lw=1.2, ec="#6A3FA0", fc="white")
    ax.add_patch(out_box)
    ax.text(0.86, 0.87, "4) 3D ResNet-18", ha="left", va="bottom", weight="bold")
    ax.text(0.915, 0.60, "P(any)", ha="center", va="center", weight="bold")
    ax.text(0.915, 0.48, "sigmoid", ha="center", va="center", color="#333333")
    ax.text(0.915, 0.34, "threshold", ha="center", va="center", color="#333333")
    ax.text(0.915, 0.22, "0 / 1", ha="center", va="center", weight="bold")

    def arrow(x1, y1, x2, y2):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#222222")
        ax.add_patch(a)

    arrow(0.30, 0.49, 0.34, 0.49)
    arrow(0.61, 0.49, 0.65, 0.49)
    arrow(0.84, 0.49, 0.86, 0.49)

    _save(fig, out_dir / "pipeline_example.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="D:/DLP_dataset/images_outcome")
    parser.add_argument("--val-batch-pred", type=str, default="D:/DLP_dataset/images_outcome/val_batch0_pred.jpg")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    val_batch_pred = Path(args.val_batch_pred)
    if not val_batch_pred.exists():
        alt = Path("D:/DLP_dataset/related_codes/YOLO_4_ROI/runs/roi_yolov8n") / val_batch_pred.name
        if alt.exists():
            val_batch_pred = alt
        else:
            raise RuntimeError(f"val_batch pred not found: {val_batch_pred}")

    make_pipeline_overview(out_dir)
    make_pipeline_example(out_dir, val_batch_pred)


if __name__ == "__main__":
    main()

