import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import pydicom
import shutil


@dataclass(frozen=True)
class YoloDatasetPaths:
    root: Path
    images_train: Path
    images_val: Path
    labels_train: Path
    labels_val: Path
    data_yaml: Path


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _normalize_u8(img: np.ndarray, modality: str) -> np.ndarray:
    v = img.astype(np.float32, copy=False)
    m = str(modality).upper()
    if m in {"CT", "CTA", "CCTA"}:
        v = np.clip(v, -100.0, 600.0)
        v = (v + 100.0) / 700.0
    else:
        lo, hi = np.percentile(v, [1.0, 99.0])
        if hi <= lo:
            lo, hi = float(np.min(v)), float(np.max(v))
        if hi <= lo:
            return np.zeros_like(v, dtype=np.uint8)
        v = np.clip(v, lo, hi)
        v = (v - lo) / (hi - lo + 1e-6)
    v = np.clip(v, 0.0, 1.0)
    return (v * 255.0).astype(np.uint8)


def _read_dicom_u8(dcm_path: Path) -> Tuple[np.ndarray, str]:
    ds = pydicom.dcmread(str(dcm_path), force=True)
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim >= 3:
        if arr.shape[-1] in (3, 4):
            arr = np.mean(arr[..., :3], axis=-1)
        else:
            while arr.ndim > 2:
                arr = arr[arr.shape[0] // 2]
    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    arr = arr * slope + intercept
    modality = str(getattr(ds, "Modality", "UNKNOWN"))
    return _normalize_u8(arr, modality), modality


def _parse_xy(s: str) -> Tuple[float, float]:
    d = ast.literal_eval(s)
    return float(d["x"]), float(d["y"])


def _bbox_from_point(x: float, y: float, w: int, h: int) -> Tuple[float, float, float, float]:
    box_size = int(round(0.125 * min(w, h)))
    box_size = max(32, min(96, box_size))
    half = box_size / 2.0
    x1 = max(0.0, x - half)
    y1 = max(0.0, y - half)
    x2 = min(float(w - 1), x + half)
    y2 = min(float(h - 1), y + half)
    if x2 <= x1:
        x2 = min(float(w - 1), x1 + 1.0)
    if y2 <= y1:
        y2 = min(float(h - 1), y1 + 1.0)
    return x1, y1, x2, y2


def _to_yolo_line(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> str:
    xc = ((x1 + x2) / 2.0) / w
    yc = ((y1 + y2) / 2.0) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    xc = min(max(xc, 0.0), 1.0)
    yc = min(max(yc, 0.0), 1.0)
    bw = min(max(bw, 1e-6), 1.0)
    bh = min(max(bh, 1e-6), 1.0)
    return f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def get_default_paths(project_dir: Path) -> YoloDatasetPaths:
    root = project_dir / "yolo_dataset"
    images_train = root / "images" / "train"
    images_val = root / "images" / "val"
    labels_train = root / "labels" / "train"
    labels_val = root / "labels" / "val"
    data_yaml = root / "data.yaml"
    return YoloDatasetPaths(
        root=root,
        images_train=images_train,
        images_val=images_val,
        labels_train=labels_train,
        labels_val=labels_val,
        data_yaml=data_yaml,
    )


def write_data_yaml(paths: YoloDatasetPaths) -> None:
    content = "\n".join(
        [
            f"path: {paths.root.as_posix()}",
            "train: images/train",
            "val: images/val",
            "nc: 1",
            "names: [roi]",
            "",
        ]
    )
    paths.data_yaml.write_text(content, encoding="utf-8")


def _series_to_split_map(train_split_csv: Path, val_split_csv: Path) -> Dict[str, str]:
    tr = pd.read_csv(train_split_csv)
    va = pd.read_csv(val_split_csv)
    m: Dict[str, str] = {}
    for sid in tr["SeriesInstanceUID"].astype(str).tolist():
        m[sid] = "train"
    for sid in va["SeriesInstanceUID"].astype(str).tolist():
        m[sid] = "val"
    return m


def build_yolo_dataset(
    dataset_root: Path,
    dataset_process_dir: Path,
    localizers_csv: Path,
    out_project_dir: Path,
) -> Tuple[YoloDatasetPaths, Dict[str, int]]:
    paths = get_default_paths(out_project_dir)
    if paths.root.exists():
        shutil.rmtree(paths.root, ignore_errors=True)
    _ensure_dir(paths.images_train)
    _ensure_dir(paths.images_val)
    _ensure_dir(paths.labels_train)
    _ensure_dir(paths.labels_val)

    split_map = _series_to_split_map(
        dataset_process_dir / "train_split.csv",
        dataset_process_dir / "val_split.csv",
    )

    loc = pd.read_csv(localizers_csv)
    loc["SeriesInstanceUID"] = loc["SeriesInstanceUID"].astype(str)
    loc["SOPInstanceUID"] = loc["SOPInstanceUID"].astype(str)
    loc = loc[loc["SeriesInstanceUID"].isin(split_map.keys())].reset_index(drop=True)

    groups = (
        loc.groupby(["SeriesInstanceUID", "SOPInstanceUID"])["coordinates"]
        .agg(list)
        .reset_index(name="coords_list")
    )

    n_pos = 0
    n_neg = 0

    for row in groups.itertuples(index=False):
        series_uid = str(row.SeriesInstanceUID)
        sop_uid = str(row.SOPInstanceUID)
        coords_list = row.coords_list
        if isinstance(coords_list, str):
            coords_list = [coords_list]
        else:
            coords_list = list(coords_list)

        split = split_map.get(series_uid)
        if split not in {"train", "val"}:
            continue

        dcm_path = dataset_root / series_uid / f"{sop_uid}.dcm"
        if not dcm_path.exists():
            continue

        img_u8, _ = _read_dicom_u8(dcm_path)
        h, w = img_u8.shape[:2]

        img_name = f"{series_uid}__{sop_uid}.png"
        if split == "train":
            img_out = paths.images_train / img_name
            lbl_out = paths.labels_train / (img_out.stem + ".txt")
        else:
            img_out = paths.images_val / img_name
            lbl_out = paths.labels_val / (img_out.stem + ".txt")

        ok = cv2.imwrite(str(img_out), img_u8)
        if not ok:
            raise RuntimeError(f"Failed to write image: {img_out}")

        lines: List[str] = []
        for c in coords_list:
            try:
                x, y = _parse_xy(str(c))
            except Exception:
                continue
            x1, y1, x2, y2 = _bbox_from_point(x, y, w=w, h=h)
            lines.append(_to_yolo_line(x1, y1, x2, y2, w=w, h=h))
        if lines:
            lbl_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
            n_pos += 1

    train_df = pd.read_csv(dataset_process_dir / "train_split.csv")
    val_df = pd.read_csv(dataset_process_dir / "val_split.csv")

    def _add_negatives(df: pd.DataFrame, split: str) -> int:
        count = 0
        if "Aneurysm Present" not in df.columns:
            return 0
        for series_uid, present in zip(
            df["SeriesInstanceUID"].astype(str).tolist(),
            pd.to_numeric(df["Aneurysm Present"], errors="coerce").fillna(0).astype(int).tolist(),
        ):
            if int(present) != 0:
                continue
            series_dir = dataset_root / series_uid
            dcm_files = sorted(series_dir.glob("*.dcm"))
            if not dcm_files:
                continue
            mid = dcm_files[len(dcm_files) // 2]
            img_u8, _ = _read_dicom_u8(mid)

            img_name = f"{series_uid}__{mid.stem}__neg.png"
            if split == "train":
                img_out = paths.images_train / img_name
                lbl_out = paths.labels_train / (img_out.stem + ".txt")
            else:
                img_out = paths.images_val / img_name
                lbl_out = paths.labels_val / (img_out.stem + ".txt")

            ok = cv2.imwrite(str(img_out), img_u8)
            if not ok:
                raise RuntimeError(f"Failed to write image: {img_out}")
            lbl_out.write_text("", encoding="utf-8")
            count += 1
        return count

    n_neg += _add_negatives(train_df, "train")
    n_neg += _add_negatives(val_df, "val")

    write_data_yaml(paths)

    stats = {
        "pos_images": int(n_pos),
        "neg_images": int(n_neg),
        "total_localizer_rows": int(len(loc)),
        "total_grouped_sops": int(len(groups)),
    }
    return paths, stats
