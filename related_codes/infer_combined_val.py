import argparse
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import pydicom
import torch

from train_3d_resnet18 import LABEL_COLS, build_model, normalize_volume, resize_volume_trilinear, select_device, seed_everything


def _read_series_slices(series_path: Path) -> Tuple[np.ndarray, List[str], str]:
    dcm_files = list(series_path.glob("*.dcm"))
    if not dcm_files:
        raise RuntimeError(f"No DICOM files in {series_path}")

    slices = []
    first_iop = None
    modality = "UNKNOWN"
    for i, fp in enumerate(dcm_files):
        try:
            ds = pydicom.dcmread(str(fp), force=True)
            modality = str(getattr(ds, "Modality", modality))
            arr = ds.pixel_array.astype(np.float32)
            if arr.ndim == 3 and arr.shape[-1] in (3, 4):
                arr = np.mean(arr[..., :3], axis=-1)
            if arr.ndim != 2:
                continue
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            arr = arr * slope + intercept
            ipp = getattr(ds, "ImagePositionPatient", None)
            iop = getattr(ds, "ImageOrientationPatient", None)
            if first_iop is None and iop is not None and len(iop) >= 6:
                try:
                    first_iop = np.asarray(list(iop)[:6], dtype=np.float64)
                except Exception:
                    first_iop = None
            inst = getattr(ds, "InstanceNumber", i)
            try:
                inst_f = float(inst)
            except Exception:
                inst_f = float(i)
            sop = str(getattr(ds, "SOPInstanceUID", fp.stem))
            slices.append((ipp, inst_f, sop, arr))
        except Exception:
            continue

    if not slices:
        raise RuntimeError(f"Failed to decode any DICOM slice in {series_path}")

    n = None
    if first_iop is not None:
        r = first_iop[:3]
        c = first_iop[3:6]
        nn = np.cross(r, c)
        nn_norm = float(np.linalg.norm(nn))
        if nn_norm > 0:
            n = nn / nn_norm

    def _sort_key(item) -> float:
        ipp, inst_f, _sop, _arr = item
        if n is not None and ipp is not None and len(ipp) >= 3:
            try:
                ipp3 = np.asarray(list(ipp)[:3], dtype=np.float64)
                return float(np.dot(ipp3, n))
            except Exception:
                pass
        if ipp is not None and len(ipp) >= 3:
            try:
                return float(ipp[2])
            except Exception:
                pass
        return float(inst_f)

    slices.sort(key=_sort_key)
    sops = [s[2] for s in slices]
    vol = np.stack([s[3] for s in slices], axis=0)
    return vol, sops, modality


def _normalize_u8_slice(slice2d: np.ndarray, modality: str) -> np.ndarray:
    v = slice2d.astype(np.float32, copy=False)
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


def _crop_zyx(vol: np.ndarray, center_zyx: Tuple[int, int, int], out_size: Tuple[int, int, int], pad_value: float) -> np.ndarray:
    zc, yc, xc = center_zyx
    dz, dy, dx = out_size
    z1, z2 = zc - dz // 2, zc - dz // 2 + dz
    y1, y2 = yc - dy // 2, yc - dy // 2 + dy
    x1, x2 = xc - dx // 2, xc - dx // 2 + dx

    pad_before = [0, 0, 0]
    pad_after = [0, 0, 0]
    if z1 < 0:
        pad_before[0] = -z1
        z1 = 0
    if y1 < 0:
        pad_before[1] = -y1
        y1 = 0
    if x1 < 0:
        pad_before[2] = -x1
        x1 = 0
    if z2 > vol.shape[0]:
        pad_after[0] = z2 - vol.shape[0]
        z2 = vol.shape[0]
    if y2 > vol.shape[1]:
        pad_after[1] = y2 - vol.shape[1]
        y2 = vol.shape[1]
    if x2 > vol.shape[2]:
        pad_after[2] = x2 - vol.shape[2]
        x2 = vol.shape[2]

    cropped = vol[z1:z2, y1:y2, x1:x2]
    if any(pad_before) or any(pad_after):
        cropped = np.pad(
            cropped,
            ((pad_before[0], pad_after[0]), (pad_before[1], pad_after[1]), (pad_before[2], pad_after[2])),
            mode="constant",
            constant_values=float(pad_value),
        )
    return cropped.astype(np.float32, copy=False)


def _yolo_find_center(
    yolo_model,
    vol_raw: np.ndarray,
    modality: str,
    conf: float,
    imgsz: int,
    sample_slices: int,
) -> Optional[Tuple[int, int, int]]:
    z = int(vol_raw.shape[0])
    if z <= 0:
        return None
    idxs = np.unique(np.linspace(0, z - 1, num=min(sample_slices, z), dtype=int))
    best = None
    best_conf = -1.0
    for zi in idxs.tolist():
        img_u8 = _normalize_u8_slice(vol_raw[zi], modality)
        img_rgb = np.stack([img_u8, img_u8, img_u8], axis=-1)
        r = yolo_model.predict(source=img_rgb, conf=conf, iou=0.7, imgsz=imgsz, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            continue
        confs = r.boxes.conf.cpu().numpy()
        xyxy = r.boxes.xyxy.cpu().numpy()
        j = int(np.argmax(confs))
        c = float(confs[j])
        if c > best_conf:
            x1, y1, x2, y2 = xyxy[j].tolist()
            xc = int(round((x1 + x2) / 2.0))
            yc = int(round((y1 + y2) / 2.0))
            best = (int(zi), int(yc), int(xc))
            best_conf = c
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Combined inference: YOLO ROI -> crop -> 3D ResNet-18 (Aneurysm Present only).")
    parser.add_argument("--splits-dir", type=str, default="D:/DLP_dataset/dataset_process")
    parser.add_argument("--resnet-model", type=str, default="D:/DLP_dataset/models/resnet18_best_model.pt")
    parser.add_argument("--yolo-model", type=str, default="D:/DLP_dataset/models/yolov8n_roi_best.pt")
    parser.add_argument("--threshold", type=float, default=0.15)
    parser.add_argument("--out-md", type=str, default="D:/DLP_dataset/my_log/combined_model_outcome.md")
    parser.add_argument("--depth", type=int, default=64)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--yolo-conf", type=float, default=0.2)
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--yolo-slices", type=int, default=9)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--cache-dir", type=str, default="", help="Optional cache_dir containing <SeriesInstanceUID>.npz with key 'vol'.")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = select_device(force_cpu=args.cpu)

    splits_dir = Path(args.splits_dir)
    val_df = pd.read_csv(splits_dir / "val_split.csv")
    if "series_path" not in val_df.columns:
        raise RuntimeError("val_split.csv must contain series_path for combined inference.")

    yolo_cfg_dir = Path("D:/DLP_dataset/related_codes/YOLO_4_ROI/.ultralytics").resolve()
    os.environ["YOLO_CONFIG_DIR"] = str(yolo_cfg_dir)

    from ultralytics import YOLO

    yolo = YOLO(str(Path(args.yolo_model)))

    model = build_model(dropout=float(args.dropout), use_pretrained=False).to(device)
    resnet_path = Path(args.resnet_model)
    if not resnet_path.exists():
        raise RuntimeError(f"ResNet model not found: {resnet_path}")
    try:
        state_dict = torch.load(resnet_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(resnet_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    any_idx = LABEL_COLS.index("Aneurysm Present")
    out_size = (int(args.depth), int(args.height), int(args.width))

    rows = []
    correct = 0

    for _i, row in val_df.iterrows():
        sid = str(row["SeriesInstanceUID"])
        series_path = Path(row["series_path"])
        modality = str(row.get("Modality", "UNKNOWN"))
        label = int(row["Aneurysm Present"])

        cache_dir = Path(args.cache_dir) if args.cache_dir else Path("D:/DLP_dataset/output_records/outputs_3dresnet18/cache_volumes")
        cached_vol = None
        cache_path = cache_dir / f"{sid}.npz"
        if cache_path.exists():
            try:
                with np.load(cache_path) as z:
                    cached_vol = z["vol"].astype(np.float32, copy=False)
            except Exception:
                cached_vol = None

        vol_raw = None
        modality_read = ""
        try:
            vol_raw, _sops, modality_read = _read_series_slices(series_path)
        except Exception:
            vol_raw = None

        if vol_raw is None:
            if cached_vol is None:
                raise RuntimeError(f"Failed to decode DICOM and no cache found for {sid}: {series_path}")
            cropped = cached_vol
        else:
            if modality == "UNKNOWN" and modality_read:
                modality = modality_read
            center = _yolo_find_center(
                yolo_model=yolo,
                vol_raw=vol_raw,
                modality=modality,
                conf=float(args.yolo_conf),
                imgsz=int(args.yolo_imgsz),
                sample_slices=int(args.yolo_slices),
            )
            if center is None:
                zc = vol_raw.shape[0] // 2
                yc = vol_raw.shape[1] // 2
                xc = vol_raw.shape[2] // 2
                center = (int(zc), int(yc), int(xc))
            vol = normalize_volume(vol_raw, modality)
            cropped = _crop_zyx(vol, center, out_size, pad_value=0.0)
            cropped = resize_volume_trilinear(cropped, out_size)

        x = torch.from_numpy(cropped).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            prob = float(torch.sigmoid(logits)[0, any_idx].item())
        pred = 1 if prob >= float(args.threshold) else 0
        if pred == label:
            correct += 1
        rows.append((sid, label, pred, prob))

    out_lines = []
    out_lines.append("# val 推理结果（仅 Aneurysm Present）")
    out_lines.append("")
    out_lines.append(f"- 使用模型：`{resnet_path}`")
    out_lines.append(f"- YOLO ROI：`{Path(args.yolo_model)}`")
    out_lines.append(f"- 阈值：`{args.threshold}`")
    out_lines.append(f"- 样本数：`{len(rows)}`")
    out_lines.append(f"- Acc_any：`{correct}/{len(rows)}` = `{(correct/len(rows)) if len(rows) else float('nan'):.6f}`")
    out_lines.append("")
    out_lines.append("| SeriesInstanceUID | Label(Present) | Pred(Present) | Prob(Present) |")
    out_lines.append("|---|---:|---:|---:|")
    for sid, yt, yp, pr in rows:
        out_lines.append(f"| {sid} | {yt} | {yp} | {pr:.6f} |")
    out_lines.append("")

    Path(args.out_md).write_text("\n".join(out_lines), encoding="utf-8")
    print(f"Saved: {args.out_md}")


if __name__ == "__main__":
    main()
