import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


LABEL_COLS = [
    "Left Infraclinoid Internal Carotid Artery",
    "Right Infraclinoid Internal Carotid Artery",
    "Left Supraclinoid Internal Carotid Artery",
    "Right Supraclinoid Internal Carotid Artery",
    "Left Middle Cerebral Artery",
    "Right Middle Cerebral Artery",
    "Anterior Communicating Artery",
    "Left Anterior Cerebral Artery",
    "Right Anterior Cerebral Artery",
    "Left Posterior Communicating Artery",
    "Right Posterior Communicating Artery",
    "Basilar Tip",
    "Other Posterior Circulation",
    "Aneurysm Present",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def discover_series_with_patient_ids(data_root: Path, max_workers: int = 8) -> pd.DataFrame:
    series_dirs = [d for d in data_root.iterdir() if d.is_dir()]

    def _probe(series_dir: Path) -> Tuple[str, str]:
        dcm_files = sorted(series_dir.glob("*.dcm"))
        if not dcm_files:
            return series_dir.name, "UNKNOWN"
        try:
            ds = pydicom.dcmread(str(dcm_files[0]), stop_before_pixels=True, force=True)
            patient_id = str(getattr(ds, "PatientID", "UNKNOWN"))
            return series_dir.name, patient_id
        except Exception:
            return series_dir.name, "UNKNOWN"

    records: List[Tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_probe, sd) for sd in series_dirs]
        for f in tqdm(as_completed(futures), total=len(futures), desc="Scanning patient IDs"):
            records.append(f.result())

    out = pd.DataFrame(records, columns=["SeriesInstanceUID", "PatientID"])
    out["series_path"] = out["SeriesInstanceUID"].map(lambda x: str(data_root / x))
    return out


def discover_series_with_patient_ids_subset(
    data_root: Path,
    series_uids: List[str],
    max_workers: int = 8,
) -> pd.DataFrame:
    series_dirs = []
    for uid in series_uids:
        p = data_root / str(uid)
        if p.is_dir():
            series_dirs.append(p)

    def _probe(series_dir: Path) -> Tuple[str, str]:
        dcm_files = sorted(series_dir.glob("*.dcm"))
        if not dcm_files:
            return series_dir.name, "UNKNOWN"
        try:
            ds = pydicom.dcmread(str(dcm_files[0]), stop_before_pixels=True, force=True)
            patient_id = str(getattr(ds, "PatientID", "UNKNOWN"))
            return series_dir.name, patient_id
        except Exception:
            return series_dir.name, "UNKNOWN"

    records: List[Tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_probe, sd) for sd in series_dirs]
        for f in tqdm(as_completed(futures), total=len(futures), desc="Scanning patient IDs"):
            records.append(f.result())

    out = pd.DataFrame(records, columns=["SeriesInstanceUID", "PatientID"])
    out["series_path"] = out["SeriesInstanceUID"].map(lambda x: str(data_root / x))
    return out


def group_split_721(
    df: pd.DataFrame,
    seed: int,
    min_val_pos: int = 0,
    min_test_pos: int = 0,
    max_tries: int = 200,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    def _split_once(s: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        base = (
            df[["PatientID", "Aneurysm Present"]]
            .copy()
            .assign(PatientID=lambda x: x["PatientID"].astype(str))
        )
        patient_max = base.groupby("PatientID", as_index=True)["Aneurysm Present"].max().fillna(0).astype(int)
        patient_ids = patient_max.index.to_numpy()
        y = patient_max.to_numpy()

        if np.unique(y).shape[0] < 2 or patient_ids.shape[0] < 3:
            groups = df["PatientID"].astype(str).values
            idx = np.arange(len(df))
            gss_1 = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=s)
            train_val_idx, test_idx = next(gss_1.split(idx, groups=groups))
            train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
            test_df = df.iloc[test_idx].reset_index(drop=True)

            groups_tv = train_val_df["PatientID"].astype(str).values
            idx_tv = np.arange(len(train_val_df))
            val_ratio_in_train_val = 0.2 / 0.9
            gss_2 = GroupShuffleSplit(n_splits=1, test_size=val_ratio_in_train_val, random_state=s + 1)
            train_idx, val_idx = next(gss_2.split(idx_tv, groups=groups_tv))

            train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
            val_df = train_val_df.iloc[val_idx].reset_index(drop=True)
            return train_df, val_df, test_df

        sss_1 = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=s)
        train_val_pat_idx, test_pat_idx = next(sss_1.split(patient_ids, y))
        train_val_pats = set(patient_ids[train_val_pat_idx].tolist())
        test_pats = set(patient_ids[test_pat_idx].tolist())

        train_val_df = df[df["PatientID"].astype(str).isin(train_val_pats)].reset_index(drop=True)
        test_df = df[df["PatientID"].astype(str).isin(test_pats)].reset_index(drop=True)

        base_tv = (
            train_val_df[["PatientID", "Aneurysm Present"]]
            .copy()
            .assign(PatientID=lambda x: x["PatientID"].astype(str))
        )
        patient_max_tv = base_tv.groupby("PatientID", as_index=True)["Aneurysm Present"].max().fillna(0).astype(int)
        patient_ids_tv = patient_max_tv.index.to_numpy()
        y_tv = patient_max_tv.to_numpy()

        val_ratio_in_train_val = 0.2 / 0.9
        if np.unique(y_tv).shape[0] < 2 or patient_ids_tv.shape[0] < 3:
            gss_2 = GroupShuffleSplit(n_splits=1, test_size=val_ratio_in_train_val, random_state=s + 1)
            idx_tv = np.arange(len(train_val_df))
            groups_tv = train_val_df["PatientID"].astype(str).values
            train_idx, val_idx = next(gss_2.split(idx_tv, groups=groups_tv))
            train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
            val_df = train_val_df.iloc[val_idx].reset_index(drop=True)
            return train_df, val_df, test_df

        sss_2 = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio_in_train_val, random_state=s + 1)
        train_pat_idx, val_pat_idx = next(sss_2.split(patient_ids_tv, y_tv))
        train_pats = set(patient_ids_tv[train_pat_idx].tolist())
        val_pats = set(patient_ids_tv[val_pat_idx].tolist())

        train_df = train_val_df[train_val_df["PatientID"].astype(str).isin(train_pats)].reset_index(drop=True)
        val_df = train_val_df[train_val_df["PatientID"].astype(str).isin(val_pats)].reset_index(drop=True)
        return train_df, val_df, test_df

    def _pos_count(d: pd.DataFrame) -> int:
        if "Aneurysm Present" not in d.columns or len(d) == 0:
            return 0
        return int(pd.to_numeric(d["Aneurysm Present"], errors="coerce").fillna(0).astype(int).sum())

    if min_val_pos <= 0 and min_test_pos <= 0:
        return _split_once(seed)

    best = None
    best_score = -1
    for i in range(max_tries):
        tr, va, te = _split_once(seed + 17 * i)
        va_pos = _pos_count(va)
        te_pos = _pos_count(te)
        score = min(va_pos, min_val_pos) + min(te_pos, min_test_pos)
        if score > best_score:
            best = (tr, va, te, va_pos, te_pos)
            best_score = score
        if va_pos >= min_val_pos and te_pos >= min_test_pos:
            return tr, va, te

    if best is None:
        return _split_once(seed)

    tr, va, te, va_pos, te_pos = best
    print(
        f"Warning: unable to satisfy min positives constraint after {max_tries} tries. "
        f"Got val_pos={va_pos}, test_pos={te_pos}, requested val_pos>={min_val_pos}, test_pos>={min_test_pos}."
    )
    return tr, va, te


def read_series_volume(series_path: Path) -> np.ndarray:
    dcm_files = list(series_path.glob("*.dcm"))
    if not dcm_files:
        raise RuntimeError(f"No DICOM files in {series_path}")

    if len(dcm_files) == 1:
        try:
            ds = pydicom.dcmread(str(dcm_files[0]), force=True)
            arr = ds.pixel_array.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
            intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
            arr = arr * slope + intercept

            if arr.ndim == 3:
                return arr
            if arr.ndim == 2:
                return arr[None, ...]
        except Exception:
            pass

    slices = []
    first_iop = None
    for i, fp in enumerate(dcm_files):
        try:
            ds = pydicom.dcmread(str(fp), force=True)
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
            slices.append((ipp, inst_f, arr))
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
        ipp, inst_f, _ = item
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
    volume = np.stack([s[2] for s in slices], axis=0)
    return volume


def normalize_volume(volume: np.ndarray, modality: str) -> np.ndarray:
    modality = str(modality).upper()
    v = volume.astype(np.float32)
    if modality in {"CT", "CTA", "CCTA"}:
        v = np.clip(v, -100.0, 600.0)
        v = (v + 100.0) / 700.0
    else:
        lo, hi = np.percentile(v, [1.0, 99.0])
        if hi <= lo:
            lo, hi = float(v.min()), float(v.max())
        if hi <= lo:
            return np.zeros_like(v, dtype=np.float32)
        v = np.clip(v, lo, hi)
        v = (v - lo) / (hi - lo + 1e-6)
    return np.clip(v, 0.0, 1.0).astype(np.float32)


def resize_volume_trilinear(volume: np.ndarray, out_size: Tuple[int, int, int]) -> np.ndarray:
    v = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0)
    v = F.interpolate(v, size=out_size, mode="trilinear", align_corners=False)
    return v.squeeze(0).squeeze(0).numpy().astype(np.float32)


class AneurysmVolumeDataset(Dataset):
    def __init__(self, df: pd.DataFrame, out_size: Tuple[int, int, int], cache_dir: Optional[Path] = None):
        self.df = df.reset_index(drop=True)
        self.out_size = out_size
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        sid = row["SeriesInstanceUID"]
        series_path = Path(row["series_path"])
        modality = row["Modality"]

        cache_hit = False
        cache_path = None
        if self.cache_dir is not None:
            cache_path = self.cache_dir / f"{sid}.npz"
            if cache_path.exists():
                try:
                    with np.load(cache_path) as z:
                        vol = z["vol"].astype(np.float32, copy=False)
                    cache_hit = True
                except Exception:
                    cache_hit = False

        if not cache_hit:
            vol = read_series_volume(series_path)
            vol = normalize_volume(vol, modality)
            vol = resize_volume_trilinear(vol, self.out_size)
            if cache_path is not None:
                try:
                    np.savez_compressed(cache_path, vol=vol.astype(np.float16))
                except Exception:
                    pass

        x = torch.from_numpy(vol).unsqueeze(0)
        y = torch.tensor(row[LABEL_COLS].values.astype(np.float32), dtype=torch.float32)
        return x, y, sid


def build_model(dropout: float, use_pretrained: bool) -> nn.Module:
    from torchvision.models.video import R3D_18_Weights, r3d_18

    weights = R3D_18_Weights.DEFAULT if use_pretrained else None
    model = r3d_18(weights=weights)

    old_conv = model.stem[0]
    new_conv = nn.Conv3d(
        in_channels=1,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )
    with torch.no_grad():
        new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
    model.stem[0] = new_conv

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, len(LABEL_COLS)),
    )
    return model


def compute_pos_weight(train_df: pd.DataFrame) -> torch.Tensor:
    y = train_df[LABEL_COLS].values.astype(np.float32)
    pos = y.sum(axis=0)
    neg = y.shape[0] - pos
    pos_weight = neg / np.clip(pos, 1.0, None)
    pos_weight = np.clip(pos_weight, 1.0, 100.0)
    return torch.tensor(pos_weight, dtype=torch.float32)


def select_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        print("Using CPU (forced).")
        return torch.device("cpu")

    if torch.cuda.is_available():
        try:
            _ = torch.zeros(1, device="cuda")
            print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
            return torch.device("cuda")
        except Exception as e:
            print(f"CUDA is available but unusable on current GPU/runtime, fallback to CPU. Reason: {e}")
    else:
        print("CUDA is not available, using CPU.")
    return torch.device("cpu")


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float,
) -> Dict[str, float]:
    model.eval()
    losses = []
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for x, y, _ in tqdm(loader, desc="Evaluating", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            losses.append(loss.item())

            probs = torch.sigmoid(logits).detach().cpu().numpy()
            all_probs.append(probs)
            all_targets.append(y.detach().cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)

    any_idx = LABEL_COLS.index("Aneurysm Present")
    y_true_any = (y_true[:, any_idx] >= 0.5).astype(np.uint8)
    y_prob_any = y_prob[:, any_idx].astype(np.float32, copy=False)
    y_pred_any = (y_prob_any >= threshold).astype(np.uint8)

    tp = int(np.sum((y_pred_any == 1) & (y_true_any == 1)))
    fp = int(np.sum((y_pred_any == 1) & (y_true_any == 0)))
    fn = int(np.sum((y_pred_any == 0) & (y_true_any == 1)))
    tn = int(np.sum((y_pred_any == 0) & (y_true_any == 0)))

    p_any = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    r_any = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    f1_any = float((2 * p_any * r_any) / (p_any + r_any)) if (p_any + r_any) > 0 else float("nan")
    acc_any = float((tp + tn) / (tp + tn + fp + fn)) if (tp + tn + fp + fn) > 0 else float("nan")

    auc_any = float("nan")
    if np.unique(y_true_any).shape[0] >= 2:
        auc_any = float(roc_auc_score(y_true_any, y_prob_any))

    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "acc_any": acc_any,
        "p_any": p_any,
        "r_any": r_any,
        "f1_any": f1_any,
        "auc_any": auc_any,
    }


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = select_device(force_cpu=args.cpu)

    data_root = Path(args.data_root)
    train_csv = Path(args.train_csv)
    out_dir = Path(args.output_dir)
    splits_dir = Path(args.splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_df = pd.read_csv(train_csv)
    if args.max_samples > 0:
        labels_df = labels_df.sample(n=min(args.max_samples, len(labels_df)), random_state=args.seed).reset_index(drop=True)
        meta_df = discover_series_with_patient_ids_subset(
            data_root,
            series_uids=labels_df["SeriesInstanceUID"].astype(str).tolist(),
            max_workers=args.scan_workers,
        )
    else:
        meta_df = discover_series_with_patient_ids(data_root, max_workers=args.scan_workers)

    df = labels_df.merge(meta_df, on="SeriesInstanceUID", how="inner")

    train_df = pd.read_csv(splits_dir / "train_split.csv")
    val_df = pd.read_csv(splits_dir / "val_split.csv")

    print(f"Total valid dataset samples (labels intersect with folders): {len(df)}")
    print(f"Train/Val (from split files): {len(train_df)}/{len(val_df)}")

    out_size = (args.depth, args.height, args.width)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "cache_volumes")
    train_ds = AneurysmVolumeDataset(train_df, out_size, cache_dir=cache_dir)
    val_ds = AneurysmVolumeDataset(val_df, out_size, cache_dir=cache_dir)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=False,
    )

    model = build_model(dropout=args.dropout, use_pretrained=args.pretrained).to(device)
    pos_weight = compute_pos_weight(train_df).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler(device="cuda", enabled=device.type == "cuda")

    history = []
    best_val_loss = float("inf")
    best_model_path = out_dir / "best_model.pt"
    log_path = out_dir / "model_performance_los.txt"
    if not log_path.exists():
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("epoch\t\ttrain_loss\t\ttrain_acc_any\t\tval_loss\t\tval_acc_any\t\tval_p_any\t\tval_r_any\t\tval_f1_any\t\tval_auc_any\n")

    no_improve = 0
    prev_val_loss = None
    prev_val_strict = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        train_any_correct = 0
        train_any_total = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for x, y, _ in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            epoch_losses.append(loss.item())
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                any_idx = LABEL_COLS.index("Aneurysm Present")
                y_true_any = y[:, any_idx] >= 0.5
                y_pred_any = probs[:, any_idx] >= args.threshold
                train_any_correct += int((y_pred_any == y_true_any).sum().item())
                train_any_total += int(y_true_any.numel())
            pbar.set_postfix(loss=float(np.mean(epoch_losses)))

        scheduler.step()

        train_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        train_acc_any = float(train_any_correct / train_any_total) if train_any_total > 0 else float("nan")
        val_metrics = evaluate(model, val_loader, criterion, device, threshold=args.threshold)
        print(
            f"E{epoch}\tTL={train_loss:.6f}\tTA={train_acc_any:.6f}\n"
            f"\tVL={val_metrics['loss']:.6f}\tVA={val_metrics['acc_any']:.6f}\t"
            f"P_any={val_metrics['p_any']:.6f}\tR_any={val_metrics['r_any']:.6f}\t"
            f"F1_any={val_metrics['f1_any']:.6f}\tAUC_any={val_metrics['auc_any']}\n\n"
        )

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                f"{epoch}\t\t{train_loss:.8f}\t\t{train_acc_any:.8f}\t\t{val_metrics['loss']:.8f}\t\t"
                f"{val_metrics['acc_any']:.8f}\t\t{val_metrics['p_any']:.8f}\t\t{val_metrics['r_any']:.8f}\t\t"
                f"{val_metrics['f1_any']:.8f}\t\t{val_metrics['auc_any']}\n"
            )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc_any": train_acc_any,
            "val_loss": val_metrics["loss"],
            "val_acc_any": val_metrics["acc_any"],
            "val_p_any": val_metrics["p_any"],
            "val_r_any": val_metrics["r_any"],
            "val_f1_any": val_metrics["f1_any"],
            "val_auc_any": val_metrics["auc_any"],
        }
        history.append(row)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(model.state_dict(), best_model_path)

        if prev_val_loss is None or prev_val_strict is None:
            no_improve = 0
        else:
            is_loss_worse = val_metrics["loss"] > prev_val_loss
            is_strict_worse = val_metrics["acc_any"] < prev_val_strict
            if is_loss_worse and is_strict_worse:
                no_improve += 1
            else:
                no_improve = 0

        prev_val_loss = float(val_metrics["loss"])
        prev_val_strict = float(val_metrics["acc_any"])

        if no_improve >= 3:
            print(f"Early stop: val_loss and val_acc_any both worse than previous epoch for {no_improve} epochs (patience=3).")
            break

    if best_model_path.exists():
        try:
            state_dict = torch.load(best_model_path, map_location=device, weights_only=True)
        except TypeError:
            state_dict = torch.load(best_model_path, map_location=device)
        model.load_state_dict(state_dict)

    final_val_metrics = evaluate(model, val_loader, criterion, device, threshold=args.threshold)
    print(
        f"Final Val loss={final_val_metrics['loss']:.6f}, Final Val acc_any={final_val_metrics['acc_any']:.6f}, "
        f"Final Val P_any={final_val_metrics['p_any']:.6f}, Final Val R_any={final_val_metrics['r_any']:.6f}, "
        f"Final Val F1_any={final_val_metrics['f1_any']:.6f}, Final Val AUC_any={final_val_metrics['auc_any']}"
    )

    summary = {
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "total_samples": int(len(df)),
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "best_val_loss": float(best_val_loss),
        "final_val_loss": float(final_val_metrics["loss"]),
        "final_val_acc_any": float(final_val_metrics["acc_any"]),
        "final_val_p_any": float(final_val_metrics["p_any"]),
        "final_val_r_any": float(final_val_metrics["r_any"]),
        "final_val_f1_any": float(final_val_metrics["f1_any"]),
        "final_val_auc_any": float(final_val_metrics["auc_any"]) if not np.isnan(final_val_metrics["auc_any"]) else None,
        "history": history,
        "args": vars(args),
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and test 3D ResNet-18 for aneurysm multi-label classification.")
    parser.add_argument("--data-root", type=str, default="D:/DLP_dataset/dataset")
    parser.add_argument("--train-csv", type=str, default="D:/DLP_dataset/dataset_csv/train.csv")
    parser.add_argument("--output-dir", type=str, default="D:/DLP_dataset/output_records/outputs_3dresnet18")
    parser.add_argument("--splits-dir", type=str, default="D:/DLP_dataset/dataset_process")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--split-only", action="store_true", help="Only generate train/val/test split CSVs, no training.")
    parser.add_argument("--depth", type=int, default=64)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scan-workers", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=0, help="For quick debug. 0 means use all samples.")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even when CUDA is available.")
    parser.add_argument("--cache-dir", type=str, default="", help="Directory for caching preprocessed volumes.")
    parser.add_argument("--threshold", type=float, default=0.2, help="Threshold for converting probabilities to binary predictions when computing metrics.")
    parser.add_argument("--min-pos", type=int, default=0, help="Min positive (Aneurysm Present==1) samples in val and test. 0 disables.")
    parser.add_argument("--split-max-tries", type=int, default=200, help="Max attempts for constrained group split.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
