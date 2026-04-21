import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pydicom
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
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

def group_split_73(
    df: pd.DataFrame,
    seed: int,
    min_val_pos: int = 0,
    max_tries: int = 200,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    def _split_once(s: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
        base = (
            df[["PatientID", "Aneurysm Present"]]
            .copy()
            .assign(PatientID=lambda x: x["PatientID"].astype(str))
        )
        patient_max = base.groupby("PatientID", as_index=True)["Aneurysm Present"].max().fillna(0).astype(int)
        patient_ids = patient_max.index.to_numpy()
        y = patient_max.to_numpy()

        if np.unique(y).shape[0] < 2 or patient_ids.shape[0] < 2:
            groups = df["PatientID"].astype(str).values
            idx = np.arange(len(df))
            gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=s)
            train_idx, val_idx = next(gss.split(idx, groups=groups))
            train_df = df.iloc[train_idx].reset_index(drop=True)
            val_df = df.iloc[val_idx].reset_index(drop=True)
            return train_df, val_df

        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=s)
        train_pat_idx, val_pat_idx = next(sss.split(patient_ids, y))
        train_pats = set(patient_ids[train_pat_idx].tolist())
        val_pats = set(patient_ids[val_pat_idx].tolist())

        train_df = df[df["PatientID"].astype(str).isin(train_pats)].reset_index(drop=True)
        val_df = df[df["PatientID"].astype(str).isin(val_pats)].reset_index(drop=True)
        return train_df, val_df

    def _pos_count(d: pd.DataFrame) -> int:
        if "Aneurysm Present" not in d.columns or len(d) == 0:
            return 0
        return int(pd.to_numeric(d["Aneurysm Present"], errors="coerce").fillna(0).astype(int).sum())

    if min_val_pos <= 0:
        return _split_once(seed)

    best = None
    best_score = -1
    for i in range(max_tries):
        tr, va = _split_once(seed + 17 * i)
        va_pos = _pos_count(va)
        score = min(va_pos, min_val_pos)
        if score > best_score:
            best = (tr, va, va_pos)
            best_score = score
        if va_pos >= min_val_pos:
            return tr, va

    if best is None:
        return _split_once(seed)

    tr, va, va_pos = best
    print(
        f"Warning: unable to satisfy min positives constraint after {max_tries} tries. "
        f"Got val_pos={va_pos}, requested val_pos>={min_val_pos}."
    )
    return tr, va

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="D:/DLP_dataset/dataset")
    parser.add_argument("--train-csv", type=str, default="D:/DLP_dataset/dataset_csv/train.csv")
    parser.add_argument("--output-dir", type=str, default="D:/DLP_dataset/dataset_process")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scan-workers", type=int, default=8)
    parser.add_argument("--min-pos", type=int, default=0)
    parser.add_argument("--split-max-tries", type=int, default=200)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    train_csv = Path(args.train_csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading labels from {train_csv}...")
    labels_df = pd.read_csv(train_csv)
    
    print(f"Scanning dataset in {data_root}...")
    meta_df = discover_series_with_patient_ids(data_root, max_workers=args.scan_workers)
    
    # Merge available datasets with labels
    df = labels_df.merge(meta_df, on="SeriesInstanceUID", how="inner")
    print(f"Matched {len(df)} samples between labels and physical dataset folders.")

    min_val_pos = int(args.min_pos) if args.min_pos is not None else 0
    train_df, val_df = group_split_73(
        df,
        seed=args.seed,
        min_val_pos=min_val_pos,
        max_tries=int(args.split_max_tries),
    )

    train_df.to_csv(out_dir / "train_split.csv", index=False)
    val_df.to_csv(out_dir / "val_split.csv", index=False)

    print(f"Total samples: {len(df)}")
    print(f"Train/Val: {len(train_df)}/{len(val_df)}")
    print(
        "Ratios:",
        f"{len(train_df)/len(df):.4f}",
        f"{len(val_df)/len(df):.4f}",
    )
    
    def _pos_count(d: pd.DataFrame) -> int:
        if "Aneurysm Present" not in d.columns or len(d) == 0:
            return 0
        return int(pd.to_numeric(d["Aneurysm Present"], errors="coerce").fillna(0).astype(int).sum())
        
    print(f"Aneurysm Present (Positives) in Train: {_pos_count(train_df)}")
    print(f"Aneurysm Present (Positives) in Val: {_pos_count(val_df)}")
    print("Splits successfully saved.")

if __name__ == "__main__":
    main()
