import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from train_3d_resnet18 import (
    AneurysmVolumeDataset,
    LABEL_COLS,
    build_model,
    discover_series_with_patient_ids_subset,
    seed_everything,
    select_device,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer a split using best_model.pt and write outcome markdown (Aneurysm Present only).")
    parser.add_argument("--data-root", type=str, default="D:/DLP_dataset/dataset")
    parser.add_argument("--splits-dir", type=str, default="D:/DLP_dataset/dataset_process")
    parser.add_argument("--output-dir", type=str, default="D:/DLP_dataset/output_records/outputs_3dresnet18")
    parser.add_argument("--model-path", type=str, default="D:/DLP_dataset/models/resnet18_best_model.pt")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--outcome-md", type=str, default="", help="Default: D:/DLP_dataset/my_log/<split>_outcome.md")
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--depth", type=int, default=64)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--scan-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--cache-dir", type=str, default="", help="Directory for caching preprocessed volumes.")
    parser.add_argument("--dropout", type=float, default=0.5)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = select_device(force_cpu=args.cpu)

    out_dir = Path(args.output_dir)
    model_path = Path(args.model_path) if args.model_path else (out_dir / "best_model.pt")
    splits_dir = Path(args.splits_dir)

    split_name = str(args.split)
    split_csv_path = splits_dir / f"{split_name}_split.csv"
    df = pd.read_csv(split_csv_path)
    if "series_path" not in df.columns:
        data_root = Path(args.data_root)
        meta_df = discover_series_with_patient_ids_subset(
            data_root,
            series_uids=df["SeriesInstanceUID"].astype(str).tolist(),
            max_workers=args.scan_workers,
        )
        df = df.merge(meta_df, on="SeriesInstanceUID", how="left")

    out_size = (args.depth, args.height, args.width)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "cache_volumes")
    ds = AneurysmVolumeDataset(df, out_size, cache_dir=cache_dir)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=False,
    )

    model = build_model(dropout=args.dropout, use_pretrained=False).to(device)
    if not model_path.exists():
        raise RuntimeError(f"Model not found: {model_path}")

    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    any_idx = LABEL_COLS.index("Aneurysm Present")
    records = []

    with torch.no_grad():
        for x, y, sids in tqdm(loader, desc=f"Infer {split_name}"):
            x = x.to(device, non_blocking=True)
            logits = model(x)
            probs = torch.sigmoid(logits)[:, any_idx].detach().cpu().numpy()

            y_true_any = y[:, any_idx].detach().cpu().numpy().astype(np.int64, copy=False)
            y_pred_any = (probs >= float(args.threshold)).astype(np.int64, copy=False)

            for sid, yt, yp, pr in zip(sids, y_true_any, y_pred_any, probs):
                records.append((str(sid), int(yt), int(yp), float(pr)))

    out_path = Path(args.outcome_md) if args.outcome_md else Path(f"D:/DLP_dataset/my_log/{split_name}_outcome.md")
    lines = []
    title = "训练集推理结果（仅 Aneurysm Present）" if split_name == "train" else "验证集推理结果（仅 Aneurysm Present）"
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"- 使用模型：`{model_path}`")
    lines.append(f"- 阈值：`{args.threshold}`")
    lines.append(f"- 样本数：`{len(records)}`")

    y_true = np.asarray([r[1] for r in records], dtype=np.int64)
    y_pred = np.asarray([r[2] for r in records], dtype=np.int64)
    correct = int(np.sum(y_true == y_pred))
    acc = (correct / len(records)) if len(records) else float("nan")
    lines.append(f"- Acc_any：`{correct}/{len(records)}` = `{acc:.6f}`")
    lines.append("")
    lines.append("| SeriesInstanceUID | Label(Present) | Pred(Present) | Prob(Present) |")
    lines.append("|---|---:|---:|---:|")
    for sid, yt, yp, pr in records:
        lines.append(f"| {sid} | {yt} | {yp} | {pr:.6f} |")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
