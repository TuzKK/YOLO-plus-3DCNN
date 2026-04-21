import argparse
import os
from pathlib import Path

from prepare_dataset import build_yolo_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8n for ROI detection using train_localizers point labels.")
    parser.add_argument("--dataset-root", type=str, default="D:/DLP_dataset/dataset")
    parser.add_argument("--dataset-process", type=str, default="D:/DLP_dataset/dataset_process")
    parser.add_argument("--localizers-csv", type=str, default="D:/DLP_dataset/dataset_csv/train_localizers.csv")
    parser.add_argument("--project-dir", type=str, default="D:/DLP_dataset/YOLO_4_ROI")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    dataset_process = Path(args.dataset_process)
    localizers_csv = Path(args.localizers_csv)
    project_dir = Path(args.project_dir)

    os.environ["YOLO_CONFIG_DIR"] = str((project_dir / ".ultralytics").resolve())

    paths, stats = build_yolo_dataset(
        dataset_root=dataset_root,
        dataset_process_dir=dataset_process,
        localizers_csv=localizers_csv,
        out_project_dir=project_dir,
    )

    print("YOLO dataset prepared:", paths.root)
    print("Stats:", stats)

    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(paths.data_yaml),
        epochs=int(args.epochs),
        imgsz=int(args.imgsz),
        batch=int(args.batch),
        seed=int(args.seed),
        device=str(args.device),
        project=str(project_dir / "runs"),
        name="roi_yolov8n",
        exist_ok=True,
        pretrained=True,
        close_mosaic=10,
    )

    run_dir = Path(getattr(results, "save_dir", project_dir / "runs" / "roi_yolov8n"))
    best_pt = run_dir / "weights" / "best.pt"
    if best_pt.exists():
        dst = project_dir / "best.pt"
        dst.write_bytes(best_pt.read_bytes())
        print("Saved best model to:", dst)
    else:
        print("Warning: best.pt not found at", best_pt)


if __name__ == "__main__":
    main()
