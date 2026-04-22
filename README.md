# DLP_dataset：YOLO ROI → 3D ResNet-18（动脉瘤 Presence）

本项目面向 RSNA Intracranial Aneurysm Detection 数据的一个本地实验工程：使用 2D YOLO 在 3D DICOM 序列中粗定位 ROI，再将 ROI 裁剪后的 3D 体数据输入 3D ResNet-18，对 `Aneurysm Present`（是否存在动脉瘤）进行分类推理，并输出逐样本结果。

## 目录结构

- `dataset/`：影像数据（按 `SeriesInstanceUID/` 存放 `.dcm`）  `--ignored`
- `dataset_csv/`：官方/整理后的 CSV（如 `train.csv`、`train_localizers.csv`）  `--ignored`
- `dataset_process/`：本地可用样本的划分文件（如 `train_split.csv`、`val_split.csv`）
- `related_codes/`：训练与推理代码、YOLO 工程
- `models/`：训练得到的权重文件（如 ResNet 与 YOLO best）  `--ignored`
- `my_log/`：规划文档、流程总结、评估/推理输出等 Markdown 记录

## 快速理解项目：重要文件

下面这些文件是理解本项目“做了什么、怎么做、效果如何、还缺什么”的最短路径（只做索引说明，不展开细节）。

- [plan.md](file:///d:/DLP_dataset/my_log/plan.md)
  - 路径：`d:\DLP_dataset\my_log\plan.md`
  - 内容：任务定义、样本/划分原则、预处理、模型与训练/评估口径的总体规划。

- [total_sum.md](file:///d:/DLP_dataset/my_log/total_sum.md)
  - 路径：`d:\DLP_dataset\my_log\total_sum.md`
  - 内容：端到端流程总结（YOLO 数据构造、ROI 检测、3D 预处理、联合推理与回退策略、产物说明）。

- [combined_model_outcome.md](file:///d:/DLP_dataset/my_log/combined_model_outcome.md)
  - 路径：`d:\DLP_dataset\my_log\combined_model_outcome.md`
  - 内容：YOLO+3D ResNet 联合推理在验证集上的逐样本输出（label/pred/prob），用于快速查看实际效果与错误样本。

- [dificiency_and_prosperitys.md](file:///d:/DLP_dataset/my_log/dificiency_and_prosperitys.md)
  - 路径：`d:\DLP_dataset\my_log\dificiency_and_prosperitys.md`
  - 内容：当前主要不足与后续优先工作（如数据量、ROI 标注完整度、域偏移与评估口径等）。

## 流程示意图（学术图）

- `images_outcome/pipeline_overview.svg`：流程总览（矢量图，适合论文/汇报插图）
- `images_outcome/pipeline_example.png`：单切片示例（YOLO ROI → ROI crop → 二分类输出）

## 代码入口（概览）

- `related_codes/train_3d_resnet18.py`：3D ResNet-18 训练入口
- `related_codes/infer_val.py`：3D ResNet-18 对 train/val 的独立推理输出
- `related_codes/infer_combined_val.py`：YOLO ROI → 3D 裁剪 → ResNet 的联合推理输出
- `related_codes/YOLO_4_ROI/`：YOLO 数据准备、训练与评估脚本及产物目录
