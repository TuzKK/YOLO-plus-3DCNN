# 总流程总结（YOLO ROI → 3D ResNet-18 分类）

## 目标
- 使用 2D YOLO 检测器在 3D DICOM 序列中找到 ROI 的大致位置（中心点），用于指导 3D 裁剪。
- 使用 3D ResNet-18 对裁剪后的 3D ROI 进行 `Aneurysm Present`（是否存在动脉瘤）分类推理，并输出每个样本的 `label/pred/prob`。

## 数据与文件
- 影像数据根目录：`D:\DLP_dataset\dataset\<SeriesInstanceUID>\*.dcm`
- 训练/验证划分：`D:\DLP_dataset\dataset_process\train_split.csv`、`D:\DLP_dataset\dataset_process\val_split.csv`
- YOLO 点标注：`D:\DLP_dataset\dataset_csv\train_localizers.csv`（字段：`SeriesInstanceUID, SOPInstanceUID, coordinates(x,y), location`）
- YOLO 模型：`D:\DLP_dataset\models\yolov8n_roi_best.pt`
- 3D ResNet-18 模型：`D:\DLP_dataset\models\resnet18_best_model.pt`
- YOLO 验证集评估输出：`D:\DLP_dataset\my_log\yolo_outcome.md`
- 3D ResNet-18 单模型验证集逐样本输出：`D:\DLP_dataset\my_log\val_outcome.md`
- YOLO+3D 联合推理逐样本输出（阈值 0.15）：`D:\DLP_dataset\my_log\combined_model_outcome.md`

## A. YOLO（ROI 检测）数据预处理与标签构造

### A1. 样本选择与正负样本构造
- 以 `dataset_process/train_split.csv`、`val_split.csv` 为样本全集（Series 级）。
- 正样本来源：`train_localizers.csv` 中能匹配到的 `(SeriesInstanceUID, SOPInstanceUID)` 行。
  - 每一行对应一个“在某张切片上的 ROI 点坐标 `(x,y)`”。
  - 训练时以该 `SOPInstanceUID` 对应的那张 2D DICOM 切片作为一张训练图片。
- 负样本来源：对 `Aneurysm Present==0` 的 series，抽取该 series 的“中间切片”（mid slice）作为负样本图片，并写空 label（无框）。

### A2. 2D 图像归一化（生成 YOLO 输入 PNG）
- 读取 DICOM 像素（含 `RescaleSlope/RescaleIntercept` 还原），得到 2D 灰度图。
- 强度归一化：
  - CT/CTA/CCTA：固定窗 `[-100, 600]` → 归一化到 `[0,1]`
  - 其他：`p1–p99` 百分位裁剪 → 归一化到 `[0,1]`
- 转为 `uint8(0..255)` 并保存为 `.png`（YOLO 训练/验证图片）。

### A3. 由点标注 (x,y) 生成检测框 (w,h)
- `train_localizers.csv` 只有点坐标 `(x, y)`，YOLO 检测任务需要 bbox。
- 当前采用“点→固定像素尺度正方形框”的启发式：
  - 读取图片尺寸 `(W,H)`
  - `box_size = round(0.125 * min(W,H))`，并裁剪到 `[32, 96]` 像素
  - 以 `(x,y)` 为中心构造 `w=h=box_size` 的正方形框（裁剪到图像边界）
  - 转成 YOLO 标签格式：`class x_center/W y_center/H w/W h/H`
- 说明：该 `w/h` 是人为设定的“训练用框尺度”，不是原始标注提供的真实 ROI 边界。

## B. YOLO 推理（从 3D 序列中找 ROI）

### B1. YOLO 如何在 3D 序列上使用
- 对一个 3D series，读取并堆叠为 `vol_raw(Z,H,W)`（真实体数据，未 resize）。
- 在 `Z` 轴上抽取若干张 2D 切片（默认均匀取 `--yolo-slices=9` 张）。
- 对每张 2D 切片：
  - 做与训练一致的归一化 → `uint8`
  - 灰度复制成 3 通道（`H×W×3`），送入 YOLO 推理
- 在所有候选切片的预测中，选择“最高置信度 bbox”的中心点作为 ROI 中心：
  - `center_zyx = (z_index, y_center, x_center)`

### B2. 如果 YOLO 没检测到 ROI，如何处理
- 若所有抽样切片都没有预测框（无 ROI）：
  - 退化为“用 volume 的几何中心”作为裁剪中心：`(Z//2, H//2, W//2)`
- 若该 series 的 DICOM 像素解码失败：
  - 联合推理脚本会回退读取 3D ResNet-18 的缓存 volume：`output_records/outputs_3dresnet18/cache_volumes/<SeriesInstanceUID>.npz`
  - 这种情况下无法做 YOLO ROI 裁剪，实际等价于“用 3D 模型的 baseline 输入”（归一化+resize 后的完整体数据）。

## C. 3D ResNet-18（分类）预处理与推理

### C1. 3D 输入预处理（与训练一致）
- 读取 3D volume（来自 DICOM 堆叠或缓存）。
- 强度归一化：
  - CT/CTA/CCTA：`[-100,600]` 窗口裁剪并归一化
  - 其他：`p1–p99` 百分位裁剪并归一化
- 3D resize：使用 `trilinear` 插值统一到固定输入大小 `D×H×W`（默认 `64×128×128`）。

### C2. YOLO→3D 的“ROI 裁剪”是如何做的
- 若得到 YOLO ROI 中心 `center_zyx`：
  - 先在归一化后的 `vol(Z,H,W)` 上以 `center_zyx` 为中心裁剪一个 `64×128×128` 的子块（越界用 0 填充）。
  - 再做一次 `trilinear` resize 到同样的 `64×128×128`（保证张量形状稳定）。
- 若没有 ROI（YOLO 无检出）：使用 volume 中心裁剪同样大小的子块。

### C3. 输出与阈值
- 3D 模型输出 `Aneurysm Present` 的概率 `Prob(Present)=sigmoid(logit_any)`。
- 通过阈值（当前联合推理默认 `0.15`）得到二值预测：
  - `Pred(Present) = 1 if prob >= threshold else 0`
- 逐样本输出字段与 `val_outcome.md` 一致：
  - `SeriesInstanceUID | Label(Present) | Pred(Present) | Prob(Present)`

## D. 结果与评估产物

### D1. YOLO 检测器评估（ROI 是否命中）
- `yolo_outcome.md` 使用图片级 TP/FP/FN/TN + IoU 匹配判定（当前 `iou_match=0.1` 属于“粗命中”口径）。

### D2. 3D 分类器评估（Presence）
- `val_outcome.md`：只用 3D ResNet-18（不裁 ROI 或按其默认输入方式）对 val 集推理输出。
- `outcome.md`：YOLO 先给中心点，再裁 ROI 送 3D ResNet-18 的联合推理输出。
- 评价口径：仅看 `Aneurysm Present` 的 `Acc_any`（预测是否与标签一致），不要求 14 维全对。

## E. 当前实现与参考思路的差异（简要）
- `if_YOLO.md` / `referenced_code.ipynb` 的思路强调“从 3D 里取两个正交 2D 切面（MPR）融合确定 ROI”。
- 当前联合推理实现为了与现有点标注闭环一致，采用的是：
  - 以 SOP 对应的 2D 切片训练 YOLO
  - 推理时在 Z 轴上抽取多张轴位切片找 ROI 中心（不是两张 MPR 切面融合）
- 若要完全复现参考思路，需要额外实现：把 SOP 点标注通过几何映射投影到 MPR 平面，并构造 MPR 训练数据与标签。
