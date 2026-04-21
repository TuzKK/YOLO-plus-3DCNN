# RSNA Intracranial Aneurysm Detection - Baseline Plan

## 0. Tips & Details
- **关于两个 CSV 文件行数不同的理解（重点）**：
  - `train.csv` 是**样本级（Series级）主标签表**：一行对应一个 `SeriesInstanceUID`，记录该 3D 样本的 14 维分类标签（0/1）。
  - `train_localizers.csv` 是**切片级（SOP级）辅助定位表**：一行对应某个切片上的一个 `(x, y)` 定位点，用于辅助 ROI/检测任务，而不是主分类标签来源。
  - 因此，`train_localizers.csv` 的总行数通常**不等于** `train.csv` 的阳性样本数；同一个阳性样本可能在多个切片上都有定位点，会在 `train_localizers.csv` 出现多行。
  - 经验校验规则：`train_localizers.csv` 中的 **唯一 `SeriesInstanceUID` 数量** 应与 `train.csv` 的阳性样本数（至少一个标签为1）一致或非常接近。
  - 在本项目当前统计中：`train.csv` 阳性样本数为 `1863`，`train_localizers.csv` 总行数为 `2254`，但其唯一 `SeriesInstanceUID` 数也为 `1863`，这与上述逻辑一致。

## 1. 任务定义 (Task Definition)
- **任务目标**: 识别脑血管DICOM影像中是否存在动脉瘤，并定位其在13个不同脑血管区域的具体位置。
- **任务类型**: 多标签二分类问题 (Multi-label Binary Classification)。
- **标签说明**: 共有 14 个目标标签。其中 1 个是总体是否存在动脉瘤 (`any`)，另外 13 个是具体的血管位置。每个标签独立进行 0 或 1 的二分类预测。

## 2. 样本定义与数据划分 (Sample Definition & Data Splitting)
- **单个样本定义**: 
  - 一个完整的 3D 样本（即输入给 3D ResNet-18 的一个数据点）是由同一个 **序列（`SeriesInstanceUID`）** 下的所有 2D DICOM 切片按空间顺序堆叠而成的。
  - **澄清患者与样本的关系**：DICOM 中的 `PatientID` 代表患者本人。一个患者（`PatientID`）在医院可能做过多次扫描，从而产生多个不同的扫描序列（`SeriesInstanceUID`）。因此，决定哪些 `.dcm` 文件拼成**同一个 3D 样本**的唯一标准是 `SeriesInstanceUID`，而**不是** `PatientID`。
  - **如何确定哪些 `.dcm` 文件属于同一个样本？**：
    - **千万不要**通过文件名（通常是 `SOPInstanceUID`，即切片ID）去 Kaggle 提供的 `train_localizers.csv` 中查找对应的序列 ID。因为 CSV 表格中只记录了带有动脉瘤（阳性）的切片，大量的健康样本/切片在表格中是不存在的。
    - **正确的做法**：直接读取 `.dcm` 文件内部的元数据（Metadata）。在 Python 代码中，使用 `pydicom.dcmread("文件路径")` 打开文件，然后直接提取 `ds.SeriesInstanceUID` 属性。只要提取出的这个 ID 相同，就说明这些文件属于同一个 3D 样本，将它们归入同一个列表即可。
  - **切勿**将单个 2D DICOM 切片作为一个独立样本，也**切勿**将同一个患者的所有不同序列（如果有的话）强行混在一起拼成一个样本。
  - **如何获取该 3D 样本的分类标签 (Label)？**：
    - 当你通过提取出的 `SeriesInstanceUID` 拼装好一个 3D 样本后，你需要拿着这个 `SeriesInstanceUID` 去 **`train.csv`**（注意：不是 `train_localizers.csv`）中查找对应的行。
    - `train.csv` 中记录了全局所有样本的分类标签。查找到对应行后，读取后面的 14 个数字（0 或 1），这就是当前 3D 样本用于训练的 `Y` 值。
  - **`train_localizers.csv` 与 `SOPInstanceUID` 的作用（辅助定位）**：
    - `train_localizers.csv` 中不仅有 `SeriesInstanceUID`，还有 `SOPInstanceUID`（切片 ID）。它的唯一作用是用于**精确定位 2D 切片上的 `(x, y)` 坐标**。
    - 当我们需要使用辅助坐标（比如训练 YOLO）时，由于一个 3D 序列包含几百张切片，仅靠 `SeriesInstanceUID` 无法得知坐标是在哪一层。此时，我们需要用 `SOPInstanceUID` 去匹配具体的那个 `.dcm` 文件，从而将 `(x, y)` 坐标准确地绘制在那张特定的 2D 图像上。它**不能**用来获取那 14 个分类标签。
- **数据划分 (Data Split)**:
  - 划分 Train/Validation 集时，必须在 **患者（`PatientID`）** 或 **序列（`SeriesInstanceUID`）** 级别进行。
  - 为达到最高级别的防泄露安全，强烈推荐按 `PatientID` 划分（确保同一个人的所有扫描序列都在同一个集里，不会一部分在训练集一部分在验证集）。
  - 当前本地小数据阶段不单独保留 test set：按 `PatientID` 做分组划分，将数据按 `7:3` 分成 Train/Val；需要最终评估时再单独留出测试集。
  - 绝不能在 `SOPInstanceUID`（切片）级别划分，以防止**数据泄露 (Data Leakage)**。

## 3. 数据预处理 (Data Preprocessing)
由于每个 `SeriesInstanceUID` 包含的 2D 切片数量不同，导致原始 3D 数据的深度（Z轴）不一致，无法直接输入到 CNN。
- **切片读取与堆叠**: 将同一个 Series 下的所有 DICOM 切片读取，并根据 DICOM metadata 中的空间位置信息进行排序和堆叠，形成 `(Z, H, W)` 维度的 3D 矩阵。
- **像素值标准化**: 将 DICOM 的像素值（HU值）裁剪到针对脑血管的特定窗宽窗位，并归一化到 `[0, 1]` 之间。
- **3D 尺寸统一 (3D Resize)**: 
  - 采用 **3D 三线性插值 (Trilinear Interpolation)** 将不同深度的 3D 矩阵缩放为固定的维度输入（例如 `(D, H, W) = (192, 192, 192)` 或其他适合显存的尺寸）。
  - 参考实现：使用 PyTorch 的 `torch.nn.functional.interpolate(..., mode='trilinear', align_corners=False)` 或 `scipy.ndimage.zoom`。

### 3.1 具体实现细节（落地到本项目代码）
- **DICOM 序列识别**：每个样本以 `SeriesInstanceUID` 为单位，读取 `dataset/<SeriesInstanceUID>/` 下的所有 `.dcm`；标签来自 `train.csv` 同名行。
- **切片排序**：优先按 `ImagePositionPatient[2]`（Z 坐标）排序；若缺失则回退 `InstanceNumber`。
- **像素值还原**：对每张切片应用 `RescaleSlope/RescaleIntercept`：`pixel = pixel_array * slope + intercept`。
- **多模态归一化（关键）**：不同模态的像素强度物理含义不同，必须采用不同标准化策略，否则模型容易学到“模态差异”而不是动脉瘤信号。
  - **CT 系列（CT/CTA/CCTA）**：固定窗裁剪 `[-100, 600]`，再线性归一化到 `[0, 1]`。
  - **MR 系列（MRA、MRI T2、MRI T1post 等）**：使用每个 volume 的百分位裁剪（推荐 `p1–p99`），再归一化到 `[0, 1]`。
- **统一体数据尺寸**：将 `(Z, H, W)` resize 到固定 `(D, H, W)`（例如 `64×128×128`），插值方式 `trilinear`。
- **缓存加速**：首次解码+归一化+resize 后将结果缓存到磁盘（`cache_dir`），后续 epoch 直接读取缓存，避免重复解码 DICOM。

### 3.2 当前本地子集的 Modality 分布（用于解释训练稳定性）
基于当前 `dataset/` 目录下可用的 60 个 `SeriesInstanceUID`（与 `train.csv` 交集一致）：
- `MRA`: 28
- `CTA`: 20
- `MRI T2`: 11
- `MRI T1post`: 1

### 3.3 更合适的处理策略（在小数据/多模态时更稳）
- **策略 A：先只用单一模态跑 baseline（推荐优先尝试）**
  - 例如先筛选 `Modality == CTA`（或 `CT/CTA/CCTA` 合并）训练，减少模态分布差异带来的噪声。
  - 优点：训练更稳定、收敛更快；缺点：可用样本数减少。
- **策略 B：按模态分开训练，再做集成**
  - 分别训练 `CTA` 模型、`MRA` 模型、`MRI` 模型（或 MR 细分），推理时按样本模态选择对应模型；或对多模态样本做加权集成。
  - 优点：每个模型面对更一致的数据分布；缺点：工程复杂度更高。
- **策略 C：模态条件归一化/条件网络**
  - 将 `Modality` 编码为 one-hot/embedding，用于选择不同归一化参数或调制网络（例如 FiLM/Conditional BatchNorm 思路）。
  - 优点：单模型覆盖多模态；缺点：小数据时仍可能不稳，且需要额外实现。

## 4. 模型架构 (Model Architecture)
本 Baseline 方案**不使用 YOLO 进行 ROI 裁剪**，直接将完整的脑部 3D 影像输入到 3D CNN 中。
- **骨干网络 (Backbone)**: 3D ResNet-18 (可使用 `timm_3d` 等库的 3D 实现)。
- **输入通道**: 1 通道 (灰度 3D 影像)。
- **输出层 (Head)**: 
  - 全连接层输出 14 个节点，对应 14 个类别。
  - **激活函数**: 必须使用 14 个独立的 **Sigmoid** 进行推理，**绝对不能使用 Softmax**。

## 5. 损失函数与评估 (Loss Function & Evaluation)
- **损失函数**: 
  - 使用带类别权重的二元交叉熵损失函数 **`BCEWithLogitsLoss`**（模型最后一层输出直接输入此函数，不需要显式调用 Sigmoid）。
  - **Class Weights**: 由于数据集中正样本（有动脉瘤）远少于负样本，必须在损失函数中引入正样本权重或类别权重，以缓解**类别极度不平衡**的问题。
 - **评估指标（训练日志与验证输出）**：
  - **P_any / R_any / F1_any**：只针对 `Aneurysm Present`（是否存在动脉瘤）这个标签，按阈值 0.5 将预测概率二值化后计算 Precision / Recall / F1。
  - **ROC-AUC（AUC_any）**：只针对 `Aneurysm Present` 标签，使用预测概率计算 ROC-AUC（当验证集/测试集中该标签同时存在 0 和 1 时才可计算）。
  - **Acc_any（是否存在动脉瘤的样本正确率）**：将 `Aneurysm Present==1` 视为正样本，将“14 个标签全为 0”的样本视为负样本；只要求 `Aneurysm Present` 这一列预测与标签一致即计为该样本正确，用于计算准确率（不再要求 14 个标签全部预测正确）。

### 5.1 本项目的调参与日志口径（落地到训练脚本）
- **为何进度条显示 26/26 而不是 52**：`tqdm` 显示的是 step 数；当 `batch_size=2` 且训练集样本数为 52 时，step 数为 `52/2=26`。
- **学习率与 Dropout（稳定性优先的默认值）**：将 `lr` 从 `2e-4` 降到 `1e-4`，将 `dropout` 从 `0.3` 增到 `0.5`。
- **Early Stop 判定（基于相邻 epoch）**：当验证集 `val_loss` 与 `val_strict_correct_rate` 相比上一 epoch 均变差时，计为 1 次“无改进”；连续 3 次触发 Early Stop（`patience=3`）。
- **训练报告输出分隔符**：控制台与 `model_performance_los.txt` 的列间分隔符使用两个 tab（`\t\t`），便于直接粘贴到表格软件分列。

## 6. 备用优化方向 (Fallback / Future Improvements)
如果 Baseline 的效果没有达到预期，说明背景区域过大或目标太小导致特征提取困难，届时再采取以下策略：
- 利用 `train_localizers.csv` 提供的辅助 `(x, y)` 坐标，训练 2D/3D 检测模型（如 YOLO）或分割模型。
- 先自动寻找并截取 ROI（血管主要区域），再将 ROI 输入到当前的 3D ResNet-18 中进行分类。
