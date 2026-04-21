# addition

## 新增实现细节

1. 数据划分策略  
- 按 `PatientID` 做分组划分，避免同一患者样本泄露到不同集合。  
- 两段式 `GroupShuffleSplit` 实现近似 `7:2:1`：  
  - 先切出 `10%` 测试集；  
  - 再从剩余 `90%` 中切出 `22.22%` 作为验证集（即总量约 `20%`）。  

2. 3D ResNet-18 架构适配  
- 使用 `torchvision.models.video.r3d_18` 作为 3D ResNet-18 主干。  
- 将首层卷积从 3 通道改为 1 通道，权重由原始 RGB 权重按通道均值初始化。  
- 分类头改为 `Dropout + Linear(14)`，输出 14 维多标签 logits。  

3. 损失函数与不平衡处理  
- 使用 `BCEWithLogitsLoss`。  
- 基于训练集统计计算 `pos_weight = neg / pos`，并对极端值进行裁剪（`[1, 100]`）以提升训练稳定性。  

4. 训练稳定性增强（正则化与优化）  
- 优化器：`AdamW`（含 `weight_decay`，L2 正则化）。  
- 学习率调度：`CosineAnnealingLR`。  
- 梯度裁剪：`clip_grad_norm_`（默认 `1.0`）。  
- 分类头 Dropout 默认 `0.3`。  

5. 3D 预处理流程  
- 每个 `SeriesInstanceUID` 下读取并排序全部 DICOM 切片（优先按 `ImagePositionPatient`，回退 `InstanceNumber`）。  
- 兼容“单文件多帧 3D DICOM”和“多文件 2D 切片序列”两类序列结构。  
- 执行 `RescaleSlope/RescaleIntercept` 像素还原。  
- 强度归一化：  
  - CT/CTA/CCTA：固定窗 `[-100, 600]`；  
  - 其他模态：`p1-p99` 百分位裁剪。  
- 使用 `trilinear` 将体数据统一到固定尺寸（默认 `64x128x128`）。  

6. 训练产物  
- 脚本会输出：  
  - `train_split.csv / val_split.csv / test_split.csv`  
  - `best_model.pt`  
  - `metrics.json`（训练历史与测试指标）
  - `model_performance_los.txt`（逐 epoch 的 train/val loss 与 accuracy）

7. 训练终止条件（Early Stop）  
- 训练最多跑到 `--epochs` 指定的上限。  
- Early Stop 改为 `patience=3`：当验证集 `val_loss` 连续 3 个 epoch 都没有优于历史最优值（`best_val_loss`）时提前停止训练，并保留历史最优的 `best_model.pt`。

8. Accuracy 计算口径变更  
- 以“样本”为单位计算 accuracy：对单个样本而言，只有当 14 个标签全部预测正确（按阈值 0.5 二值化后逐位相等）才记为 1，否则为 0。最终 accuracy 为所有样本的平均值。

9. 最大训练轮数  
- 最大训练 epoch 设为 20（默认 `--epochs 20`）。

10. 训练加速（缓存）  
- 为了避免每个 epoch 都重复解码 DICOM 并重采样，新增了体数据缓存：首次读取后将“归一化 + resize 后的 volume”落盘到 `cache_dir`，后续 epoch 直接读取缓存。

11. 划分约束（保证 val/test 有足够阳性样本）  
- 在保持按 `PatientID` 分组与 `7:2:1` 比例的前提下，增加约束：验证集与测试集的 `Aneurysm Present==1` 阳性样本数均不少于 `N`。  
- 划分同时对 `PatientID` 做分组，并对 `Aneurysm Present`（按患者取 max）做分层抽样，使 positive 样本比例在 train/val/test 中更接近一致。  
- 实现方式：在不同随机种子下重复执行“分组 + 分层”划分，直到满足约束或达到最大尝试次数（`split_max_tries`）。  
- 默认 `N=0`（不启用该约束），可通过 `--min-pos` 调整；若数据子集过小导致约束不可满足，会选择“最接近约束”的划分并打印 warning。

12. YOLO ROI 训练标签构造（点标注 xy → 检测框 wh）  
- `train_localizers.csv` 只有点坐标 `(x, y)`，为了训练 YOLO 检测模型，需要将点扩成一个检测框。  
- 当前实现采用“固定像素尺度的正方形框”启发式：对每张 2D 切片，读取其像素尺寸 `(W, H)`，令  
  - `box_size = round(0.125 * min(W, H))`  
  - 并裁剪到 `[32, 96]` 像素范围：`box_size = clamp(box_size, 32, 96)`  
  - 最终得到 `w=h=box_size`（像素单位），以点 `(x, y)` 为中心生成正方形 `xyxy` 框并裁剪到图像边界。  
- 再将像素框换算为 YOLO 所需的归一化格式：`x_center/W, y_center/H, w/W, h/H`。  
