# data_distribution

## 全量标签分布（train.csv）

- 样本数（Series）：4348
- 有至少一个 label 为 1 的样本数：1863
- 所有 label 均为 0 的样本数：2485

## 当前划分数据分布（splits_73）

统计口径：对每个样本，将 14 个标签做按行求和，若 `sum(labels)>0` 记为“有 label 为 1”，否则为“全 0”。
*注：这里的统计以 `Aneurysm Present` 字段（阳性）为参考对齐。当前不单独保留 test set，按 `7:3` 划分 Train/Val。*

| split | n | 有 label 为 1 (Aneurysm Present) | 全 0 (Negative) |
|---|---:|---:|---:|
| train | 52 | 20 | 32 |
| val | 23 | 9 | 14 |
