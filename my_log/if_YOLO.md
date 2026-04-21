# 2D影像切片ROI定位方法分析

## 概述
本分析基于`referenced_code.ipynb`文件，描述了如何从多个DICOM文件构成的样本中找到2D影像切片进行ROI（感兴趣区域）定位的方法。

## 核心思路

### 1. 3D体积数据预处理
- **输入**: 多个DICOM文件构成的3D医学影像数据
- **重采样**: 将体积数据重采样为各向同性间距（1mm×1mm×1mm）
- **归一化**: 
  - CT影像：使用Hounsfield单位归一化（-100到600）
  - 其他模态：使用百分位数归一化（1%到99%）

### 2. 2D切片选择策略

#### 2.1 三平面切片提取
根据影像的扫描平面（轴位axial、冠状位coronal、矢状位sagittal），从3D体积中提取两个关键2D切片：

##### 2.1.1 “影切”到底怎么做（从一堆2D DICOM到任意平面2D图）
先澄清两个层次：

- **原始数据层**：一个样本（一个Series）通常由很多个2D DICOM切片构成，每个`.dcm`是一张轴位/冠状位/矢状位的二维图（也可能是一个multiframe DICOM，在一个文件里包含很多帧二维图）。
- **算法输入层**：代码会先把这些2D切片按空间顺序堆叠成一个3D数组`vol`，形状为`(Z, H, W)`。之后所谓“做影切”，是在这个3D数组上取切面。

在`vol(Z,H,W)`上取2D切片有两类：

- **取“轴位切片”**：固定一个`z`，得到`vol[z, :, :]`。这类切片在“每个`.dcm`就是一个轴位切片”的数据里，确实可以对应到某一张具体的`.dcm`（例如“中间那张”）。
- **取“冠状/矢状切面”**：固定一个`y`或`x`，得到`vol[:, y, :]`或`vol[:, :, x]`。这两类切面一般无法对应某一张具体的`.dcm`文件，它们本质上是“把每个`z`对应的2D切片取一行/一列，然后沿`z`方向拼起来”，得到一个新的2D横截面图。

因此你可以这样理解：本方法里 YOLO 用的两张2D图，通常属于第二类（`vol[:, y_mid, :]` 和 `vol[:, :, x_mid]`），它们依赖“全体2D DICOM切片堆叠后的3D体”才能生成，而不是从单个`.dcm`直接拿出来的。

**轴位扫描（axial）:**
- 冠状面切片：沿Y轴中点提取（axis1）
- 矢状面切片：沿X轴中点提取（axis2）

**冠状位扫描（coronal）:**
- 轴位切片：沿Z轴中点提取（axis0）
- 矢状面切片：沿X轴中点提取（axis2）

**矢状位扫描（sagittal）:**
- 轴位切片：沿Z轴中点提取（axis0）
- 冠状面切片：沿Y轴中点提取（axis2）

#### 2.2 切片提取函数
```python
def get_mid_slice(imgs, plane, modality, pixel_spacing):
    # 1. 重采样到各向同性间距
    imgs_resized = resample_zyx(imgs.copy(), spacing=pixel_spacing, new_spacing=(1., 1., 1.), order=1)
    
    # 2. 归一化处理
    if modality == 'CT':
        imgs_resized = value_normalize(imgs_resized, -100, 600)
    else:
        imgs_resized = pct_normalize(imgs_resized, 1, 99)
    
    # 3. 提取中位切片
    Z, H, W = imgs_resized.shape
    z_mid, h_mid, w_mid = Z // 2, H // 2, W // 2
    
    # 4. 根据扫描平面返回两个正交切片
    if plane == 'axial':
        return (imgs_resized[:, h_mid, :], "axis1"), (imgs_resized[:, :, w_mid], "axis2")
```

### 3. YOLO检测与ROI定位

#### 3.1 双切片检测策略
对每个3D体积，提取两个正交2D切片，分别进行YOLO检测：

```python
def get_roi_from_yolo(vol, row_dict):
    # 获取两个正交切片
    det_data_0, det_data_1 = get_mid_slice(vol, plane, modality, pixel_spacing)
    
    yolo_preds = []
    for det_data, axis in [det_data_0, det_data_1]:
        img = det_data
        # YOLO检测
        pred = predict_ensemble_single_image(MODELS_YOLO, cv2.cvtColor(img, cv2.COLOR_GRAY2RGB),
                                           conf=0.2, iou=0.7, imgsz=320, ...)
        yolo_preds.append((pred, axis))
    
    # 将2D检测结果转换为3D ROI坐标
    coords_mm = bbox_coords(yolo_preds, plane)
    return coords_mm
```

#### 3.2 多模型集成检测
- 使用多个YOLO模型进行集成预测
- 应用加权框融合（Weighted Boxes Fusion, WBF）算法合并多个模型的检测结果
- 参数设置：
  - 置信度阈值：0.2
  - IoU阈值：0.7
  - 图像尺寸：320×320
  - 集成IoU阈值：0.55

#### 3.3 2D到3D坐标转换
将从两个正交2D切片获得的边界框坐标转换为3D ROI坐标：

```python
def bbox_coords(yolo_preds, plane):
    # 收集两个切片的检测结果
    for pred, axis in yolo_preds:
        if len(pred['scores']) > 0:
            x1, y1, x2, y2 = pred['boxes'][0]
            # 根据平面和轴方向分类坐标
            if plane=='axial' and axis=='axis2':
                zs_min.append(y1)  # Z轴范围
                zs_max.append(y2)
                ys_min.append(x1)  # Y轴范围
                ys_max.append(x2)
            # ... 其他平面和轴的组合
    
    # 计算平均坐标
    z_min_mean = np.nanmean(zs_min)
    z_max_mean = np.nanmean(zs_max)
    y_min_mean = np.nanmean(ys_min)
    y_max_mean = np.nanmean(ys_max)
    x_min_mean = np.nanmean(xs_min)
    x_max_mean = np.nanmean(xs_max)
    
    return {'x1_mm': x_min_mean, 'x2_mm': x_max_mean,
            'y1_mm': y_min_mean, 'y2_mm': y_max_mean,
            'z1_mm': z_min_mean, 'z2_mm': z_max_mean}
```

#### 3.4 2D输入预处理与尺寸统一（YOLO侧）
参考代码的做法是将“输入统一”的工作拆成两步：

- **强度/尺度（在生成切面时完成）**：先把3D体数据按spacing重采样到各向同性`(1mm,1mm,1mm)`，再做窗口/百分位归一化并转换为`uint8(0..255)`灰度图。
- **尺寸/形状（在YOLO内部完成）**：推理时传入任意大小的2D图，YOLO使用`imgsz=320`进行自动缩放/letterbox，从而统一网络输入分辨率。

因此在训练/推理管线层面，你通常不需要自己手写复杂的resize逻辑；只要保证：

- 输入是合理的2D灰度图（或3通道图），数值范围与训练阶段一致（常见是`uint8 0..255`或`float 0..1`）。
- 通道数匹配：最简单做法是把灰度复制成3通道（例如`GRAY->RGB`）；或者改模型第一层支持1通道（但这会影响加载预训练权重与训练配置）。

#### 3.5 训练YOLO时的标签(x,y)映射（尤其存在上/下采样时）
如果你只有`train_localizers.csv`提供的点标注`(x,y)`，又对图像做了任何会改变像素坐标系的预处理（例如：重采样、resize、letterbox、裁剪），则标签必须做一致的几何变换，否则训练会错位。

常见两类情况：

- **你不离线改图，只把原始2D切片交给YOLO训练框架处理**：如果使用Ultralytics自带的数据加载与增强（包含resize/letterbox/仿射等），你提供的标签以“原图坐标系”为准即可，框架会在每次增强时同步变换标签。
- **你离线生成了新图（例如窗口化+重采样到固定大小，再保存PNG/JPG）**：你必须在离线阶段就把`(x,y)`从原图映射到新图坐标，并写成YOLO所需的标注格式（通常是归一化后的`x_center,y_center,w,h`）。

一个可直接落地的映射参考（以原图尺寸`(W,H)`，目标尺寸`(W',H')`为例）：

- **纯resize（无padding）**：
  - `x' = x * (W'/W)`
  - `y' = y * (H'/H)`
- **letterbox到正方形S×S（YOLO常用）**：
  - `r = min(S/W, S/H)`
  - `newW = W*r, newH = H*r`
  - `padX = (S-newW)/2, padY = (S-newH)/2`
  - `x' = x*r + padX, y' = y*r + padY`

点标注训练检测框时，通常需要把点扩成一个框（例如固定像素半径，或按固定mm半径换算成像素半径）；该框的宽高也应按同一`r`进行缩放，并在letterbox时只做平移不做额外缩放。

### 4. ROI坐标恢复
将基于1mm间距的坐标转换回原始影像的物理坐标：

```python
def restore_coordinates_zyx(row):
    # 获取原始间距
    nsz = float(row['z_spacing'])  # Z轴间距
    ps = row['PixelSpacing']      # XY平面间距
    nsy, nsx = float(ps[0]), float(ps[1])
    
    # 坐标缩放
    zz, zy, zx = 1.0 / nsz, 1.0 / nsy, 1.0 / nsx
    
    return {'x1': row['x1_mm'] * zx, 'x2': row['x2_mm'] * zx,
            'y1': row['y1_mm'] * zy, 'y2': row['y2_mm'] * zy,
            'z1': row['z1_mm'] * zz, 'z2': row['z2_mm'] * zz}
```

## 技术优势

1. **多平面信息融合**: 通过两个正交切片提供更全面的解剖结构信息
2. **鲁棒性**: 多模型集成和WBF算法提高检测准确性
3. **自适应性**: 根据扫描平面自动调整切片提取策略
4. **物理坐标一致性**: 确保ROI坐标与原始DICOM数据的物理空间对齐

## 潜在问题

- **训练-推理视角不一致（域偏移）**：若YOLO仅使用“原始2D DICOM切片 + 对应label”训练，而推理阶段输入包含由3D体数据重切得到的冠状/矢状2D平面（例如`vol[:, y_mid, :]`、`vol[:, :, x_mid]`），则模型可能因视角、形态统计与分辨率分布变化而出现明显性能下降。
- **直接泛化风险高**：原始切片方向学到的特征并不必然可迁移到MPR重切平面，尤其在小目标（如动脉瘤）定位任务中，召回率和框定位稳定性可能显著变差。
- **尺寸与坐标系不一致**：MPR平面图像尺寸常与`SOPInstanceUID`对应原始DICOM切片尺寸不同，且坐标语义不同；若无严格几何映射与标签重建，训练或验证结果可能失真。
- **建议**：若计划在MPR平面推理，应额外构建对应平面的训练标签（2D点/框从原始SOP坐标经3D几何映射到目标平面），或改用3D检测/关键点方法降低跨视角偏移影响。

## 应用场景

该方法特别适用于：
- 颅内动脉瘤检测的ROI定位
- 其他需要精确3D ROI定位的医学影像分析任务
- 多模态医学影像（CT、MRI等）的自动化处理

通过结合深度学习目标检测和传统医学影像处理技术，该方法实现了从3D医学影像数据中准确定位感兴趣区域的自动化流程。
