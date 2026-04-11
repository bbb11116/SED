# 使用开源语义边缘检测模型训练自己的数据集指南

## 概述

本指南介绍如何使用修改后的 CASENet、DFF 和 Top_Down 模型来训练你自己的单类别语义边缘检测数据集。

## 一、准备工作

### 1. 数据集格式要求

你的数据集需要满足以下格式：

- **图像尺寸**: 1200×1600（或其他任意尺寸，代码会自动处理）
- **标签格式**: 
  - 背景像素值 = 0（黑色）
  - 边缘像素值 = 255（白色）
  - 单通道灰度图

### 2. 目录结构

```
your_dataset/
├── images/          # 存放训练和测试图片
│   ├── train/
│   │   ├── img1.png
│   │   ├── img2.png
│   │   └── ...
│   └── val/
│       ├── img1.png
│       └── ...
├── labels/          # 存放对应的标签图
│   ├── train/
│   │   ├── img1.png
│   │   ├── img2.png
│   │   └── ...
│   └── val/
│       ├── img1.png
│       └── ...
└── image_train.lst  # 训练文件列表
└── image_val.lst    # 验证文件列表
```

### 3. 创建文件列表

文件列表格式与 `image_train.lst` 相同，支持两种格式：

**格式 1: JSON 列表格式**
```json
[["images/train/img1.png", "labels/train/img1.png"], 
 ["images/train/img2.png", "labels/train/img2.png"]]
```

**格式 2: 每行一条记录**
```
images/train/img1.png labels/train/img1.png
images/train/img2.png labels/train/img2.png
```

## 二、模型说明

已修改的三个模型都支持单类别边缘检测：

1. **CASENet** (`casenet_single.py`): 多尺度特征融合的边缘检测网络
2. **DFF** (`dff_single.py`): 动态特征融合网络
3. **Top_Down** (`topdown_single.py`): 带有 OCR 模块的自上而下网络

所有模型输出都是经过 sigmoid 激活的概率值（0-1 之间）。

## 三、训练步骤

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练命令

#### 使用 CASENet 模型训练：

```bash
export PROJ_DIR=/workspace
python sedtools/train_single_class.py \
    --root_dir /path/to/your_dataset \
    --flist_train image_train.lst \
    --flist_val image_val.lst \
    --model_name casenet \
    --backbone convnext \
    --base_lr 1e-4 \
    --batch_size 4 \
    --crop_size 512 \
    --num_iters 50000 \
    --save_dir save_disk/casenet_mydata \
    --pre_model /path/to/pretrained_backbone.pth
```

#### 使用 DFF 模型训练：

```bash
export PROJ_DIR=/workspace
python sedtools/train_single_class.py \
    --root_dir /path/to/your_dataset \
    --flist_train image_train.lst \
    --flist_val image_val.lst \
    --model_name dff \
    --backbone convnext \
    --base_lr 1e-4 \
    --batch_size 4 \
    --crop_size 512 \
    --num_iters 50000 \
    --save_dir save_disk/dff_mydata \
    --pre_model /path/to/pretrained_backbone.pth
```

#### 使用 Top_Down 模型训练：

```bash
export PROJ_DIR=/workspace
python sedtools/train_single_class.py \
    --root_dir /path/to/your_dataset \
    --flist_train image_train.lst \
    --flist_val image_val.lst \
    --model_name top_down \
    --backbone convnext \
    --base_lr 1e-4 \
    --batch_size 4 \
    --crop_size 512 \
    --num_iters 50000 \
    --save_dir save_disk/topdown_mydata \
    --pre_model /path/to/pretrained_backbone.pth
```

### 3. 重要参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model_name` | casenet | 模型选择：casenet/dff/top_down |
| `--backbone` | convnext | 骨干网络 |
| `--root_dir` | - | 数据集根目录 |
| `--flist_train` | image_train.lst | 训练文件列表 |
| `--flist_val` | image_val.lst | 验证文件列表 |
| `--base_lr` | 1e-4 | 基础学习率 |
| `--batch_size` | 4 | 批次大小 |
| `--crop_size` | 512 | 裁剪尺寸 |
| `--num_iters` | 50000 | 总迭代次数 |
| `--pos_weight` | 10.0 | 正样本权重（边缘像素通常较少） |
| `--use_combined_loss` | False | 使用 BCE+Dice 组合损失 |
| `--save_dir` | save_disk/edge_detection | 模型保存目录 |
| `--pre_model` | None | 预训练骨干网络路径 |
| `--iters_val` | 2000 | 验证间隔 |
| `--iters_save` | 5000 | 保存检查点间隔 |

## 四、推理/预测

训练完成后，使用以下命令进行推理：

### 单张图片推理：

```bash
python sedtools/inference_single_class.py \
    --model_name casenet \
    --backbone convnext \
    --checkpoint save_disk/casenet_mydata/model_best.pth \
    --image /path/to/test_image.png \
    --output /path/to/output_edge.png
```

### 批量推理（使用文件列表）：

```bash
python sedtools/inference_single_class.py \
    --model_name casenet \
    --backbone convnext \
    --checkpoint save_disk/casenet_mydata/model_best.pth \
    --root_dir /path/to/your_dataset \
    --flist test_images.lst \
    --output /path/to/output_directory
```

### 推理输出说明：

- 输出为概率图，经过 sigmoid 激活（0-1 之间）
- 保存时乘以 255，得到 0-255 的灰度值
- 值越大表示边缘可能性越高

## 五、训练技巧

### 1. 处理类别不平衡

边缘像素通常远少于背景像素，可以通过以下方式处理：

- 增加 `--pos_weight` 参数（默认 10.0），给边缘像素更高权重
- 使用 `--use_combined_loss` 启用 BCE+Dice 组合损失

### 2. 数据增强

当前实现包含：
- 随机水平翻转
- 随机垂直翻转
- 随机裁剪

### 3. 学习率调整

- 初始学习率建议：1e-4
- 如果使用较大的 batch size，可以适当增加学习率
- 使用余弦退火策略自动调整

### 4. 骨干网络选择

支持的骨干网络：
- `convnext` (推荐)
- `resnet101`
- `swin_base`, `swin_small`, `swin_tiny`
- `vit_det` 等

## 六、常见问题

### Q1: 训练时显存不足怎么办？
- 减小 `--batch_size`
- 减小 `--crop_size`
- 使用梯度累积（需要修改代码）

### Q2: 边缘检测结果太模糊？
- 增加训练迭代次数
- 调整 `--pos_weight` 参数
- 尝试不同的模型架构

### Q3: 如何评估模型效果？
可以使用以下指标：
- Precision/Recall/F1-score
- ODS (Optimal Dataset Scale)
- OIS (Optimal Image Scale)

## 七、完整示例

假设你的数据集在 `/data/my_edges/` 目录下：

```bash
# 1. 准备数据
cd /data/my_edges/
ls images/train/*.png > tmp.txt
ls labels/train/*.png > tmp2.txt
paste tmp.txt tmp2.txt > image_train.lst

# 2. 开始训练
export PROJ_DIR=/workspace
python /workspace/sedtools/train_single_class.py \
    --root_dir /data/my_edges \
    --flist_train image_train.lst \
    --flist_val image_val.lst \
    --model_name casenet \
    --backbone convnext \
    --base_lr 1e-4 \
    --batch_size 4 \
    --crop_size 512 \
    --num_iters 50000 \
    --save_dir /workspace/save_disk/my_casenet \
    --pre_model /workspace/ckpt/convnextv2_base_22k_384_ema.pt

# 3. 推理测试
python /workspace/sedtools/inference_single_class.py \
    --model_name casenet \
    --backbone convnext \
    --checkpoint /workspace/save_disk/my_casenet/model_best.pth \
    --image /data/my_edges/images/test/sample.png \
    --output /workspace/results/sample_edge.png
```

祝你训练顺利！
