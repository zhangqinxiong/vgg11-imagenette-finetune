# VGG11 ImageNette 微调

使用 PyTorch + `timm` 在 ImageNette 数据集上对 VGG11 进行全参数微调。

## 项目结构

```
vgg/
├── train_vgg.py      # 训练脚本
├── README.md          # 本文件
├── .gitignore         # Git 忽略规则
├── output/            # 模型检查点输出目录
│   ├── best_model.pth         # 验证集最佳模型权重
│   └── checkpoint_latest.pth  # 最新检查点（含优化器状态，可恢复训练）
└── logs/              # TensorBoard 日志目录
```

## 环境要求

- Python >= 3.8
- PyTorch >= 2.0
- torchvision
- timm >= 0.9.0
- tensorboard

安装依赖：

```bash
pip install torch torchvision timm tensorboard
```

## 数据集

[ImageNette](https://github.com/fastai/imagenette) 是 ImageNet 的一个 10 类子集，包含以下类别：

| 编号 | 类别（原始 ImageNet ID） | 中文描述     |
|------|--------------------------|--------------|
| 0    | n01440764                | 金鱼         |
| 1    | n02102040                | 英国激飞猎犬 |
| 2    | n02979186                | 磁带播放器   |
| 3    | n03000684                | 链锯         |
| 4    | n03028079                | 教堂         |
| 5    | n03394916                | 法国号       |
| 6    | n03417042                | 垃圾车       |
| 7    | n03425413                | 煤气泵       |
| 8    | n03445777                | 高尔夫球杆   |
| 9    | n03888257                | 降落伞       |

数据集结构：

```
ImageNette/
├── train/
│   ├── n01440764/
│   ├── n02102040/
│   └── ...
└── val/
    ├── n01440764/
    ├── n02102040/
    └── ...
```

如果数据集不存在，脚本会自动从 `s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz` 下载并解压。

## 模型

[VGG11](https://arxiv.org/abs/1409.1556) 是 VGG 系列中最小的模型，由 5 个卷积块和 3 个全连接层组成，总参数量约 1.28 亿。

## 超参数配置

| 参数           | 值    | 说明                                    |
|----------------|-------|-----------------------------------------|
| EPOCHS         | 50    | 总训练轮数                              |
| WARMUP_EPOCHS  | 3     | 线性预热轮数                            |
| LR             | 5e-5  | 基础学习率                              |
| WEIGHT_DECAY   | 0.01  | AdamW 权重衰减系数                      |
| BATCH_SIZE     | 64    | 批大小                                  |
| OPTIMIZER      | AdamW | 带解耦权重衰减的 Adam                   |
| SCHEDULER      | Cosine| 余弦退火调度                            |
| AMP            | FP16  | 混合精度训练                            |

### 学习率调度

- **前 3 个 epoch（预热阶段）**：学习率从 `1e-6` 线性增长到 `5e-5`
- **后 47 个 epoch（余弦退火阶段）**：学习率从 `5e-5` 余弦衰减到 `1e-6`

## 使用方法

### 训练

```bash
python train_vgg.py
```

训练过程输出示例：

```
Epoch 1/50 | Batch 0/147 | Loss: 2.3098 | Acc: 0.2031 | LR: 1.00e-06
Epoch 1/50 | Train Loss: 1.9008 Acc: 0.4187 | Val Loss: 1.0811 Acc: 0.8219 | LR: 1.00e-06
Saved best model with acc: 0.8219
...
Epoch 50/50 | Train Loss: 0.1417 Acc: 0.9557 | Val Loss: 0.0544 Acc: 0.9829 | LR: 1.00e-06
Training completed. Best val acc: 0.9832
```

### TensorBoard 可视化

```bash
tensorboard --logdir /home/ivi/zqx/vgg/logs --port 6006
```

然后在浏览器中打开 `http://localhost:6006`，可查看以下曲线：

- **Loss/train** 和 **Loss/val**：训练/验证损失曲线
- **Acc/train** 和 **Acc/val**：训练/验证准确率曲线
- **LR**：学习率变化曲线

### 检查点恢复训练

```python
checkpoint = torch.load("output/checkpoint_latest.pth")
model.load_state_dict(checkpoint["state_dict"])
optimizer.load_state_dict(checkpoint["optimizer"])
start_epoch = checkpoint["epoch"]
```

## 训练结果

在 ImageNette 数据集上使用 VGG11 微调约 50 epoch 后，验证准确率可达 **98% 以上**。

典型结果：

| Epoch | Train Acc | Val Acc |
|-------|-----------|---------|
| 1     | 41.87%    | 82.19%  |
| 10    | 92.24%    | 96.87%  |
| 25    | 94.30%    | 97.76%  |
| 38    | 95.14%    | **98.32%** (best) |
| 50    | 95.57%    | 98.29%  |

## 参考资料

- [Very Deep Convolutional Networks for Large-Scale Image Recognition (VGG)](https://arxiv.org/abs/1409.1556)
- [timm: PyTorch Image Models](https://github.com/huggingface/pytorch-image-models)
- [ImageNette](https://github.com/fastai/imagenette)
- [AdamW: Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
