"""
VGG11 全参数微调训练脚本（ImageNette 数据集）

功能：
- 使用 timm 库加载 VGG11 预训练模型
- 在 ImageNette（10 类 ImageNet 子集）上进行全参数微调
- 支持 AMP 混合精度训练加速
- Cosine 余弦退火学习率 + Warmup 预热
- 自动下载数据集（如果本地不存在）
- TensorBoard 可视化训练指标
"""

import os
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets
from timm.data import create_loader, resolve_data_config
from timm.models import create_model
from timm.optim import create_optimizer_v2
from timm.scheduler import CosineLRScheduler

# ======================== 超参数配置 ========================

DATASET_PATH = "/home/ivi/zqx/ImageNette"   # 数据集路径
OUTPUT_DIR = "/home/ivi/zqx/vgg/output"     # 模型保存路径
LOG_DIR = "/home/ivi/zqx/vgg/logs"          # TensorBoard 日志路径
NUM_CLASSES = 10                            # ImageNette 类别数
EPOCHS = 50                                 # 总训练轮数
WARMUP_EPOCHS = 3                           # 预热轮数（前3轮线性增长 LR）
LR = 5e-5                                   # 基础学习率
WEIGHT_DECAY = 0.01                         # AdamW 权重衰减系数
BATCH_SIZE = 64                             # 批大小
NUM_WORKERS = 8                             # 数据加载线程数

# ======================== 数据集自动下载 ========================

if not os.path.exists(DATASET_PATH):
    print("ImageNette not found, downloading...")
    import tarfile
    from urllib.request import urlretrieve
    url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz"
    tmp = "/tmp/imagenette2.tgz"
    urlretrieve(url, tmp)
    with tarfile.open(tmp, "r:gz") as tar:
        tar.extractall(os.path.dirname(DATASET_PATH))
    os.rename(os.path.join(os.path.dirname(DATASET_PATH), "imagenette2"), DATASET_PATH)
    os.remove(tmp)
    print("Downloaded and extracted ImageNette")

# ======================== 设备 ========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ======================== TensorBoard ========================

writer = SummaryWriter(log_dir=LOG_DIR)

# ======================== 模型 ========================

# VGG11: VGG 系列中最小的模型，包含 5 个卷积 block + 3 个全连接层
# pretrained=True 加载 ImageNet 预训练权重
model = create_model("vgg11", pretrained=True, num_classes=NUM_CLASSES)
model.to(device)
print(f"Model: vgg11, params: {sum(p.numel() for p in model.parameters()):,}")

# ======================== 数据集 & 数据加载器 ========================

# ImageFolder 自动按目录结构加载图片，子目录名即为类别名
dataset_train = datasets.ImageFolder(root=os.path.join(DATASET_PATH, "train"))
dataset_val = datasets.ImageFolder(root=os.path.join(DATASET_PATH, "val"))

# 从模型预训练配置中解析出推荐的输入尺寸、均值、标准差等
config = resolve_data_config(model=model)
print(f"Data config: {config}")

# 训练数据加载器：带数据增强（RandomErase）、混合精度预读取
loader_train = create_loader(
    dataset_train,
    input_size=config["input_size"],
    batch_size=BATCH_SIZE,
    is_training=True,
    use_prefetcher=True,
    re_prob=0.25,
    re_mode="pixel",
    re_count=1,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)

# 验证数据加载器：只做 resize + center crop，不做增强
loader_val = create_loader(
    dataset_val,
    input_size=config["input_size"],
    batch_size=BATCH_SIZE,
    is_training=False,
    use_prefetcher=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
)

# ======================== 优化器 & 学习率调度器 ========================

# AdamW: 带解耦权重衰减的 Adam 优化器
optimizer = create_optimizer_v2(model, opt="adamw", lr=LR, weight_decay=WEIGHT_DECAY)

# warmup_steps:  前3个 epoch 线性从 1e-6 升到 LR
# 剩余 47 个 epoch 用余弦退火从 LR 衰减到 1e-6
warmup_steps = WARMUP_EPOCHS * len(loader_train)
total_steps = EPOCHS * len(loader_train)

scheduler = CosineLRScheduler(
    optimizer,
    t_initial=total_steps - warmup_steps,
    warmup_t=warmup_steps,
    warmup_lr_init=1e-6,
    lr_min=1e-6,
    cycle_limit=1,
    t_in_epochs=False,
)

# ======================== 混合精度 & 损失函数 ========================

# GradScaler: 对 loss 进行缩放，防止 AMP 下 FP16 梯度下溢
scaler = torch.amp.GradScaler("cuda")
criterion = nn.CrossEntropyLoss()

# ======================== 训练循环 ========================

best_acc1 = 0
global_step = 0

for epoch in range(EPOCHS):
    # ---- 训练阶段 ----
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(loader_train):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()

        # AMP 上下文：自动选择 FP16/FP32 减少显存和加速计算
        with torch.amp.autocast("cuda"):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step(global_step + 1)
        global_step += 1

        # 统计
        train_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += inputs.size(0)

        if batch_idx % 50 == 0:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"Epoch {epoch+1}/{EPOCHS} | Batch {batch_idx}/{len(loader_train)} | "
                  f"Loss: {loss.item():.4f} | Acc: {correct/total:.4f} | LR: {lr_now:.2e}")

    train_loss /= total
    train_acc = correct / total

    # ---- 验证阶段 ----
    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for inputs, targets in loader_val:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            val_loss += loss.item() * inputs.size(0)
            _, preds = outputs.max(1)
            val_correct += preds.eq(targets).sum().item()
            val_total += inputs.size(0)

    val_loss /= val_total
    val_acc = val_correct / val_total

    # ---- TensorBoard 记录 ----
    writer.add_scalar("Loss/train", train_loss, epoch)
    writer.add_scalar("Loss/val", val_loss, epoch)
    writer.add_scalar("Acc/train", train_acc, epoch)
    writer.add_scalar("Acc/val", val_acc, epoch)
    writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

    print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")

    # ---- 保存最佳模型（按验证准确率） ----
    if val_acc > best_acc1:
        best_acc1 = val_acc
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pth"))
        print(f"Saved best model with acc: {best_acc1:.4f}")

    # ---- 保存最新检查点（可恢复训练） ----
    torch.save({
        "epoch": epoch + 1,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_acc1": best_acc1,
    }, os.path.join(OUTPUT_DIR, "checkpoint_latest.pth"))

print(f"Training completed. Best val acc: {best_acc1:.4f}")
writer.close()
