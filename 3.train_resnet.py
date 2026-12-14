# -*- coding: utf-8 -*-
"""
3.train_resnet.py —— 图像分类训练（AlexNet / ResNet18 / ResNet50 对比 + ResNet50 三种训练模式）

功能：
    1) 模型对比：--model alexnet|resnet18|resnet50，可分别训练并打印准确率对比
    2) ResNet50 三种训练模式：
         --mode scratch    从零开始训练（不加载任何预训练权重）
         --mode pretrained 加载 ImageNet 预训练权重，仅微调分类头
         --mode finetune   加载 ImageNet 预训练权重，微调整个网络（较小 lr）
    3) checkpoint 保存 class_names + arch + mode，供所有界面脚本动态加载

运行示例：
    python 3.train_resnet.py --model resnet50 --mode scratch
    python 3.train_resnet.py --model resnet50 --mode pretrained
    python 3.train_resnet.py --model resnet50 --mode finetune
    python 3.train_resnet.py --model alexnet --mode pretrained
    python 3.train_resnet.py --model resnet18 --mode pretrained
    python 3.train_resnet.py --compare            # 依次跑三种架构并打印对比表

检查点：
    ./models/book_classification_model.pth      （教师/主模型，4、5、6、7 默认读取）
    ./models/book_<model>_<mode>.pth            （每次训练的独立备份）
    ./training_history.png                      （训练曲线）

注意：
    - Windows 下 num_workers=0，已固定。
    - 输入统一缩放 224×224，归一化用 ImageNet mean/std，训练/测试/推理完全一致。
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 规避 Anaconda base 环境 MKL/OpenMP 冲突
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms, models as tv_models
import matplotlib
matplotlib.use("Agg")  # 只保存图片，不弹窗
import matplotlib.pyplot as plt

# ===================== 统一配置 =====================
SPLIT_DIR = "./book_images_split"
MODELS_DIR = "./models"
MAIN_MODEL_PATH = os.path.join(MODELS_DIR, "book_classification_model.pth")
HISTORY_PNG = "training_history.png"

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
NUM_WORKERS = 0        # Windows 下必须为 0
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------- 数据加载（三级容错） ---------------------
def custom_image_loader(path):
    """强制转 RGB + 校验文件头，损坏图返回 None。"""
    try:
        from PIL import Image
        with open(path, "rb") as f:
            img = Image.open(f)
            img.convert("RGB").verify()   # 校验文件头
        with open(path, "rb") as f:
            img = Image.open(f)
            return img.convert("RGB")     # 重新打开并统一 3 通道
    except Exception as exc:
        print(f"  跳过损坏/无效图片：{path}（{exc}）")
        return None


class FilteredDataset(Dataset):
    """过滤掉 loader 返回 None 的脏样本。"""

    def __init__(self, raw_dataset, transform):
        self.samples = []
        self.transform = transform
        self.classes = raw_dataset.classes
        for idx in range(len(raw_dataset)):
            try:
                sample, target = raw_dataset[idx]
            except Exception:
                continue
            if sample is not None:
                self.samples.append((sample, target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img, target = self.samples[index]
        return self.transform(img), target


def build_dataloaders(batch_size):
    train_dir = os.path.join(SPLIT_DIR, "train")
    test_dir = os.path.join(SPLIT_DIR, "test")
    if not (os.path.isdir(train_dir) and os.path.isdir(test_dir)):
        print("[错误] 未找到划分后的数据集目录！请先运行 2.split_data.py")
        return None, None, None

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    raw_train = datasets.ImageFolder(train_dir, loader=custom_image_loader)
    raw_test = datasets.ImageFolder(test_dir, loader=custom_image_loader)
    class_names = raw_train.classes  # ImageFolder 按文件夹名 Unicode 排序

    if raw_train.classes != raw_test.classes:
        print("[错误] 训练集与测试集类别不一致！")
        return None, None, None

    train_ds = FilteredDataset(raw_train, train_transform)
    test_ds = FilteredDataset(raw_test, val_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=NUM_WORKERS)
    print(f"类别顺序（Unicode 排序）：{class_names}")
    print(f"有效样本：训练 {len(train_ds)} 张 | 测试 {len(test_ds)} 张")
    return train_loader, test_loader, class_names


# --------------------- 模型构建 ---------------------
def build_model(arch, num_classes, mode, device):
    """
    arch  : alexnet | resnet18 | resnet50
    mode  : scratch（从零） | pretrained（仅头） | finetune（全网络）
    """
    use_pretrained = mode in ("pretrained", "finetune")
    weights = "DEFAULT" if use_pretrained else None

    try:
        if arch == "alexnet":
            try:
                model = tv_models.alexnet(weights=weights)
            except TypeError:
                model = tv_models.alexnet(pretrained=use_pretrained)
            in_features = model.classifier[6].in_features
            model.classifier[6] = nn.Linear(in_features, num_classes)
        elif arch == "resnet18":
            try:
                model = tv_models.resnet18(weights=weights)
            except TypeError:
                model = tv_models.resnet18(pretrained=use_pretrained)
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, num_classes)
        elif arch == "resnet50":
            try:
                model = tv_models.resnet50(weights=weights)
            except TypeError:
                model = tv_models.resnet50(pretrained=use_pretrained)
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, num_classes)
        else:
            raise ValueError(f"未知架构：{arch}")
    except Exception as exc:
        print(f"[错误] 构建模型失败：{exc}")
        print("[提示] 预训练权重需要联网下载；若无法联网，请用 --mode scratch")
        raise

    # 训练策略
    if mode == "pretrained":
        # 冻结特征提取层，只训练分类头
        for param in model.parameters():
            param.requires_grad = False
        head = model.fc if arch.startswith("resnet") else model.classifier[6]
        for param in head.parameters():
            param.requires_grad = True
        print("训练策略：加载 ImageNet 预训练权重，冻结主干，仅微调分类头")
    elif mode == "finetune":
        # 全网络微调，主干用小学习率（在 build_optimizer 中分组）
        print("训练策略：加载 ImageNet 预训练权重，微调整个网络（主干 lr×0.1）")
    else:
        print("训练策略：从零开始训练（不加载预训练权重）")

    return model.to(device)


def build_optimizer(model, arch, mode, lr):
    if mode == "finetune":
        # 主干参数小学习率，分类头正常学习率
        head = model.fc if arch.startswith("resnet") else model.classifier[6]
        head_ids = set(id(p) for p in head.parameters())
        backbone = [p for p in model.parameters()
                    if p.requires_grad and id(p) not in head_ids]
        head_params = [p for p in head.parameters() if p.requires_grad]
        optimizer = torch.optim.SGD([
            {"params": backbone, "lr": lr * 0.1},
            {"params": head_params, "lr": lr},
        ], momentum=0.9, weight_decay=1e-4)
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable, lr=lr)
    return optimizer


# --------------------- 训练 / 评估 ---------------------
def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def train_one(arch, mode, epochs, batch_size, lr, save_backup=True):
    set_seed()
    device = get_device()
    print(f"\n使用计算设备：{device}")
    print(f"模型：{arch} | 模式：{mode} | 输入：{IMG_SIZE}×{IMG_SIZE}")

    train_loader, test_loader, class_names = build_dataloaders(batch_size)
    if train_loader is None:
        return None

    model = build_model(arch, len(class_names), mode, device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型结构：{arch}（总参数 {total_params:,}，可训练 {trainable_params:,}）")

    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, arch, mode, lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)

    history = {"train_acc": [], "test_acc": [], "train_loss": [], "test_loss": []}
    best_acc = 0.0

    print("\n开始训练模型...")
    for epoch in range(epochs):
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            run_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = run_loss / total
        train_acc = correct / total
        test_loss, test_acc = evaluate(model, test_loader, device, criterion)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(f"Epoch {epoch + 1:>3}/{epochs} | "
              f"训练 loss={train_loss:.4f} acc={train_acc:.4f} | "
              f"测试 loss={test_loss:.4f} acc={test_acc:.4f}")

        if test_acc > best_acc:
            best_acc = test_acc

    final_acc = history["test_acc"][-1]
    print(f"\n测试集最终准确率：{final_acc:.4f} ({final_acc * 100:.2f}%)  历史最优：{best_acc:.4f}")

    # 保存 checkpoint —— class_names 与 arch 必须一起存
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "arch": arch,
        "mode": mode,
        "num_classes": len(class_names),
        "img_size": IMG_SIZE,
        "final_accuracy": final_acc,
        "best_accuracy": best_acc,
        "epochs": epochs,
        "history": history,
    }
    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save(checkpoint, MAIN_MODEL_PATH)
    print(f"主模型已保存为：{MAIN_MODEL_PATH}")

    if save_backup:
        backup = os.path.join(MODELS_DIR, f"book_{arch}_{mode}.pth")
        torch.save(checkpoint, backup)
        print(f"独立备份已保存为：{backup}")

    plot_history(history, arch, mode)
    return final_acc


def plot_history(history, arch, mode):
    """保存训练曲线（Agg 后端，只写文件）。"""
    try:
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(history["train_acc"], label="train acc")
        plt.plot(history["test_acc"], label="test acc")
        plt.title(f"{arch}-{mode} accuracy")
        plt.xlabel("epoch")
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(history["train_loss"], label="train loss")
        plt.plot(history["test_loss"], label="test loss")
        plt.title(f"{arch}-{mode} loss")
        plt.xlabel("epoch")
        plt.legend()

        plt.tight_layout()
        plt.savefig(HISTORY_PNG, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"训练曲线已保存：{HISTORY_PNG}")
    except Exception as exc:
        print(f"[提示] 训练曲线保存失败：{exc}")


def compare_models(epochs, batch_size, lr):
    """模型对比：AlexNet / ResNet18 / ResNet50 各训练一次。"""
    print("\n" + "=" * 60)
    print("模型对比实验：AlexNet vs ResNet18 vs ResNet50")
    print("=" * 60)
    results = []
    for arch in ("alexnet", "resnet18", "resnet50"):
        acc = train_one(arch, "finetune", epochs, batch_size, lr, save_backup=True)
        results.append((arch, "finetune", acc))

    print("\n" + "=" * 60)
    print("========== 模型准确率对比 ==========")
    for arch, mode, acc in results:
        if acc is not None:
            print(f"  {arch:<10} | {mode:<10} | 测试准确率 {acc * 100:.2f}%")
    best = max((r for r in results if r[2] is not None), key=lambda x: x[2], default=None)
    if best:
        print(f"  最佳模型：{best[0]}（{best[2] * 100:.2f}%）")


def main():
    parser = argparse.ArgumentParser(description="ResNet/AlexNet 图像分类训练")
    parser.add_argument("--model", type=str, default="resnet50",
                        choices=["alexnet", "resnet18", "resnet50"],
                        help="网络架构（默认 resnet50）")
    parser.add_argument("--mode", type=str, default="finetune",
                        choices=["scratch", "pretrained", "finetune"],
                        help="训练模式（默认 finetune）")
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数（默认 20）")
    parser.add_argument("--batch-size", type=int, default=16, help="批大小（默认 16）")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率（默认 0.001）")
    parser.add_argument("--compare", action="store_true",
                        help="对比三种架构（忽略 --model，统一用 finetune 模式）")
    args = parser.parse_args()

    if args.compare:
        compare_models(args.epochs, args.batch_size, args.lr)
    else:
        train_one(args.model, args.mode, args.epochs, args.batch_size, args.lr)


if __name__ == "__main__":
    main()
