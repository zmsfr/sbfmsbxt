# -*- coding: utf-8 -*-
"""
6.distillation_resnet.py —— 知识蒸馏（教师 → 学生）

功能：
    - 教师：读取 ./models/book_classification_model.pth（主模型），冻结全部参数
    - 学生：与教师同架构，从零初始化，用蒸馏损失训练
    - checkpoint 保存 class_names + arch + 蒸馏超参

运行：
    python 6.distillation_resnet.py
    python 6.distillation_resnet.py --epochs 50 --temperature 2 --alpha 2.0

检查点：
    ./models/distilled_book_model.pth   （学生模型，7.ensemble_predictor.py 默认读取）

蒸馏损失：
    Loss = alpha * T^2 * KL(softmax(student/T) || softmax(teacher/T))
           + 1.0 * CrossEntropy(student, label)
    T 越大，软标签越平滑；乘 T^2 补偿梯度中的 1/T 尺度。
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 规避 Anaconda base 环境 MKL/OpenMP 冲突
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms, models as tv_models

# ===================== 统一配置 =====================
SPLIT_DIR = "./book_images_split"
MODELS_DIR = "./models"
TEACHER_PATH = os.path.join(MODELS_DIR, "book_classification_model.pth")
STUDENT_SAVE_PATH = os.path.join(MODELS_DIR, "distilled_book_model.pth")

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


# --------------------- 数据 ---------------------
def custom_image_loader(path):
    try:
        from PIL import Image
        with open(path, "rb") as f:
            Image.open(f).convert("RGB").verify()
        with open(path, "rb") as f:
            return Image.open(f).convert("RGB")
    except Exception as exc:
        print(f"  跳过损坏图片：{path}（{exc}）")
        return None


class FilteredDataset(Dataset):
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
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    raw_train = datasets.ImageFolder(os.path.join(SPLIT_DIR, "train"), loader=custom_image_loader)
    raw_test = datasets.ImageFolder(os.path.join(SPLIT_DIR, "test"), loader=custom_image_loader)
    train_ds = FilteredDataset(raw_train, train_transform)
    test_ds = FilteredDataset(raw_test, val_transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
    return train_loader, test_loader, raw_train.classes


# --------------------- 模型 ---------------------
def build_model(arch, num_classes, device, weights=None):
    """蒸馏脚本中的模型构建（结构与训练脚本一致）。"""
    if arch == "alexnet":
        model = tv_models.alexnet(weights=weights)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif arch == "resnet18":
        model = tv_models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "resnet50":
        model = tv_models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"未知架构：{arch}")
    return model.to(device)


def load_teacher(path, device):
    if not os.path.exists(path):
        print(f"[错误] 未找到教师模型：{path}\n请先运行 3.train_resnet.py")
        return None, None, None
    checkpoint = torch.load(path, map_location=device)
    class_names = checkpoint.get("class_names")
    arch = checkpoint.get("arch", "resnet50")
    model = build_model(arch, len(class_names), device, weights=None)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad = False   # 冻结教师
    print(f"教师模型加载成功：{arch} | 类别：{class_names}")
    return model, class_names, arch


# --------------------- 蒸馏损失 ---------------------
class DistillationLoss(nn.Module):
    def __init__(self, temperature=2.0, alpha=0.7):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.kl_div = nn.KLDivLoss(reduction="batchmean")
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, student_logits, teacher_logits, labels):
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        soft_loss = self.kl_div(student_soft, teacher_soft) * (self.temperature ** 2)
        hard_loss = self.ce_loss(student_logits, labels)
        total_loss = self.alpha * soft_loss + 1.0 * hard_loss
        return total_loss, soft_loss, hard_loss


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total


def main():
    parser = argparse.ArgumentParser(description="知识蒸馏训练学生模型")
    parser.add_argument("--epochs", type=int, default=50, help="蒸馏轮数（默认 50）")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=2.0, help="蒸馏温度 T（默认 2）")
    parser.add_argument("--alpha", type=float, default=0.7, help="软损失权重（默认 0.7）")
    args = parser.parse_args()

    set_seed()
    device = get_device()
    print(f"使用计算设备：{device}")

    teacher, class_names, arch = load_teacher(TEACHER_PATH, device)
    if teacher is None:
        return

    train_loader, test_loader, train_classes = build_dataloaders(args.batch_size)
    if class_names != train_classes:
        print(f"[错误] 教师类别与训练数据类别不一致！\n教师：{class_names}\n数据：{train_classes}")
        return

    teacher_acc = evaluate(teacher, test_loader, device)
    print(f"教师模型在测试集上的准确率：{teacher_acc:.4f} ({teacher_acc * 100:.2f}%)")

    # 学生：同架构，从零初始化（不加载预训练）
    student = build_model(arch, len(class_names), device, weights=None)
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.8)
    distill_loss_fn = DistillationLoss(temperature=args.temperature, alpha=args.alpha)

    best_test_acc = 0.0
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("\n开始蒸馏训练...")
    for epoch in range(args.epochs):
        student.train()
        total_loss = 0.0
        n_batches = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                teacher_logits = teacher(images)     # 教师只做推理
            student_logits = student(images)
            loss, _, _ = distill_loss_fn(student_logits, teacher_logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        scheduler.step()

        avg_loss = total_loss / max(n_batches, 1)
        test_acc = evaluate(student, test_loader, device)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:>3}/{args.epochs} | 平均训练损失 {avg_loss:.4f} | "
                  f"学生测试准确率 {test_acc:.4f} ({test_acc * 100:.2f}%)")

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save({
                "model_state_dict": student.state_dict(),
                "class_names": class_names,
                "arch": arch,
                "mode": "distilled",
                "num_classes": len(class_names),
                "img_size": IMG_SIZE,
                "epoch": epoch + 1,
                "best_test_acc": best_test_acc,
                "temperature": args.temperature,
                "alpha": args.alpha,
                "teacher_acc": teacher_acc,
            }, STUDENT_SAVE_PATH)

    print("\n" + "=" * 55)
    print(f"蒸馏完成！学生最优测试准确率：{best_test_acc:.4f} ({best_test_acc * 100:.2f}%)")
    print(f"教师基准准确率：{teacher_acc:.4f} ({teacher_acc * 100:.2f}%)")
    print(f"蒸馏模型保存路径：{STUDENT_SAVE_PATH}")


if __name__ == "__main__":
    main()
