# -*- coding: utf-8 -*-
"""
2.split_data.py —— 训练/测试集划分（8:2）

功能：
    遍历 ./book_images/<类别>/ 下的图片，按类别逐类 8:2 划分，
    复制到 ./book_images_split/{train,test}/<类别>/ 下。

运行：
    python 2.split_data.py

检查点：
    ./book_images_split/train/<类别>/  每类约 80%
    ./book_images_split/test/<类别>/   每类约 20%

注意：
    - 固定随机种子 42，划分结果可复现。
    - 用 os.listdir + 后缀集合去重，规避 Windows 下 glob 大小写重复匹配的坑。
    - 复制而非移动，原始 ./book_images 保留不动。
"""

import os
import random
import shutil

# ===================== 统一配置 =====================
SOURCE_DIR = "./book_images"          # 原始图片根目录
OUTPUT_DIR = "./book_images_split"    # 划分输出根目录
TRAIN_RATIO = 0.8                     # 训练集比例
RANDOM_SEED = 42                      # 固定种子，保证可复现
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_images(class_dir):
    """收集一个类别文件夹下的有效图片（后缀转小写，集合判断，天然去重）。"""
    images = []
    for name in os.listdir(class_dir):
        full = os.path.join(class_dir, name)
        if os.path.isfile(full) and os.path.splitext(name)[1].lower() in VALID_EXTS:
            images.append(full)
    return images


def main():
    print("=" * 55)
    print("========== 开始划分训练集/测试集（8:2）==========")
    print("=" * 55)

    if not os.path.isdir(SOURCE_DIR):
        print(f"[错误] 未找到原始数据目录：{SOURCE_DIR}/")
        print("请先运行 1.download_data.py，或手动准备图片。")
        return

    # 清空旧的划分结果，避免残留图片污染
    train_root = os.path.join(OUTPUT_DIR, "train")
    test_root = os.path.join(OUTPUT_DIR, "test")
    for root in (train_root, test_root):
        if os.path.isdir(root):
            shutil.rmtree(root)
        os.makedirs(root, exist_ok=True)

    random.seed(RANDOM_SEED)
    total_train = 0
    total_test = 0
    class_names = []

    for category in sorted(os.listdir(SOURCE_DIR)):
        class_dir = os.path.join(SOURCE_DIR, category)
        if not os.path.isdir(class_dir):
            continue

        images = collect_images(class_dir)
        if not images:
            print(f"[跳过] 「{category}」目录下没有有效图片")
            continue

        class_names.append(category)
        random.shuffle(images)                       # 打乱，保证划分随机
        split_idx = int(len(images) * TRAIN_RATIO)
        train_images = images[:split_idx]
        test_images = images[split_idx:]

        train_dst = os.path.join(train_root, category)
        test_dst = os.path.join(test_root, category)
        os.makedirs(train_dst, exist_ok=True)
        os.makedirs(test_dst, exist_ok=True)

        for img in train_images:
            shutil.copy2(img, os.path.join(train_dst, os.path.basename(img)))
        for img in test_images:
            shutil.copy2(img, os.path.join(test_dst, os.path.basename(img)))

        total_train += len(train_images)
        total_test += len(test_images)
        print(f"「{category}」：总{len(images)}张 → 训练集{len(train_images)}张 | 测试集{len(test_images)}张")

    print("\n" + "=" * 55)
    print("========== 数据集划分完成 ==========")
    print(f"类别（Unicode 排序）：{class_names}")
    print(f"整体统计：训练集 {total_train} 张 | 测试集 {total_test} 张")
    print(f"输出目录：{OUTPUT_DIR}/")
    if total_train == 0 or total_test == 0:
        print("[提示] 某一边为 0 张，请检查每个类别图片是否足够（建议每类 ≥ 10 张）。")


if __name__ == "__main__":
    main()
