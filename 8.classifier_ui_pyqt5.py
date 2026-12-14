# -*- coding: utf-8 -*-
"""
8.classifier_ui_pyqt5.py —— 【附加示例】书本封面识别系统·PyQt5 版界面

说明：
    - 这是应要求的 PyQt5 附加实现，与 4.classifier_ui.py（Tkinter 版）功能等价：
      选图 → 预测 → 显示类别与置信度。
    - PyQt5 是可选依赖：pip install PyQt5
    - 主流水线仍以 1~7 的 Tkinter 版本为准；本文件单独运行，互不影响。

运行：
    pip install PyQt5
    python 8.classifier_ui_pyqt5.py

检查点：
    弹出 PyQt5 窗口 → “选择图片” → “开始预测” → 文本区显示类别与置信度。

前置：
    ./models/book_classification_model.pth（由 3.train_resnet.py 生成）。
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 规避 Anaconda base 环境 MKL/OpenMP 冲突
import sys

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models as tv_models

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QFileDialog, QTextEdit, QMessageBox,
)
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt

# ===================== 统一配置 =====================
MODEL_PATH = "./models/book_classification_model.pth"
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
FALLBACK_CLASSES = ["文学", "科技", "历史", "艺术", "教育"]

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model_from_arch(arch, num_classes):
    if arch == "alexnet":
        model = tv_models.alexnet(weights=None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    elif arch == "resnet18":
        model = tv_models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "resnet50":
        model = tv_models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"未知架构：{arch}")
    return model


def load_model():
    device = get_device()
    if not os.path.exists(MODEL_PATH):
        return None, device, list(FALLBACK_CLASSES), "resnet50"
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    class_names = checkpoint.get("class_names", FALLBACK_CLASSES)
    arch = checkpoint.get("arch", "resnet50")
    model = build_model_from_arch(arch, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, device, class_names, arch


class ClassifierWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("书本封面识别系统（PyQt5 版）")
        self.resize(560, 560)

        self.model, self.device, self.class_names, self.arch = load_model()
        self.current_path = None

        self.title = QLabel(f"书本封面识别（模型：{self.arch}）")
        self.title.setAlignment(Qt.AlignCenter)
        self.title.setStyleSheet("font-size:16px; font-weight:bold;")

        self.image_label = QLabel("尚未选择图片")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(480, 280)
        self.image_label.setStyleSheet("border:1px solid #ccc; background:#f5f5f5;")

        self.result = QTextEdit()
        self.result.setReadOnly(True)
        self.result.setMinimumHeight(150)

        btn_select = QPushButton("选择图片")
        btn_select.clicked.connect(self.choose_image)
        btn_predict = QPushButton("开始预测")
        btn_predict.clicked.connect(self.do_predict)

        btn_row = QHBoxLayout()
        btn_row.addWidget(btn_select)
        btn_row.addWidget(btn_predict)

        layout = QVBoxLayout()
        layout.addWidget(self.title)
        layout.addWidget(self.image_label)
        layout.addLayout(btn_row)
        layout.addWidget(self.result)
        self.setLayout(layout)

    def choose_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择书本封面图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp);;所有文件 (*.*)")
        if not path:
            return
        self.current_path = path
        pixmap = QPixmap(path)
        if pixmap.isNull():
            QMessageBox.warning(self, "错误", "图片打开失败")
            return
        self.image_label.setPixmap(pixmap.scaled(
            self.image_label.width(), self.image_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.result.clear()

    def do_predict(self):
        if self.model is None:
            QMessageBox.warning(self, "提示", "模型未加载，请先运行 3.train_resnet.py")
            return
        if not self.current_path:
            QMessageBox.warning(self, "提示", "请先选择图片")
            return
        try:
            image = Image.open(self.current_path).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(tensor)
                prob = torch.softmax(outputs, dim=1)
                conf, idx = torch.max(prob, 1)
            pred_class = self.class_names[idx.item()]
            lines = [f"预测结果：{pred_class}    置信度：{conf.item() * 100:.2f}%", ""]
            for i, name in enumerate(self.class_names):
                lines.append(f"  {name:<8}: {prob[0, i].item() * 100:6.2f}%")
            self.result.setText("\n".join(lines))
        except Exception as exc:
            QMessageBox.critical(self, "错误", f"预测失败：{exc}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ClassifierWindow()
    window.show()
    sys.exit(app.exec_())
