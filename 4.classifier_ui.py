# -*- coding: utf-8 -*-
"""
4.classifier_ui.py —— 书本封面识别系统·图形界面（本地图片，Tkinter）

功能：
    登录窗口（admin/123456）→ 主界面 → 选择图片 → 预测 → 显示类别与置信度。
    从 checkpoint 读取 class_names 与 arch，动态构建 alexnet/resnet18/resnet50。

运行：
    python 4.classifier_ui.py

检查点：
    弹出登录窗口；输入 admin / 123456 登录；选图后显示“预测结果：XX + 置信度”。

前置：
    先运行 3.train_resnet.py 生成 ./models/book_classification_model.pth。
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 规避 Anaconda base 环境 MKL/OpenMP 冲突
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import torch
import torch.nn as nn
from PIL import Image, ImageTk
from torchvision import transforms, models as tv_models

# ===================== 统一配置 =====================
MODEL_PATH = "./models/book_classification_model.pth"
_user_info_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "user_info.txt")
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
FALLBACK_CLASSES = ["文学", "科技", "历史", "艺术", "教育"]
DISPLAY_W, DISPLAY_H = 540, 320


def make_photoimage(pil_image, box_w=DISPLAY_W, box_h=DISPLAY_H):
    """等比缩放到固定画框内并居中（letterbox），保证任何比例的图都完整显示且不失真。"""
    iw, ih = pil_image.size
    if iw == 0 or ih == 0:
        return None
    scale = min(box_w / iw, box_h / ih)
    new_w, new_h = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = pil_image.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (box_w, box_h), (240, 240, 240))
    canvas.paste(resized, ((box_w - new_w) // 2, (box_h - new_h) // 2))
    return ImageTk.PhotoImage(canvas)


transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------- 模型工具（各界面文件内复制一份） ---------------------
def build_model_from_arch(arch, num_classes):
    """按架构名构建模型（结构与训练脚本一致），仅用于加载权重。"""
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


def load_model(path=MODEL_PATH):
    """加载 checkpoint，返回 (model, device, class_names, arch)。无模型返回 (None, ...)。"""
    device = get_device()
    if not os.path.exists(path):
        messagebox.showwarning("提示", "未找到模型文件！\n仍可运行界面，但无法预测\n请先运行 3.train_resnet.py")
        return None, device, list(FALLBACK_CLASSES), "resnet50"

    try:
        checkpoint = torch.load(path, map_location=device)
        class_names = checkpoint.get("class_names", FALLBACK_CLASSES)
        arch = checkpoint.get("arch", "resnet50")
        model = build_model_from_arch(arch, len(class_names))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        print(f"模型加载成功：{arch} | 类别：{class_names}")
        return model, device, class_names, arch
    except Exception as exc:
        messagebox.showerror("错误", f"模型加载失败：{exc}")
        return None, device, list(FALLBACK_CLASSES), "resnet50"


def predict_image(model, device, class_names, image_path):
    """返回 (类别名, 置信度百分比, 全部类别概率字典)。"""
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)   # [1,3,224,224]
    with torch.no_grad():
        outputs = model(tensor)
        prob = torch.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(prob, 1)
    pred_class = class_names[pred_idx.item()]
    conf = round(confidence.item() * 100, 2)
    all_probs = {name: round(prob[0, i].item() * 100, 2)
                 for i, name in enumerate(class_names)}
    return pred_class, conf, all_probs


# --------------------- 登录 ---------------------
def load_user_info():
    """读取 user_info.txt，兼容 ':'、'/'、空格分隔；文件不存在则创建默认账号。"""
    users = {}
    if not os.path.exists(_user_info_path):
        try:
            with open(_user_info_path, "w", encoding="utf-8") as f:
                f.write("admin:123456\nuser:123456\n")
        except Exception:
            pass
        return {"admin": "123456", "user": "123456"}

    with open(_user_info_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for sep in (":", "/", " "):
                if sep in line:
                    parts = line.split(sep, 1)
                    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                        users[parts[0].strip()] = parts[1].strip()
                    break
    return users or {"admin": "123456"}


class LoginWindow:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("登录 - 书本封面识别系统")
        self.root.geometry("360x200+500+300")
        self.root.resizable(False, False)
        self.users = load_user_info()

        tk.Label(self.root, text="书本封面识别系统", font=("Microsoft YaHei", 14, "bold")).pack(pady=14)
        frm = tk.Frame(self.root)
        frm.pack(pady=6)
        tk.Label(frm, text="用户名：").grid(row=0, column=0, padx=6, pady=6, sticky="e")
        tk.Label(frm, text="密码：").grid(row=1, column=0, padx=6, pady=6, sticky="e")
        self.user_var = tk.StringVar(value="admin")
        self.pwd_var = tk.StringVar()
        tk.Entry(frm, textvariable=self.user_var, width=20).grid(row=0, column=1)
        tk.Entry(frm, textvariable=self.pwd_var, show="*", width=20).grid(row=1, column=1)
        tk.Button(self.root, text="登录", command=self.do_login, width=16).pack(pady=12)
        self.root.bind("<Return>", lambda e: self.do_login())

    def do_login(self):
        user = self.user_var.get().strip().lower()
        pwd = self.pwd_var.get().strip()
        if self.users.get(user) == pwd:
            self.root.destroy()
            MainWindow()
        else:
            messagebox.showerror("登录失败", "用户名或密码错误！\n默认账号：admin / 123456")

    def run(self):
        self.root.mainloop()


class MainWindow:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("书本封面识别系统")
        self.root.geometry("600x620+450+120")
        self.root.minsize(600, 620)   # 防止显示画框被挤压

        self.model, self.device, self.class_names, self.arch = load_model()
        self.current_path = None

        tk.Label(self.root, text=f"书本封面识别系统（模型：{self.arch}）",
                 font=("Microsoft YaHei", 14, "bold")).pack(pady=10)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=6)
        tk.Button(btn_frame, text="选择书本封面图片", command=self.choose_image, width=18).pack(side=tk.LEFT, padx=6)
        self.predict_btn = tk.Button(btn_frame, text="开始预测", command=self.do_predict,
                                     width=14, state=tk.DISABLED)
        self.predict_btn.pack(side=tk.LEFT, padx=6)

        # 固定像素显示容器，防止图片被压成细条
        self.display_box = tk.Frame(self.root, width=DISPLAY_W, height=DISPLAY_H,
                                    bg="#F0F0F0")
        self.display_box.pack(pady=8)
        self.display_box.pack_propagate(False)
        self.image_label = tk.Label(self.display_box, bg="#F0F0F0", text="尚未选择图片",
                                    fg="#888888")
        self.image_label.pack(fill=tk.BOTH, expand=True)

        tk.Label(self.root, text="预测结果：", font=("Microsoft YaHei", 11, "bold")).pack()
        self.result_label = tk.Label(self.root, text="", font=("Microsoft YaHei", 12),
                                     wraplength=560, justify=tk.CENTER, fg="#C00000")
        self.result_label.pack(pady=6)

        self.prob_label = tk.Label(self.root, text="", font=("Consolas", 10),
                                   justify=tk.LEFT, fg="#444444")
        self.prob_label.pack(pady=4)

        self.root.mainloop()

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="选择书本封面图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")],
        )
        if not path:
            return
        self.current_path = path
        self.predict_btn.config(state=tk.NORMAL)
        try:
            image = Image.open(path).convert("RGB")
            photo = make_photoimage(image)   # 等比缩放居中，完整显示
            self.image_label.config(image=photo, text="")
            self.image_label.photo = photo   # 必须持有引用，防止被回收变空白
            self.result_label.config(text="")
            self.prob_label.config(text="")
        except Exception as exc:
            messagebox.showerror("错误", f"图片打开失败：{exc}")

    def do_predict(self):
        if self.model is None:
            messagebox.showwarning("提示", "模型未加载，无法预测。\n请先运行 3.train_resnet.py")
            return
        if not self.current_path:
            return
        try:
            pred_class, conf, all_probs = predict_image(
                self.model, self.device, self.class_names, self.current_path)
            self.result_label.config(text=f"预测结果：{pred_class}    置信度：{conf}%")
            detail = "\n".join(f"  {name:<8}: {p:6.2f}%" for name, p in all_probs.items())
            self.prob_label.config(text=detail)
        except Exception as exc:
            messagebox.showerror("错误", f"预测失败：{exc}")


if __name__ == "__main__":
    LoginWindow().run()
