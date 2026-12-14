# -*- coding: utf-8 -*-
"""
5.classifier_camera_ui.py —— 书本封面识别系统·摄像头版（Tkinter + 摄像头实时预览）

在 4.classifier_ui.py 基础上新增：
    - 打开/关闭摄像头（DSHOW 优先 + 预热取帧）
    - 实时画面预览：子线程读帧 → queue → 主线程 root.after 刷新（线程安全）
    - 拍照预测（对当前帧分类）+ 本地图片预测

运行：
    python 5.classifier_camera_ui.py

检查点：
    登录（admin/123456）→ 打开摄像头 → 对准封面 → 拍照预测 → 显示类别与置信度。

线程模型（务必理解）：
    Tkinter 不是线程安全的。子线程只负责 cv2 读帧并放入 queue（maxsize=1），
    所有 PhotoImage 创建与控件更新都在主线程 update_camera_display 中完成。
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 规避 Anaconda base 环境 MKL/OpenMP 冲突
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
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
DISPLAY_W, DISPLAY_H = 700, 420


def make_photoimage(pil_image, box_w=DISPLAY_W, box_h=DISPLAY_H):
    """等比缩放到固定画框内并居中（letterbox），保证任何比例的图都完整显示且不失真。"""
    iw, ih = pil_image.size
    if iw == 0 or ih == 0:
        return None, box_w, box_h
    scale = min(box_w / iw, box_h / ih)          # 允许放大，也允许缩小
    new_w, new_h = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = pil_image.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (box_w, box_h), (32, 32, 32))   # 深灰底，居中留边
    canvas.paste(resized, ((box_w - new_w) // 2, (box_h - new_h) // 2))
    return ImageTk.PhotoImage(canvas), box_w, box_h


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


def load_model(path=MODEL_PATH):
    device = get_device()
    if not os.path.exists(path):
        messagebox.showwarning("提示", "未找到模型文件！\n仍可运行界面，但无法预测")
        return None, device, list(FALLBACK_CLASSES), "resnet50"
    try:
        checkpoint = torch.load(path, map_location=device)
        class_names = checkpoint.get("class_names", FALLBACK_CLASSES)
        arch = checkpoint.get("arch", "resnet50")
        model = build_model_from_arch(arch, len(class_names))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        return model, device, class_names, arch
    except Exception as exc:
        messagebox.showerror("错误", f"模型加载失败：{exc}")
        return None, device, list(FALLBACK_CLASSES), "resnet50"


def predict_frame(model, device, class_names, frame_bgr):
    """对摄像头帧（BGR numpy）或 PIL 图像预测，返回 (类别, 置信度, 概率字典)。"""
    if isinstance(frame_bgr, np.ndarray):
        image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    else:
        image = frame_bgr.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        prob = torch.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(prob, 1)
    pred_class = class_names[pred_idx.item()]
    conf = round(confidence.item() * 100, 2)
    all_probs = {name: round(prob[0, i].item() * 100, 2)
                 for i, name in enumerate(class_names)}
    return pred_class, conf, all_probs


def open_camera(index=0, width=DISPLAY_W, height=DISPLAY_H, warmup_reads=5):
    """DSHOW 优先，预热丢掉无效首帧。"""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(warmup_reads):
            ret, _ = cap.read()
            if ret:
                return cap
            time.sleep(0.1)
        cap.release()
    return None


def load_user_info():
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
        if self.users.get(self.user_var.get().strip().lower()) == self.pwd_var.get().strip():
            self.root.destroy()
            MainWindow()
        else:
            messagebox.showerror("登录失败", "用户名或密码错误！\n默认账号：admin / 123456")

    def run(self):
        self.root.mainloop()


class MainWindow:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("书本封面识别系统 - 摄像头版")
        self.root.geometry("760x720+380+80")
        self.root.minsize(760, 720)   # 防止显示画框被挤压

        self.model, self.device, self.class_names, self.arch = load_model()
        self.frame_queue = queue.Queue(maxsize=1)   # 只保留最新帧
        self.is_camera_open = False
        self.cap = None
        self.current_frame = None
        self.current_image = None   # 本地图片 PIL 对象

        tk.Label(self.root, text=f"书本封面识别（摄像头版）  模型：{self.arch}",
                 font=("Microsoft YaHei", 13, "bold")).pack(pady=8)

        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=6)
        tk.Button(btn_frame, text="打开摄像头", command=self.start_camera, width=14).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="关闭摄像头", command=self.stop_camera, width=14).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="拍照预测", command=self.predict_camera, width=14).pack(side=tk.LEFT, padx=4)

        btn_frame2 = tk.Frame(self.root)
        btn_frame2.pack(pady=4)
        tk.Button(btn_frame2, text="选择本地图片", command=self.choose_image, width=14).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame2, text="预测本地图片", command=self.predict_local, width=14).pack(side=tk.LEFT, padx=4)

        # 固定像素尺寸的显示容器，避免 Label 随图片比例变化被压成细条
        self.display_box = tk.Frame(self.root, width=DISPLAY_W, height=DISPLAY_H,
                                    bg="#202020", bd=0, highlightthickness=0)
        self.display_box.pack(pady=8)
        self.display_box.pack_propagate(False)   # 关键：禁止被子控件改变尺寸
        self.display_label = tk.Label(self.display_box, bg="#202020", text="摄像头未打开",
                                      fg="#CCCCCC")
        self.display_label.pack(fill=tk.BOTH, expand=True)

        tk.Label(self.root, text="预测结果：", font=("Microsoft YaHei", 11, "bold")).pack()
        self.result_label = tk.Label(self.root, text="", font=("Microsoft YaHei", 12),
                                     wraplength=720, justify=tk.CENTER, fg="#C00000")
        self.result_label.pack(pady=6)
        self.prob_label = tk.Label(self.root, text="", font=("Consolas", 10), justify=tk.LEFT, fg="#444444")
        self.prob_label.pack(pady=2)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.mainloop()

    # ---------- 摄像头控制 ----------
    def start_camera(self):
        if self.is_camera_open:
            return
        cap = open_camera()
        if cap is None:
            messagebox.showerror("错误", "无法打开摄像头！\n请检查是否被占用、权限或索引。")
            return
        self.cap = cap
        self.is_camera_open = True
        threading.Thread(target=self.camera_read_loop, daemon=True).start()
        self.update_camera_display()   # 主线程开始定时刷新

    def stop_camera(self):
        self.is_camera_open = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.display_label.config(image="", text="摄像头已关闭", fg="#CCCCCC")

    def camera_read_loop(self):
        """子线程：只读取帧并放入队列，绝不操作 Tk 控件。"""
        while self.is_camera_open and self.cap:
            ret, frame = self.cap.read()
            if not ret:
                self.is_camera_open = False
                if self.cap:
                    self.cap.release()
                    self.cap = None
                self.root.after(0, lambda: self.display_label.config(text="读帧失败，摄像头已停止"))
                break
            self.current_frame = frame              # 原图，用于拍照预测
            try:
                self.frame_queue.put_nowait(frame)   # 保留原始比例，显示时再等比缩放
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()    # 丢旧帧，保证实时
                    self.frame_queue.put_nowait(display)
                except queue.Empty:
                    pass
            time.sleep(0.01)

    def update_camera_display(self):
        """主线程：定时从队列取帧并刷新界面（约 33 FPS）。"""
        if not self.is_camera_open:
            return
        try:
            frame = self.frame_queue.get_nowait()
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # BGR → RGB
            photo, _, _ = make_photoimage(Image.fromarray(img_rgb))
            self.display_label.config(image=photo, text="")
            self.display_label.photo = photo   # 持有引用，防止被回收变空白
        except queue.Empty:
            pass
        self.root.after(30, self.update_camera_display)

    # ---------- 预测 ----------
    def show_result(self, pred_class, conf, all_probs):
        self.result_label.config(text=f"预测结果：{pred_class}    置信度：{conf}%")
        detail = "\n".join(f"  {name:<8}: {p:6.2f}%" for name, p in all_probs.items())
        self.prob_label.config(text=detail)

    def predict_camera(self):
        if self.model is None:
            messagebox.showwarning("提示", "模型未加载，无法预测")
            return
        if not self.is_camera_open or self.current_frame is None:
            messagebox.showwarning("提示", "请先打开摄像头")
            return
        try:
            self.show_result(*predict_frame(self.model, self.device, self.class_names, self.current_frame))
        except Exception as exc:
            messagebox.showerror("错误", f"预测失败：{exc}")

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="选择书本封面图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            image = Image.open(path).convert("RGB")
            self.current_image = image
            photo, _, _ = make_photoimage(image)   # 等比缩放居中，完整显示
            self.display_label.config(image=photo, text="")
            self.display_label.photo = photo
            self.result_label.config(text="")
            self.prob_label.config(text="")
        except Exception as exc:
            messagebox.showerror("错误", f"图片打开失败：{exc}")

    def predict_local(self):
        if self.model is None:
            messagebox.showwarning("提示", "模型未加载，无法预测")
            return
        if self.current_image is None:
            messagebox.showwarning("提示", "请先选择本地图片")
            return
        try:
            self.show_result(*predict_frame(self.model, self.device, self.class_names, self.current_image))
        except Exception as exc:
            messagebox.showerror("错误", f"预测失败：{exc}")

    def on_close(self):
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    LoginWindow().run()
