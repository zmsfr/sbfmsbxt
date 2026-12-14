# -*- coding: utf-8 -*-
"""
7.ensemble_predictor.py —— 书本封面识别系统·集成预测界面（教师 + 学生，Tkinter）

功能：
    - 同时加载教师（book_classification_model.pth）与学生（distilled_book_model.pth）
    - 校验两者 class_names 顺序一致（否则集成结果无意义）
    - 三种模式：单模型·教师 / 单模型·学生 / 集成模型（logits 平均后再 softmax）
    - 支持本地图片与摄像头（queue + root.after 线程安全刷新）
    - 可选：评估教师/学生/集成三方在测试集上的准确率

运行：
    python 7.ensemble_predictor.py

检查点：
    登录（admin/123456）→ 选模式（教师/学生/集成）→ 选本地图或开摄像头 → 执行预测。

集成方式：
    ensemble_logits = (teacher_logits + student_logits) / 2.0
    先平均 logits，再 softmax（保留 logit 尺度信息，通常优于平均概率）。
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 规避 Anaconda base 环境 MKL/OpenMP 冲突
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageTk
from torchvision import transforms, models as tv_models, datasets

# ===================== 统一配置 =====================
TEACHER_PATH = "./models/book_classification_model.pth"
STUDENT_PATH = "./models/distilled_book_model.pth"
SPLIT_DIR = "./book_images_split"
_user_info_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "user_info.txt")
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
NUM_WORKERS = 0
FALLBACK_CLASSES = ["文学", "科技", "历史", "艺术", "教育"]
DISPLAY_W, DISPLAY_H = 700, 400


def make_photoimage(pil_image, box_w=DISPLAY_W, box_h=DISPLAY_H):
    """等比缩放到固定画框内并居中（letterbox），保证任何比例的图都完整显示且不失真。"""
    iw, ih = pil_image.size
    if iw == 0 or ih == 0:
        return None
    scale = min(box_w / iw, box_h / ih)
    new_w, new_h = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = pil_image.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (box_w, box_h), (32, 32, 32))
    canvas.paste(resized, ((box_w - new_w) // 2, (box_h - new_h) // 2))
    return ImageTk.PhotoImage(canvas)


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


def load_single_model(path, device):
    if not os.path.exists(path):
        return None, None, None
    try:
        checkpoint = torch.load(path, map_location=device)
        class_names = checkpoint.get("class_names", FALLBACK_CLASSES)
        arch = checkpoint.get("arch", "resnet50")
        model = build_model_from_arch(arch, len(class_names))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        return model, class_names, arch
    except Exception as exc:
        print(f"模型加载失败（{path}）：{exc}")
        return None, None, None


def load_ensemble_models(device):
    teacher, teacher_classes, teacher_arch = load_single_model(TEACHER_PATH, device)
    student, student_classes, student_arch = load_single_model(STUDENT_PATH, device)

    if teacher and student:
        if teacher_classes != student_classes:
            messagebox.showerror("错误", f"类别顺序不一致！\n教师：{teacher_classes}\n学生：{student_classes}")
            return None, None, [], "集成"
        print(f"教师：{teacher_arch} | 学生：{student_arch} | 类别：{teacher_classes}")
        return teacher, student, teacher_classes, f"教师({teacher_arch}) + 学生({student_arch})"
    if teacher:
        messagebox.showwarning("提示", "学生模型未找到，只能使用教师模型。\n请先运行 6.distillation_resnet.py")
        return teacher, None, teacher_classes, f"教师({teacher_arch})"
    if student:
        messagebox.showwarning("提示", "教师模型未找到，只能使用学生模型。")
        return None, student, student_classes, f"学生({student_arch})"
    messagebox.showerror("错误", "两个模型都未找到！\n请先运行 3.train_resnet.py 和 6.distillation_resnet.py")
    return None, None, [], "无模型"


def predict_frame(frame, models, mode, device, class_names):
    """mode: teacher|student|ensemble。frame 为 BGR ndarray 或 PIL Image。"""
    if isinstance(frame, np.ndarray):
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    else:
        image = frame.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        if mode == "teacher":
            logits = models["teacher"](tensor)
        elif mode == "student":
            logits = models["student"](tensor)
        else:  # ensemble：先平均 logits，再 softmax
            logits = (models["teacher"](tensor) + models["student"](tensor)) / 2.0
        prob = torch.softmax(logits, dim=1)
        confidence, pred_idx = torch.max(prob, 1)

    pred_class = class_names[pred_idx.item()]
    conf = round(confidence.item() * 100, 2)
    all_probs = {name: round(prob[0, i].item() * 100, 2)
                 for i, name in enumerate(class_names)}
    return pred_class, conf, all_probs


def open_camera(index=0, warmup_reads=5):
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_H)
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
        self.root.geometry("380x200+500+300")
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
        self.root.title("书本封面识别系统 - 集成预测")
        self.root.geometry("740x800+380+60")
        self.root.minsize(740, 800)   # 防止显示画框被挤压

        self.device = get_device()
        self.teacher, self.student, self.class_names, self.model_desc = load_ensemble_models(self.device)
        self.models = {"teacher": self.teacher, "student": self.student}

        self.frame_queue = queue.Queue(maxsize=1)
        self.is_camera_open = False
        self.cap = None
        self.current_frame = None
        self.current_image = None
        self.eval_queue = queue.Queue()

        tk.Label(self.root, text=f"书本封面识别系统 - 集成预测\n已加载：{self.model_desc}",
                 font=("Microsoft YaHei", 13, "bold")).pack(pady=8)

        # 模式选择
        mode_frame = tk.LabelFrame(self.root, text="预测模式", padx=8, pady=6)
        mode_frame.pack(padx=12, pady=4, fill=tk.X)
        self.mode_var = tk.StringVar(value="ensemble")
        tk.Radiobutton(mode_frame, text="单模型 · 教师", variable=self.mode_var,
                       value="teacher").pack(side=tk.LEFT, padx=10)
        tk.Radiobutton(mode_frame, text="单模型 · 学生", variable=self.mode_var,
                       value="student").pack(side=tk.LEFT, padx=10)
        tk.Radiobutton(mode_frame, text="集成模型（教师+学生）", variable=self.mode_var,
                       value="ensemble").pack(side=tk.LEFT, padx=10)

        # 数据源按钮
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=8)
        tk.Button(btn_frame, text="选择本地图片", command=self.choose_image, width=15).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="打开摄像头", command=self.start_camera, width=13).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="关闭摄像头", command=self.stop_camera, width=13).pack(side=tk.LEFT, padx=4)
        tk.Button(btn_frame, text="执行预测", command=self.predict_button_click,
                  width=13, bg="#4472C4", fg="white").pack(side=tk.LEFT, padx=4)

        # 固定像素显示容器，防止图片被压成细条
        self.display_box = tk.Frame(self.root, width=DISPLAY_W, height=DISPLAY_H,
                                    bg="#202020", bd=0, highlightthickness=0)
        self.display_box.pack(pady=8)
        self.display_box.pack_propagate(False)
        self.display_label = tk.Label(self.display_box, bg="#202020",
                                      text="尚未选择图片 / 摄像头未打开", fg="#CCCCCC")
        self.display_label.pack(fill=tk.BOTH, expand=True)

        tk.Label(self.root, text="预测结果：", font=("Microsoft YaHei", 11, "bold")).pack()
        self.result_label = tk.Label(self.root, text="", font=("Microsoft YaHei", 12),
                                     wraplength=740, justify=tk.CENTER, fg="#C00000")
        self.result_label.pack(pady=6)
        self.prob_label = tk.Label(self.root, text="", font=("Consolas", 10),
                                   justify=tk.LEFT, fg="#444444")
        self.prob_label.pack(pady=2)

        tk.Button(self.root, text="评估集成准确率", command=self.eval_ensemble_accuracy).pack(pady=6)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.mainloop()

    # ---------- 摄像头 ----------
    def start_camera(self):
        if self.is_camera_open:
            return
        cap = open_camera()
        if cap is None:
            messagebox.showerror("错误", "无法打开摄像头！")
            return
        self.cap = cap
        self.is_camera_open = True
        threading.Thread(target=self.camera_read_loop, daemon=True).start()
        self.update_camera_display()

    def stop_camera(self):
        self.is_camera_open = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.display_label.config(image="", text="摄像头已关闭")

    def camera_read_loop(self):
        while self.is_camera_open and self.cap:
            ret, frame = self.cap.read()
            if not ret:
                self.is_camera_open = False
                if self.cap:
                    self.cap.release()
                    self.cap = None
                self.root.after(0, lambda: self.display_label.config(text="读帧失败，摄像头已停止"))
                break
            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()
                    self.frame_queue.put_nowait(frame)
                except queue.Empty:
                    pass
            time.sleep(0.01)

    def update_camera_display(self):
        if not self.is_camera_open:
            return
        try:
            frame = self.frame_queue.get_nowait()
            self.current_frame = frame
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            photo = make_photoimage(Image.fromarray(img_rgb))   # 等比缩放居中
            self.display_label.config(image=photo, text="")
            self.display_label.photo = photo
        except queue.Empty:
            pass
        self.root.after(30, self.update_camera_display)

    # ---------- 图片 / 预测 ----------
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
            photo = make_photoimage(image)   # 等比缩放居中，完整显示
            self.display_label.config(image=photo, text="")
            self.display_label.photo = photo
            self.result_label.config(text="")
            self.prob_label.config(text="")
        except Exception as exc:
            messagebox.showerror("错误", f"图片打开失败：{exc}")

    def predict_button_click(self):
        mode = self.mode_var.get()
        if mode == "student" and self.student is None:
            messagebox.showwarning("提示", "学生模型不可用，请选择其他模式")
            return
        if mode == "teacher" and self.teacher is None:
            messagebox.showwarning("提示", "教师模型不可用，请选择其他模式")
            return
        source = None
        if self.is_camera_open and self.current_frame is not None:
            source = self.current_frame
        elif self.current_image is not None:
            source = self.current_image
        else:
            messagebox.showwarning("提示", "请先选择本地图片或打开摄像头！")
            return
        try:
            pred_class, conf, all_probs = predict_frame(
                source, self.models, mode, self.device, self.class_names)
            mode_cn = {"teacher": "教师", "student": "学生", "ensemble": "集成"}[mode]
            self.result_label.config(text=f"[{mode_cn}] 预测结果：{pred_class}    置信度：{conf}%")
            detail = "\n".join(f"  {name:<8}: {p:6.2f}%" for name, p in all_probs.items())
            self.prob_label.config(text=detail)
        except Exception as exc:
            messagebox.showerror("错误", f"预测失败：{exc}")

    # ---------- 集成准确率评估（后台线程 + 队列回传） ----------
    def eval_ensemble_accuracy(self):
        if not (self.teacher and self.student):
            messagebox.showwarning("提示", "需要教师和学生模型都在，才能评估集成准确率")
            return
        test_dir = os.path.join(SPLIT_DIR, "test")
        if not os.path.isdir(test_dir):
            messagebox.showwarning("提示", "未找到测试集，请先运行 2.split_data.py")
            return
        self.result_label.config(text="正在后台评估准确率，请稍候...")
        threading.Thread(target=self._eval_worker, daemon=True).start()
        self.root.after(100, self._poll_eval_queue)

    def _eval_worker(self):
        try:
            val_transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=MEAN, std=STD),
            ])
            test_ds = datasets.ImageFolder(os.path.join(SPLIT_DIR, "test"), transform=val_transform)
            loader = torch.utils.data.DataLoader(test_ds, batch_size=16, shuffle=False,
                                                 num_workers=NUM_WORKERS)
            t_correct = s_correct = e_correct = 0
            total = 0
            with torch.no_grad():
                for images, labels in loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    t_logits = self.teacher(images)
                    s_logits = self.student(images)
                    e_logits = (t_logits + s_logits) / 2.0
                    t_correct += (t_logits.argmax(1) == labels).sum().item()
                    s_correct += (s_logits.argmax(1) == labels).sum().item()
                    e_correct += (e_logits.argmax(1) == labels).sum().item()
                    total += labels.size(0)
            self.eval_queue.put((
                t_correct / total, s_correct / total, e_correct / total, total, "评估成功"
            ))
        except Exception as exc:
            self.eval_queue.put((0, 0, 0, 0, f"评估失败：{exc}"))

    def _poll_eval_queue(self):
        try:
            t_acc, s_acc, e_acc, total, msg = self.eval_queue.get_nowait()
            if msg == "评估成功":
                text = (f"测试集准确率（{total} 张）：\n"
                        f"  教师：{t_acc * 100:.2f}%\n"
                        f"  学生：{s_acc * 100:.2f}%\n"
                        f"  集成：{e_acc * 100:.2f}%")
                messagebox.showinfo("评估结果", text)
            else:
                messagebox.showerror("错误", msg)
        except queue.Empty:
            self.root.after(100, self._poll_eval_queue)

    def on_close(self):
        self.stop_camera()
        self.root.destroy()


if __name__ == "__main__":
    LoginWindow().run()
