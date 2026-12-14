# 书本封面识别系统

基于 PyTorch 的完整图像分类工程流水线。识别 5 类书本封面：**文学 / 科技 / 历史 / 艺术 / 教育**。

覆盖：图片采集 → 数据划分 → 模型训练（AlexNet / ResNet18 / ResNet50 对比，ResNet50 从零/预训练/微调）→ 图形界面 → 摄像头识别 → 知识蒸馏 → 集成预测。

## 环境

- Python 3.13（项目在 3.13 / 3.14 均验证通过）
- 依赖：`torch`、`torchvision`、`numpy`、`Pillow`、`opencv-python`、`matplotlib`、`requests`、`tqdm`
- 可选：`PyQt5`（仅运行第 8 个附加示例需要）

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy Pillow opencv-python matplotlib requests tqdm
pip install PyQt5   # 可选
```

> Windows + Anaconda base 环境如遇到 `OMP: Error #15`，脚本内已加 `KMP_DUPLICATE_LIB_OK=TRUE` 规避，无需手动处理。

## 快速开始

在 Trae / 终端中打开本项目目录，按顺序运行：

```bash
python 1.download_data.py      # 1. 采集图片 → ./book_images/<类别>/
python 2.split_data.py         # 2. 8:2 划分 → ./book_images_split/{train,test}/
python 3.train_resnet.py --model resnet50 --mode finetune --epochs 20   # 3. 训练主模型
python 4.classifier_ui.py      # 4. 图片分类界面（admin/123456）
```

Windows 用户也可直接双击项目根目录下的 **★书本封面识别系统_总入口.bat**，按菜单选功能，无需手动切 Python 环境。

## 文件说明

| 文件 | 作用 |
|---|---|
| `1.download_data.py` | 百度图片采集到 `./book_images/` |
| `2.split_data.py` | 8:2 划分到 `./book_images_split/`（固定种子 42） |
| `3.train_resnet.py` | 训练：支持 `--model alexnet\|resnet18\|resnet50`、`--mode scratch\|pretrained\|finetune`、`--compare` 三模型对比 |
| `4.classifier_ui.py` | Tkinter 图片分类界面（登录 + 选图 + 预测） |
| `5.classifier_camera_ui.py` | Tkinter 摄像头界面（子线程读帧 + queue + root.after） |
| `6.distillation_resnet.py` | 知识蒸馏（教师→学生，温度 T + alpha） |
| `7.ensemble_predictor.py` | 教师 + 学生 logits 平均集成预测，含准确率评估 |
| `8.classifier_ui_pyqt5.py` | 【附加示例】PyQt5 版图片分类界面 |

配套的一键启动器：`★书本封面识别系统_总入口.bat` 及 `运行_1` ~ `运行_8` 系列 bat。

## 训练模式说明

```bash
# ResNet50 三种模式
python 3.train_resnet.py --model resnet50 --mode scratch       # 从零开始训练
python 3.train_resnet.py --model resnet50 --mode pretrained    # ImageNet 预训练 + 仅微调分类头
python 3.train_resnet.py --model resnet50 --mode finetune      # ImageNet 预训练 + 全网络微调

# 三种架构对比
python 3.train_resnet.py --compare --epochs 20
```

## 检查点（checkpoint）

所有 checkpoint 均保存 `class_names` 与 `arch`，界面脚本据此动态构建模型，无需硬编码类别顺序。

| 产物 | 说明 |
|---|---|
| `models/book_classification_model.pth` | 主模型（教师），界面 4/5 默认读取 |
| `models/book_<model>_<mode>.pth` | 每次训练的独立备份 |
| `models/distilled_book_model.pth` | 蒸馏学生模型，界面 7 读取 |
| `training_history.png` | 训练曲线 |

## 说明

- 图片数据、模型权重等大文件已通过 `.gitignore` 排除，不入库；请用脚本重新生成。
- 类别名集中在各脚本顶部的 `FALLBACK_CLASSES` / `CATEGORY_KEYWORDS`，可按需替换为你的真实书封类别。
- 输入统一 224×224，归一化用 ImageNet mean/std；Windows 下 `num_workers=0`。
