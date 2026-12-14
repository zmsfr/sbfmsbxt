@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=C:\ProgramData\anaconda3\envs\bookcv\python.exe
echo ============================================
echo  书本封面识别系统 - 训练模型（bookcv 环境）
echo ============================================
echo.
echo 当前环境：%PY%
"%PY%" -c "import torch" 2>nul
if errorlevel 1 (
    echo [错误] bookcv 环境缺少 torch，请检查安装。
    pause
    exit /b 1
)
echo.
echo 请选择要执行的训练（直接回车默认第 1 项）：
echo   1 = ResNet18 从零训练 1 轮（快速冒烟测试）
echo   2 = ResNet50 预训练微调（正式，20 轮）
echo   3 = ResNet50 从零训练（正式，20 轮）
echo   4 = 三种架构对比（AlexNet/ResNet18/ResNet50）
set /p CHOICE=请输入 1/2/3/4：
if "%CHOICE%"=="2" (
    "%PY%" 3.train_resnet.py --model resnet50 --mode finetune --epochs 20
) else if "%CHOICE%"=="3" (
    "%PY%" 3.train_resnet.py --model resnet50 --mode scratch --epochs 20
) else if "%CHOICE%"=="4" (
    "%PY%" 3.train_resnet.py --compare --epochs 20
) else (
    "%PY%" 3.train_resnet.py --model resnet18 --mode scratch --epochs 1
)
echo.
echo ============================================
echo  运行结束。检查点：
echo   models\book_classification_model.pth
echo   models\book_*.pth    training_history.png
echo ============================================
pause
