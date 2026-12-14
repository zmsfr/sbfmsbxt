@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=C:\ProgramData\anaconda3\envs\bookcv\python.exe

:MENU
cls
echo ==================================================
echo      书本封面识别系统  ·  一键运行菜单
echo      环境：bookcv（Python 3.13 + CPU 版 PyTorch）
echo ==================================================
echo.
echo   数据处理：
echo     1. 下载采集图片        （1.download_data.py）
echo     2. 划分数据集 8:2      （2.split_data.py）
echo.
echo   训练：
echo     3. 训练模型            （3.train_resnet.py）
echo     4. 知识蒸馏            （6.distillation_resnet.py）
echo.
echo   界面：
echo     5. 图片分类界面        （4.classifier_ui.py）
echo     6. 摄像头界面          （5.classifier_camera_ui.py）
echo     7. 集成预测界面        （7.ensemble_predictor.py）
echo     8. PyQt5 界面（附加）  （8.classifier_ui_pyqt5.py）
echo.
echo     0. 退出
echo.
echo   建议顺序：已有图片时  2 -^> 3 -^> 5
echo             需蒸馏集成  3 -^> 4 -^> 7
echo.
set /p C=请输入序号后回车：
if "%C%"=="1" goto step1
if "%C%"=="2" goto step2
if "%C%"=="3" goto step3
if "%C%"=="4" goto step4
if "%C%"=="5" goto step5
if "%C%"=="6" goto step6
if "%C%"=="7" goto step7
if "%C%"=="8" goto step8
if "%C%"=="0" exit
goto MENU

:step1
cls & "%PY%" 1.download_data.py & echo. & pause & goto MENU
:step2
cls & "%PY%" 2.split_data.py & echo. & pause & goto MENU
:step3
cls & call "运行_3_训练.bat" & goto MENU
:step4
cls & call "运行_6_知识蒸馏.bat" & goto MENU
:step5
cls & "%PY%" 4.classifier_ui.py & goto MENU
:step6
cls & "%PY%" 5.classifier_camera_ui.py & goto MENU
:step7
cls & "%PY%" 7.ensemble_predictor.py & goto MENU
:step8
cls & "%PY%" 8.classifier_ui_pyqt5.py & goto MENU
