@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=C:\ProgramData\anaconda3\envs\bookcv\python.exe
echo ============================================
echo  书本封面识别系统 - 摄像头界面
echo ============================================
echo 默认账号：admin / 123456
echo 若提示模型未找到，请先运行"运行_3_训练.bat"
echo.
"%PY%" 5.classifier_camera_ui.py
if errorlevel 1 pause
