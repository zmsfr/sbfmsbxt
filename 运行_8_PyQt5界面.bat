@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=C:\ProgramData\anaconda3\envs\bookcv\python.exe
echo ============================================
echo  书本封面识别系统 - PyQt5 版界面（附加示例）
echo ============================================
"%PY%" 8.classifier_ui_pyqt5.py
if errorlevel 1 pause
