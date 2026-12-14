@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=C:\ProgramData\anaconda3\envs\bookcv\python.exe
echo ============================================
echo  书本封面识别系统 - 集成预测界面
echo ============================================
echo 需先运行 3（教师）和 6（学生）两个模型
echo 默认账号：admin / 123456
echo.
"%PY%" 7.ensemble_predictor.py
if errorlevel 1 pause
