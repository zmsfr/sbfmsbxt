@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=C:\ProgramData\anaconda3\envs\bookcv\python.exe
echo ============================================
echo  书本封面识别系统 - 知识蒸馏
echo ============================================
echo 需先运行"运行_3_训练.bat"生成教师模型
echo.
"%PY%" 6.distillation_resnet.py --epochs 50 --temperature 2 --alpha 0.7
echo.
echo 检查点：models\distilled_book_model.pth
pause
