@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=C:\ProgramData\anaconda3\envs\bookcv\python.exe
echo ============================================
echo  书本封面识别系统 - 划分数据集（8:2）
echo ============================================
echo 输入：book_images\   输出：book_images_split\
echo.
"%PY%" 2.split_data.py
echo.
echo 划分完成，请运行"运行_3_训练.bat"
pause
