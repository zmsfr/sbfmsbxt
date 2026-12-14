@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=C:\ProgramData\anaconda3\envs\bookcv\python.exe
echo ============================================
echo  书本封面识别系统 - 采集图片（5 类书封）
echo ============================================
echo 图片将保存到 book_images\ 目录下
echo 若已手动准备图片，可跳过本步骤，直接运行"运行_2_划分数据.bat"
echo.
"%PY%" 1.download_data.py
echo.
echo 采集完成，请运行"运行_2_划分数据.bat"
pause
