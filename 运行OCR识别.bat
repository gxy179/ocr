@echo off
chcp 65001 >nul
title 单据OCR识别工具
echo ============================================
echo         单据OCR信息提取工具
echo ============================================
echo.
echo 正在处理 images 文件夹中的图片...
echo.
python "%~dp0ocr_tool.py"
echo.
echo ============================================
echo 按任意键关闭窗口...
pause >nul
