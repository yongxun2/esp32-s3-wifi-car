@echo off
chcp 65001 >nul
title 寻人小车 - 等待切换热点
cd /d "%~dp0"

echo.
echo   等待小车热点上线（192.168.4.1）...
echo   你现在可以切换 Wi-Fi 到 ESP32-S3-CAR，本窗口会自动开始，无需按任何键。
echo   提示：先关掉浏览器里打开的 192.168.4.1 页面，它会占用视频流。
echo.

:wait
curl.exe -s -m 1 http://192.168.4.1/dist >nul 2>&1
if errorlevel 1 (
    timeout /t 1 >nul
    goto wait
)

echo   已连上小车，3 秒后启动...
timeout /t 3 >nul
echo.
python seek_person.py

echo.
echo   ==== 已退出，切回原来的 Wi-Fi 后告诉 AI 读日志 ====
pause
