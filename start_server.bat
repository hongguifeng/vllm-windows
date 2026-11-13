@echo off
chcp 65001 >nul
title Qwen 本地服务启动器
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve_menu.ps1"
if errorlevel 1 pause