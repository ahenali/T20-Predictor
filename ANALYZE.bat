@echo off
title T20 Cricket AI  —  Analyzer
color 0D
cd /d "%~dp0"
if not exist "models\model.pkl" (
    echo. & echo  Model not found. Run TRAIN.bat first. & echo.
    pause & exit /b 1
)
echo.
python analyze.py
pause
