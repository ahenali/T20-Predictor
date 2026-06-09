@echo off
title T20 Cricket AI  —  Predictor
color 0E
cd /d "%~dp0"
if not exist "models\model.pkl" (
    echo. & echo  Model not found. Run TRAIN.bat first. & echo.
    pause & exit /b 1
)
echo.
python predict.py
pause
