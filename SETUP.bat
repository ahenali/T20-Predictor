@echo off
title T20 Cricket AI  —  Setup
color 0A
cd /d "%~dp0"

echo.
echo  ================================================
echo    T20 Cricket AI Predictor  —  Setup
echo  ================================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] Python not found.
    echo  Get it at https://www.python.org/downloads/
    echo  Check "Add Python to PATH" during install.
    pause & exit /b 1
)
for /f "tokens=*" %%i in ('python --version') do echo  [1/2] %%i found.

echo  [2/2] Installing packages...
pip install pandas numpy scikit-learn xgboost matplotlib jupyter --quiet
if errorlevel 1 ( echo  [ERROR] pip failed. & pause & exit /b 1 )
echo       Done.

if not exist "data" mkdir data
if not exist "models" mkdir models

echo.
echo  Setup complete.  Run TRAIN.bat next.
echo.
pause
