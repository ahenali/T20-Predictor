@echo off
title T20 Cricket AI  —  Training
color 0B
cd /d "%~dp0"
echo.
echo  ================================================
echo    T20 Cricket AI  —  Training
echo    Downloads T20 + IPL + PSL data (~80 MB total)
echo    then trains the model  (~5 min)
echo  ================================================
echo.
python train.py
if errorlevel 1 ( echo. & echo  Training failed. See error above. & pause & exit /b 1 )
echo.
echo  Training complete.  Run PREDICT.bat to make predictions.
echo.
pause
