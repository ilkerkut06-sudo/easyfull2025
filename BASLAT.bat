@echo off
chcp 65001 >nul
title EVO SMART LPR v70.0 - Sistem

echo ======================================================
echo   EVO SMART LPR v70.0 - TICARI SURUM
echo ======================================================
echo.

REM Python komutunu bul
set PYTHON_CMD=
py --version >nul 2>&1 && set PYTHON_CMD=py && goto :START
python --version >nul 2>&1 && set PYTHON_CMD=python && goto :START
python3 --version >nul 2>&1 && set PYTHON_CMD=python3 && goto :START

for /d %%i in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
    if exist "%%i\python.exe" set PYTHON_CMD=%%i\python.exe && goto :START
)

echo [HATA] Python bulunamadi! Onca KURULUM_WINDOWS.bat calistirin.
pause
exit /b 1

:START
echo Python: %PYTHON_CMD%
echo.

echo [1/2] Backend API baslatiliyor (Port 8000)...
start "EVO Backend" cmd /c "%PYTHON_CMD% backend/main.py"

echo [2/2] Plaka Okuma Motoru baslatiliyor (Port 5001)...
timeout /t 3 >nul
start "EVO Detector" cmd /c "%PYTHON_CMD% lpr_engine/detector.py"

echo.
echo ======================================================
echo   SISTEM BASLATILDI
echo ======================================================
echo.
echo Dashboard: http://localhost:8000
echo Tabela:    http://localhost:8000/tabela
echo Detector:  http://localhost:5001/health
echo.
echo Kapatmak icin acilan CMD pencerelerini kapatin.
echo.

timeout /t 3 >nul
start http://localhost:8000

pause
