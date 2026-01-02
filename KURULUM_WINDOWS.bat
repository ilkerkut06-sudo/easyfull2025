@echo off
chcp 65001 >nul
title EVO SMART LPR - Kurulum

echo ======================================================
echo   EVO SMART TEKNOLOJI - WINDOWS KURULUM
echo ======================================================
echo.

REM Python yollarını kontrol et
set PYTHON_CMD=
set PIP_CMD=

REM Önce py launcher'ı dene (Windows Python Launcher)
py --version >nul 2>&1
if %errorlevel%==0 (
    set PYTHON_CMD=py
    set PIP_CMD=py -m pip
    echo [OK] Python Launcher bulundu
    goto :FOUND
)

REM Sonra python komutunu dene
python --version >nul 2>&1
if %errorlevel%==0 (
    set PYTHON_CMD=python
    set PIP_CMD=python -m pip
    echo [OK] Python bulundu
    goto :FOUND
)

REM python3 komutunu dene
python3 --version >nul 2>&1
if %errorlevel%==0 (
    set PYTHON_CMD=python3
    set PIP_CMD=python3 -m pip
    echo [OK] Python3 bulundu
    goto :FOUND
)

REM Standart Python yollarını kontrol et
if exist "C:\Python312\python.exe" (
    set PYTHON_CMD=C:\Python312\python.exe
    set PIP_CMD=C:\Python312\python.exe -m pip
    echo [OK] Python 3.12 bulundu
    goto :FOUND
)

if exist "C:\Python311\python.exe" (
    set PYTHON_CMD=C:\Python311\python.exe
    set PIP_CMD=C:\Python311\python.exe -m pip
    echo [OK] Python 3.11 bulundu
    goto :FOUND
)

if exist "C:\Python310\python.exe" (
    set PYTHON_CMD=C:\Python310\python.exe
    set PIP_CMD=C:\Python310\python.exe -m pip
    echo [OK] Python 3.10 bulundu
    goto :FOUND
)

REM AppData'daki Python'u kontrol et
for /d %%i in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
    if exist "%%i\python.exe" (
        set PYTHON_CMD=%%i\python.exe
        set PIP_CMD=%%i\python.exe -m pip
        echo [OK] Python bulundu: %%i
        goto :FOUND
    )
)

echo.
echo ======================================================
echo [HATA] Python bulunamadi!
echo ======================================================
echo.
echo Lutfen Python 3.10 veya uzeri yukleyin:
echo https://www.python.org/downloads/
echo.
echo Kurulum sirasinda "Add Python to PATH" secenegini
echo isaretlemeyi unutmayin!
echo.
pause
exit /b 1

:FOUND
echo.
echo Python Komutu: %PYTHON_CMD%
echo Pip Komutu: %PIP_CMD%
echo.

echo [1/5] Pip guncelleniyor...
%PIP_CMD% install --upgrade pip --quiet

echo [2/5] Temel kutuphaneler yukleniyor...
%PIP_CMD% install fastapi uvicorn[standard] flask requests psutil pydantic python-multipart --quiet

echo [3/5] Goruntu isleme kutuphaneleri yukleniyor...
%PIP_CMD% install opencv-python numpy --quiet

echo [4/5] AI/OCR kutuphaneleri yukleniyor (bu biraz surebilir)...
%PIP_CMD% install ultralytics easyocr --quiet

echo [5/5] Excel desteği yukleniyor...
%PIP_CMD% install openpyxl xlsxwriter --quiet

echo.
echo ======================================================
echo [TAMAMLANDI] Temel kurulum basarili!
echo ======================================================
echo.
echo NOT: PaddleOCR icin asagidaki komutu ayri calistirin:
echo %PIP_CMD% install paddlepaddle paddleocr
echo.
echo Sistemi baslatmak icin: BASLAT.bat
echo.
pause
