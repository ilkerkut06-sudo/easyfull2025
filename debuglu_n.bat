@echo off
setlocal
title EVO TEKNOLOJI - LPR SISTEM BASLATICI (DEBUG MODU)
color 0B
cls

echo ======================================================
echo   EVO SMART TEKNOLOJI - SISTEM KURULUM VE BASLATMA
echo ======================================================
echo.

:: ADIM 1: Python Kontrolü
echo [1/4] Python surumu kontrol ediliyor...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    color 0C
    echo [HATA] Python yuklu degil veya 'path'e eklenmemis!
    echo Lutfen Python'u kurup tekrar deneyin.
    pause
    exit
)
echo Python bulundu.
echo.

:: ADIM 2: Kütüphane Yükleme (Görselleştirildi)
echo [2/4] Gerekli kutuphaneler yukleniyor (requirements.txt)...
echo ------------------------------------------------------
if not exist requirements.txt (
    color 0C
    echo [HATA] 'requirements.txt' dosyasi bulunamadi!
    echo Lutfen dosyanin bat dosyasi ile ayni klasorde oldugundan emin olun.
    pause
    exit
)

:: BURADAKİ DEĞİŞİKLİK: >nul 2>&1 kaldırıldı. Artık ilerlemeyi göreceksin.
pip install -r requirements.txt

:: HATA YAKALAMA BLOGU
if %errorlevel% neq 0 (
    color 0C
    echo.
    echo ======================================================
    echo [KRITIK HATA] Kutuphaneler yuklenirken sorun olustu!
    echo ======================================================
    echo Olası Sebepler:
    echo 1. Internet baglantisi yok.
    echo 2. Python surumu uyumsuz.
    echo 3. requirements.txt icinde hatali bir paket ismi var.
    echo.
    echo Yukaridaki hata mesajini inceleyin.
    pause
    exit
)
echo.
echo [BASARILI] Tum kutuphaneler hazir.
echo ------------------------------------------------------
echo.

:: ADIM 3: Klasör Kontrolü
echo [3/4] Klasorler Kontrol Ediliyor...
if not exist captured_images (
    mkdir captured_images
    echo [BILGI] 'captured_images' klasoru olusturuldu.
) else (
    echo [BILGI] 'captured_images' klasoru zaten mevcut.
)
echo.

:: ADIM 4: Başlatma
echo [4/4] Sistem Baslatiliyor...
echo.

if exist backend\main.py (
    echo - Backend Baslatiliyor...
    start "LPR BACKEND (API)" cmd /k "python backend/main.py"
) else (
    color 0E
    echo [UYARI] backend/main.py bulunamadi! API baslatilamadi.
)

timeout /t 3 >nul

if exist lpr_engine\detector.py (
    echo - Yapay Zeka Motoru Baslatiliyor...
    start "LPR ENGINE (AI)" cmd /k "python lpr_engine/detector.py"
) else (
    color 0E
    echo [UYARI] lpr_engine/detector.py bulunamadi! AI baslatilamadi.
)

timeout /t 5 >nul

echo - Tarayici aciliyor...
start http://localhost:8000

echo.
echo ======================================================
echo [BILGI] Sistem aktif. Pencereyi simge durumuna kucultebilirsiniz.
echo ======================================================
pause