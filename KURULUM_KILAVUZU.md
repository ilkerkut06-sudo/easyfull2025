# EVO SMART LPR v70.0 - Kurulum Kılavuzu

## Windows Kurulum

### Adım 1: Python Kurulumu
1. https://www.python.org/downloads/ adresinden Python 3.10+ indirin
2. Kurulum sırasında **"Add Python to PATH"** seçeneğini İŞARETLEYİN!
3. Kurulumu tamamlayın

### Adım 2: Sistem Kurulumu
1. `KURULUM_WINDOWS.bat` dosyasını çift tıklayın
2. Kurulumun tamamlanmasını bekleyin

### Adım 3: PaddleOCR Kurulumu (Opsiyonel)
Komut satırında şunu çalıştırın:
```
pip install paddlepaddle paddleocr
```

### Adım 4: Sistemi Başlatma
1. `BASLAT.bat` dosyasını çift tıklayın
2. Dashboard otomatik açılacaktır: http://localhost:8000

---

## Sorun Giderme

### "pip bulunamadı" hatası
- Python kurulurken "Add Python to PATH" seçeneğini işaretlememişsiniz
- Çözüm: Python'u kaldırıp PATH seçeneğiyle yeniden kurun

### "Module not found" hatası
- Kurulum tamamlanmamış
- Çözüm: `KURULUM_WINDOWS.bat` dosyasını tekrar çalıştırın

### Kamera görüntüsü gelmiyor
- RTSP URL'si yanlış olabilir
- Çözüm: Dashboard > Cihazlar > Kamera ayarlarını kontrol edin

### PaddleOCR çalışmıyor
- PaddleOCR ayrı kurulum gerektirir
- Çözüm: `pip install paddlepaddle paddleocr` komutunu çalıştırın

---

## Sistem Gereksinimleri

**Minimum:**
- Windows 10 / Linux
- Intel i3 veya dengi
- 8 GB RAM
- 10 GB Disk alanı

**Önerilen:**
- Windows 10/11 / Ubuntu 20.04+
- Intel i5/i7 veya dengi
- 16 GB RAM
- NVIDIA GPU (CUDA destekli)
- SSD disk

---

## API Portları
- Backend API: http://localhost:8000
- Detector Stream: http://localhost:5001
- Dashboard: http://localhost:8000
- Tabela: http://localhost:8000/tabela

---

## Versiyon: v70.0 Ticari Sürüm
- Excel Import/Export (XLSX)
- PaddleOCR + EasyOCR desteği
- 4 Kamera desteği
- ROI plaka okuma alanı
- Otomatik GPU/CPU tespiti
