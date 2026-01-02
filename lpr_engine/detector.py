"""
EvoSmart LPR v60.0 - Performans Optimizasyonu
=============================================
- RTSP stream stabilizasyonu (bozuk kare sorunu çözüldü)
- Otomatik GPU/CPU tespit
- Düşük donanım desteği (i3 + 8GB RAM + dahili ekran kartı)
- Adaptive FPS ve çözünürlük
- 3 Performans Modu: EKO / NORMAL / TURBO
"""

import cv2
import time
import requests
import threading
import numpy as np
import re
import os
import warnings
import logging
import queue
import sys
import traceback
import gc

# ==========================================
# 🛑 HATA SUSTURUCU
# ==========================================
warnings.simplefilter('ignore')
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_VIDEOIO_DEBUG"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# FFMPEG Hataları için stderr yönlendirme
try:
    if sys.platform != 'win32':
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stderr.fileno())
except:
    pass

from flask import Flask, Response, send_from_directory
from ultralytics import YOLO
from collections import Counter, deque
from datetime import datetime
import easyocr

# PaddleOCR opsiyonel import
PADDLE_AVAILABLE = False
try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except ImportError:
    print("⚠️ PaddleOCR yüklü değil, sadece EasyOCR kullanılabilir")

# ==========================================
# 🔧 YAPILANDIRMA
# ==========================================
API_URL = "http://localhost:8000"
CURRENT_FILE_PATH = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_FILE_PATH))
IMAGE_FOLDER = os.path.join(PROJECT_ROOT, 'captured_images')

if not os.path.exists(IMAGE_FOLDER):
    os.makedirs(IMAGE_FOLDER)

app = Flask(__name__)
logging.getLogger('werkzeug').setLevel(logging.ERROR)

# ==========================================
# 🖥️ DONANIM TESPİT SİSTEMİ
# ==========================================
class HardwareDetector:
    """Sistem donanımını tespit eder ve en uygun ayarları belirler"""
    
    def __init__(self):
        self.has_cuda = False
        self.has_mps = False  # Apple Silicon
        self.cpu_cores = os.cpu_count() or 4
        self.device = 'cpu'
        self._detect()
    
    def _detect(self):
        # CUDA (NVIDIA GPU) kontrolü
        try:
            import torch
            if torch.cuda.is_available():
                self.has_cuda = True
                self.device = 'cuda'
                gpu_name = torch.cuda.get_device_name(0)
                print(f"✅ NVIDIA GPU Bulundu: {gpu_name}")
                return
        except:
            pass
        
        # MPS (Apple Silicon) kontrolü
        try:
            import torch
            if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.has_mps = True
                self.device = 'mps'
                print("✅ Apple Silicon GPU Bulundu")
                return
        except:
            pass
        
        # CPU - OpenCV optimizasyonları
        print(f"ℹ️ CPU Modu Aktif ({self.cpu_cores} çekirdek)")
        
        # OpenCV thread optimizasyonu
        cv2.setNumThreads(min(self.cpu_cores, 4))
        
        # NumPy/OpenCV SIMD optimizasyonları
        os.environ["OMP_NUM_THREADS"] = str(min(self.cpu_cores, 4))
        os.environ["OPENBLAS_NUM_THREADS"] = str(min(self.cpu_cores, 4))
    
    def get_ocr_gpu_setting(self):
        """EasyOCR için GPU ayarı"""
        return self.has_cuda  # Sadece CUDA destekleniyor EasyOCR'da

# Global donanım dedektörü
HARDWARE = HardwareDetector()

# ==========================================
# ⚙️ PERFORMANS MODU YÖNETİCİSİ
# ==========================================
class PerformanceConfig:
    """
    Performans modları:
    - low (EKO): i3 + 8GB RAM + dahili ekran kartı için optimize
    - medium (NORMAL): Orta seviye sistemler
    - high (TURBO): Güçlü sistemler / GPU
    """
    
    PRESETS = {
        'low': {
            'frame_skip': 2,           # Her 2 frame'de 1 işle (hızlandırıldı)
            'detection_interval': 0.08, # 80ms aralık (hızlandırıldı)
            'ocr_workers': 2,           # 2 OCR worker (hızlandırıldı)
            'resolution': (640, 480),   # Daha iyi çözünürlük (plaka okunabilirliği için)
            'jpeg_quality': 50,         # Düşük JPEG kalitesi
            'yolo_conf': 0.25,          # Daha düşük güven eşiği (daha fazla tespit)
            'yolo_imgsz': 416,          # Orta model girişi (daha iyi tespit)
            'buffer_size': 4,           # Daha büyük buffer
            'motion_threshold': 400,    # Daha düşük hareket eşiği (hızlı tepki)
            'plate_confirm_count': 2,   # 2 okuma ile kesinleştir
        },
        'medium': {
            'frame_skip': 1,
            'detection_interval': 0.06,
            'ocr_workers': 2,
            'resolution': (640, 480),
            'jpeg_quality': 60,
            'yolo_conf': 0.22,
            'yolo_imgsz': 480,
            'buffer_size': 4,
            'motion_threshold': 350,
            'plate_confirm_count': 2,
        },
        'high': {
            'frame_skip': 1,
            'detection_interval': 0.04,
            'ocr_workers': 3,
            'resolution': (640, 480),
            'jpeg_quality': 70,
            'yolo_conf': 0.20,
            'yolo_imgsz': 640,
            'buffer_size': 5,
            'motion_threshold': 250,
            'plate_confirm_count': 2,
        }
    }
    
    def __init__(self):
        self.current_mode = 'low'  # Varsayılan: düşük donanım için
        self._load_from_api()
    
    def _load_from_api(self):
        """API'den performans modunu yükle"""
        try:
            res = requests.get(f"{API_URL}/api/settings", timeout=1)
            if res.status_code == 200:
                data = res.json()
                mode = data.get('mode', 'low')
                if mode in self.PRESETS:
                    self.current_mode = mode
        except Exception as e:
            print(f"   ⚠️ API bağlantısı yok, varsayılan mod kullanılıyor: {e}")
        print(f"📊 Performans Modu: {self.current_mode.upper()}")
    
    def get(self, key):
        return self.PRESETS[self.current_mode].get(key)
    
    def reload(self):
        """Ayarları yeniden yükle"""
        self._load_from_api()

# Global performans ayarları
PERF = PerformanceConfig()

# ==========================================
# 🔒 THREAD-SAFE BUFFER
# ==========================================
jpeg_buffers = {}
raw_frames = {}
detection_overlays = {}
buffer_lock = threading.RLock()  # Reentrant lock kullanıyoruz

# ==========================================
# 📦 MODEL YÜKLEME
# ==========================================

# Model klasörlerini oluştur
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
EASYOCR_MODELS_DIR = os.path.join(MODELS_DIR, 'easyocr')
YOLO_MODELS_DIR = os.path.join(MODELS_DIR, 'yolo')
PADDLE_MODELS_DIR = os.path.join(MODELS_DIR, 'paddle')

for d in [MODELS_DIR, EASYOCR_MODELS_DIR, YOLO_MODELS_DIR, PADDLE_MODELS_DIR]:
    if not os.path.exists(d):
        os.makedirs(d)
        print(f"   📁 Klasör oluşturuldu: {d}")

# EasyOCR model kontrolü bypass - internetten indirme kontrolünü kapat
os.environ['EASYOCR_MODULE_PATH'] = EASYOCR_MODELS_DIR
os.environ['DISABLE_MODEL_SOURCE_CHECK'] = 'True'

def check_easyocr_models():
    """EasyOCR modellerinin varlığını kontrol et"""
    required_files = [
        os.path.join(EASYOCR_MODELS_DIR, 'craft_mlt_25k.pth'),  # Detection model
        os.path.join(EASYOCR_MODELS_DIR, 'english_g2.pth'),     # Recognition model
    ]
    # Alternatif dosya isimleri de kontrol et
    alt_files = [
        os.path.join(EASYOCR_MODELS_DIR, 'craft_mlt_25k.zip'),
        os.path.join(EASYOCR_MODELS_DIR, 'english_g2.zip'),
    ]
    return all(os.path.exists(f) for f in required_files) or all(os.path.exists(f) for f in alt_files)

def show_download_progress(block_num, block_size, total_size):
    """İndirme ilerleme göstergesi"""
    downloaded = block_num * block_size
    percent = min(100, (downloaded * 100) // total_size) if total_size > 0 else 0
    bar_len = 30
    filled = int(bar_len * percent // 100)
    bar = '█' * filled + '░' * (bar_len - filled)
    print(f"\r   [{bar}] %{percent} ({downloaded//(1024*1024)}MB/{total_size//(1024*1024)}MB)", end='', flush=True)

print("\n" + "="*50)
print("   EvoSmart LPR v60.0 - Performans Optimizasyonu")
print("="*50 + "\n")

# ==========================================
# 1. YOLO MODEL
# ==========================================
print(">> 1. YOLO Model Kontrol Ediliyor...")

# Önce proje içindeki modeli kontrol et
MODEL_PATH = os.path.join(PROJECT_ROOT, 'lpr_engine', 'plate_model.pt')
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(PROJECT_ROOT, 'plate_model.pt')
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(YOLO_MODELS_DIR, 'plate_model.pt')

if os.path.exists(MODEL_PATH):
    print(f"   📁 Model bulundu: {os.path.basename(MODEL_PATH)}")
    print("   ⏳ Yükleniyor...", end=' ', flush=True)
    GLOBAL_YOLO = YOLO(MODEL_PATH)
    TARGET_CLASSES = [0]
    print("✅")
    print("   ✅ Özel Plaka Modeli Aktif")
else:
    # Varsayılan YOLO modeli
    default_yolo = os.path.join(YOLO_MODELS_DIR, 'yolov8n.pt')
    if os.path.exists(default_yolo):
        print(f"   📁 Varsayılan model bulundu")
        GLOBAL_YOLO = YOLO(default_yolo)
    else:
        print("   ⚠️ Model bulunamadı, indiriliyor...")
        GLOBAL_YOLO = YOLO("yolov8n.pt")
        # İndirilen modeli models klasörüne kopyala
        try:
            import shutil
            downloaded_path = os.path.expanduser("~/.cache/ultralytics/yolov8n.pt")
            if os.path.exists(downloaded_path):
                shutil.copy(downloaded_path, default_yolo)
        except:
            pass
    TARGET_CLASSES = [2, 3]
    print("   ⚠️ Standart Model (yolov8n) Aktif")

# Model optimizasyonu
if HARDWARE.has_cuda:
    GLOBAL_YOLO.to('cuda')
    print("   🚀 CUDA FP16 Optimizasyonu Aktif")

# ==========================================
# 2. OCR MODELLERİ (EasyOCR + PaddleOCR)
# ==========================================
GLOBAL_READER = None  # EasyOCR
GLOBAL_PADDLE = None  # PaddleOCR
CURRENT_OCR_ENGINE = 'easyocr'

def get_ocr_engine_setting():
    """API'den OCR engine ayarını al"""
    try:
        res = requests.get(f"{API_URL}/api/settings", timeout=1)
        if res.status_code == 200:
            return res.json().get('ocr_engine', 'easyocr')
    except:
        pass
    return 'easyocr'

print("\n>> 2. OCR Modelleri Yükleniyor...")

# EasyOCR
print("   [EasyOCR]", end=' ', flush=True)
models_exist = check_easyocr_models()

if models_exist:
    print("Model bulundu...", end=' ', flush=True)
else:
    print("İndiriliyor...", end=' ', flush=True)

try:
    GLOBAL_READER = easyocr.Reader(
        ['en'], 
        gpu=HARDWARE.get_ocr_gpu_setting(),
        verbose=not models_exist,
        quantize=True,
        model_storage_directory=EASYOCR_MODELS_DIR,
        download_enabled=not models_exist
    )
    
    print("✅")
except Exception as e:
    print(f"❌ Hata: {e}")
    GLOBAL_READER = None

# PaddleOCR - Model download kontrolü ile
GLOBAL_PADDLE = None
if PADDLE_AVAILABLE:
    print("   [PaddleOCR] Başlatılıyor...", flush=True)
    
    # Model dizinlerini kontrol et
    paddle_det_dir = os.path.join(MODELS_DIR, 'paddle_det')
    paddle_rec_dir = os.path.join(MODELS_DIR, 'paddle_rec')
    paddle_cls_dir = os.path.join(MODELS_DIR, 'paddle_cls')
    
    # Dizinleri oluştur
    for d in [paddle_det_dir, paddle_rec_dir, paddle_cls_dir]:
        os.makedirs(d, exist_ok=True)
    
    # Model var mı kontrol et
    det_model_exists = len([f for f in os.listdir(paddle_det_dir) if f.endswith('.pdmodel') or f.endswith('.onnx')]) > 0
    rec_model_exists = len([f for f in os.listdir(paddle_rec_dir) if f.endswith('.pdmodel') or f.endswith('.onnx')]) > 0
    
    if det_model_exists and rec_model_exists:
        print("      ✅ Modeller mevcut, yükleniyor...", flush=True)
    else:
        print("      ⬇️ Modeller bulunamadı, indiriliyor (bu biraz sürebilir)...", flush=True)
    
    try:
        # PaddleOCR başlat - modeller otomatik indirilecek
        GLOBAL_PADDLE = PaddleOCR(
            use_angle_cls=False,
            lang='en',
            use_gpu=HARDWARE.has_cuda,
            det_model_dir=paddle_det_dir if det_model_exists else None,
            rec_model_dir=paddle_rec_dir if rec_model_exists else None,
        )
        print("   [PaddleOCR] ✅ Hazır")
    except Exception as e:
        print(f"   [PaddleOCR] ❌ Hata: {e}")
        GLOBAL_PADDLE = None
else:
    print("   [PaddleOCR] ⚠️ Yüklü değil (pip install paddleocr)")

# Hangi OCR engine kullanılacak
CURRENT_OCR_ENGINE = get_ocr_engine_setting()
print(f"\n   🔧 Aktif OCR: {CURRENT_OCR_ENGINE.upper()}")
print("")


# ==========================================
# 🎨 DİJİTAL PLAKA ÇİZİCİ
# ==========================================
def draw_digital_plate(img, text, center_x, center_y, scale=1.0):
    """Ekrana dijital plaka çizer"""
    if not text:
        return
    
    w = int(260 * scale)
    h = int(55 * scale)
    x = int(center_x - w // 2)
    y = int(center_y - h // 2)
    
    # Gölge
    overlay = img.copy()
    cv2.rectangle(overlay, (x+5, y+5), (x+w+5, y+h+5), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
    
    # Zemin ve Çerçeve
    cv2.rectangle(img, (x, y), (x+w, y+h), (245, 245, 245), -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), (20, 20, 20), 2)
    
    # TR Mavi Şerit
    blue_width = int(w * 0.12)
    cv2.rectangle(img, (x, y), (x+blue_width, y+h), (180, 50, 40), -1)
    
    # "TR" Yazısı
    cv2.putText(img, "TR", (x + 5, y + int(h*0.75)), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (255, 255, 255), 2)
    
    # Plaka Metni
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.3 * scale
    thickness = 3
    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
    
    text_center_x = x + blue_width + (w - blue_width) // 2
    text_origin_x = text_center_x - text_w // 2
    text_origin_y = y + (h + text_h) // 2 - 4
    
    cv2.putText(img, text, (int(text_origin_x), int(text_origin_y)), 
                font, font_scale, (10, 10, 10), thickness, cv2.LINE_AA)


# ==========================================
# 🧹 PLAKA TEMİZLEYİCİ
# ==========================================
class TRPlateCleaner:
    """Türk plaka formatı temizleyici ve doğrulayıcı"""
    
    NUM_TO_LETTER = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '8': 'B', '4': 'A', '6': 'G'}
    LETTER_TO_NUM = {'O': '0', 'D': '0', 'Q': '0', 'U': '0', 'Z': '2', 'I': '1', 'L': '1', 'B': '8', 'S': '5', 'G': '6'}
    
    @staticmethod
    def clean(text):
        if not text:
            return None
        
        # Sadece alfanumerik karakterler
        raw = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        # Uzunluk kontrolü (7-8 karakter: 34ABC123 veya 34AB1234)
        if len(raw) < 7 or len(raw) > 9:
            return None
        
        # 9 karakter ise son karakter muhtemelen gürültü
        if len(raw) == 9 and raw[-1] in ['1', 'I', 'J', 'L', '7']:
            raw = raw[:-1]
        
        if len(raw) < 7:
            return None
        
        chars = list(raw)
        
        # İlk 2 karakter rakam olmalı (il kodu)
        if chars[0] in TRPlateCleaner.LETTER_TO_NUM:
            chars[0] = TRPlateCleaner.LETTER_TO_NUM[chars[0]]
        if chars[1] in TRPlateCleaner.LETTER_TO_NUM:
            chars[1] = TRPlateCleaner.LETTER_TO_NUM[chars[1]]
        
        # Son karakter rakam olmalı
        if chars[-1] in TRPlateCleaner.LETTER_TO_NUM:
            chars[-1] = TRPlateCleaner.LETTER_TO_NUM[chars[-1]]
        
        # 3. karakter harf olmalı
        if len(chars) > 2 and chars[2] in TRPlateCleaner.NUM_TO_LETTER:
            chars[2] = TRPlateCleaner.NUM_TO_LETTER[chars[2]]
        
        final = "".join(chars)
        
        # Türk plaka formatı: 2 rakam + 1-3 harf + 2-4 rakam
        if re.match(r'^\d{2}[A-Z]{1,3}\d{2,4}$', final):
            return final
        
        return None


# ==========================================
# 📹 RTSP STREAM OPTİMİZASYONU
# ==========================================
class RTSPStreamReader:
    """
    RTSP stream okuyucu - Bozuk kare sorununu çözer
    
    Özellikler:
    - Ayrı thread'de frame okuma (buffer birikimi önlenir)
    - Otomatik reconnection
    - Frame skip desteği
    - Adaptive buffer yönetimi
    """
    
    def __init__(self, url, camera_id):
        self.url = url
        self.camera_id = camera_id
        self.cap = None
        self.frame = None
        self.frame_lock = threading.Lock()
        self.running = False
        self.connected = False
        self.last_frame_time = 0
        self.frame_count = 0
        self.error_count = 0
        self.reader_thread = None
    
    def _build_capture(self):
        """OpenCV VideoCapture oluştur - RTSP için optimize"""
        
        # RTSP için özel ayarlar - daha agresif optimizasyon
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|"
            "buffer_size;524288|"     # 512KB buffer (daha küçük)
            "max_delay;200000|"       # 200ms max delay (daha hızlı)
            "stimeout;3000000|"       # 3 saniye timeout
            "reorder_queue_size;0|"   # Reorder queue kapalı
            "fflags;nobuffer+discardcorrupt|"  # Buffer'sız + bozuk frame'leri at
            "flags;low_delay|"        # Düşük gecikme modu
            "analyzeduration;1000000" # 1 saniye analiz süresi
        )
        
        try:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            
            if cap.isOpened():
                # Buffer boyutunu minimize et
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                # FPS limiti
                cap.set(cv2.CAP_PROP_FPS, 15)
                # Çözünürlük (varsa)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return cap
        except Exception as e:
            print(f"❌ RTSP bağlantı hatası: {e}")
        return None
    
    def _reader_loop(self):
        """Frame okuma döngüsü - ayrı thread'de çalışır"""
        reconnect_delay = 1
        
        while self.running:
            if not self.connected or self.cap is None:
                # Bağlantı kur
                self.cap = self._build_capture()
                if self.cap and self.cap.isOpened():
                    self.connected = True
                    self.error_count = 0
                    reconnect_delay = 1
                    print(f"✅ [{self.camera_id}] RTSP Bağlandı")
                else:
                    self.connected = False
                    time.sleep(reconnect_delay)
                    reconnect_delay = min(reconnect_delay * 2, 10)  # Max 10 saniye
                    continue
            
            try:
                # Buffer temizleme - eski frame'leri atla
                for _ in range(2):
                    self.cap.grab()
                
                ret, frame = self.cap.read()
                
                if not ret or frame is None:
                    self.error_count += 1
                    if self.error_count > 5:  # Daha hızlı reconnect
                        print(f"⚠️ [{self.camera_id}] Bağlantı koptu, yeniden bağlanıyor...")
                        self.connected = False
                        if self.cap:
                            try:
                                self.cap.release()
                            except:
                                pass
                        self.cap = None
                    time.sleep(0.01)
                    continue
                
                # Frame'i kaydet
                with self.frame_lock:
                    self.frame = frame
                    self.last_frame_time = time.time()
                    self.frame_count += 1
                
                self.error_count = 0
                
                # CPU kullanımını azaltmak için küçük bekleme
                time.sleep(0.01)
                
            except Exception as e:
                self.error_count += 1
                if self.error_count > 5:
                    self.connected = False
                time.sleep(0.1)
    
    def start(self):
        """Stream okumayı başlat"""
        self.running = True
        self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader_thread.start()
    
    def stop(self):
        """Stream okumayı durdur"""
        self.running = False
        if self.reader_thread:
            self.reader_thread.join(timeout=2)
        if self.cap:
            self.cap.release()
    
    def get_frame(self):
        """Son frame'i al"""
        with self.frame_lock:
            if self.frame is not None:
                # Frame'in kopyasını döndür
                return self.frame.copy(), self.connected
            return None, self.connected
    
    def is_stale(self, max_age=2.0):
        """Frame'in bayat olup olmadığını kontrol et"""
        return time.time() - self.last_frame_time > max_age


# ==========================================
# 🔍 OCR WORKER
# ==========================================
class OCRWorker(threading.Thread):
    """Plaka OCR işçisi"""
    
    def __init__(self, worker_id):
        super().__init__()
        self.daemon = True
        self.worker_id = worker_id
        self.processed = 0
    
    def run(self):
        print(f"   >> OCR Worker #{self.worker_id} Hazır")
        
        while True:
            try:
                task = ocr_queue.get(timeout=1)
                if task is None:
                    break
                self.process(*task)
                self.processed += 1
                ocr_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                try:
                    ocr_queue.task_done()
                except:
                    pass
    
    def process(self, camera, crop_img, full_frame):
        """Plaka görüntüsünü işle ve OCR yap"""
        try:
            # 1. Görüntü ön işleme (optimize edildi)
            h, w = crop_img.shape[:2]
            
            # Minimum boyut kontrolü
            if w < 60 or h < 15:
                return
            
            # Crop'u büyüt (1.5x - 2x yerine daha hızlı)
            scale = min(2.0, 200 / w)  # Max 200px genişlik
            img = cv2.resize(crop_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            
            # Gri tonlama
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Basit kontrast artırma (CLAHE yerine daha hızlı)
            gray = cv2.convertScaleAbs(gray, alpha=1.3, beta=10)
            
            # Kenar ekleme (daha küçük)
            img_final = cv2.copyMakeBorder(gray, 10, 10, 10, 10, 
                                           cv2.BORDER_CONSTANT, value=255)
            
            # 2. OCR - Engine seçimine göre
            merged_text = ""
            avg_conf = 0.0
            
            if CURRENT_OCR_ENGINE == 'paddleocr' and GLOBAL_PADDLE:
                # PaddleOCR
                try:
                    result = GLOBAL_PADDLE.ocr(img_final, cls=False)
                    if result and result[0]:
                        texts = []
                        confs = []
                        for line in result[0]:
                            if line and len(line) > 1:
                                text = line[1][0] if isinstance(line[1], tuple) else str(line[1])
                                conf = line[1][1] if isinstance(line[1], tuple) else 0.8
                                if conf > 0.25:
                                    texts.append(text)
                                    confs.append(conf)
                        merged_text = ''.join(texts)
                        avg_conf = sum(confs) / len(confs) if confs else 0
                except:
                    pass
            else:
                # EasyOCR (varsayılan)
                if GLOBAL_READER:
                    results = GLOBAL_READER.readtext(img_final, detail=1, paragraph=False, batch_size=1)
                    if results:
                        texts = []
                        confs = []
                        for (_, text, conf) in results:
                            if conf < 0.25:
                                continue
                            if any(skip in text.upper() for skip in ["WEBCAM", "CAM", "HTTP"]):
                                continue
                            texts.append(text)
                            confs.append(conf)
                        merged_text = ''.join(texts)
                        avg_conf = sum(confs) / len(confs) if confs else 0
            
            if len(merged_text) < 4:
                return
            
            # 3. Plaka temizleme ve doğrulama
            cleaned = TRPlateCleaner.clean(merged_text)
            
            if not cleaned:
                return
            
            # 4. Spam kontrolü (aynı plaka 10 saniye içinde tekrar okunmasın)
            current_time = time.time()
            if (cleaned == camera.last_sent_plate and 
                current_time - camera.last_sent_time < 10.0):
                return
            
            # 5. Buffer'a ekle ve oylama yap
            camera.plate_buffer.append(cleaned)
            
            # Hızlı onay: 2 aynı okuma = kesinleşti (performans ayarından al)
            confirm_count = PERF.get('plate_confirm_count') or 2
            
            if len(camera.plate_buffer) >= confirm_count:
                # En sık görülen plakayı bul
                most_common, matches = Counter(camera.plate_buffer).most_common(1)[0]
                
                if matches >= confirm_count:  # Gerekli sayıda eşleşme
                    # Plaka kesinleşti!
                    print(f"\n🚀 [{camera.camera_id}] PLAKA: {most_common} (Güven: %{int(avg_conf*100)})")
                    
                    # Görüntü kaydet
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"{most_common}_{ts}_{camera.camera_id}.jpg"
                    try:
                        cv2.imwrite(os.path.join(IMAGE_FOLDER, filename), full_frame)
                    except:
                        pass
                    
                    # API'ye gönder (ayrı thread'de)
                    threading.Thread(
                        target=camera.send_to_api, 
                        args=(most_common, filename),
                        daemon=True
                    ).start()
                    
                    # State güncelle
                    camera.last_sent_plate = most_common
                    camera.last_sent_time = current_time
                    camera.plate_buffer.clear()
                    
                    # OCR kuyruğunu temizle (aynı plaka için gereksiz işlem olmasın)
                    with ocr_queue.mutex:
                        ocr_queue.queue.clear()
                    
                    # Overlay güncelle
                    with buffer_lock:
                        if camera.camera_id in detection_overlays:
                            detection_overlays[camera.camera_id]['text'] = most_common
                            detection_overlays[camera.camera_id]['timer'] = current_time + 4.0
                else:
                    # Kararsızlık - son 1 sonucu tut (daha hızlı tepki)
                    camera.plate_buffer = camera.plate_buffer[-1:]
            
        except Exception as e:
            pass  # Sessizce devam et


# OCR Kuyruğu
ocr_queue = queue.Queue(maxsize=PERF.get('buffer_size') or 5)


# ==========================================
# 📷 KAMERA STREAM
# ==========================================
class CameraStream(threading.Thread):
    """Kamera stream yöneticisi"""
    
    def __init__(self, slot):
        super().__init__()
        self.daemon = True
        self.slot_id = slot
        self.camera_id = f"CAM-0{slot}"
        self.config = None
        self.cap = None
        self.rtsp_reader = None
        self.running = True
        self.is_connected = False
        self.cap_lock = threading.Lock()
        
        # Plaka okuma state
        self.plate_buffer = []
        self.last_sent_plate = ""
        self.last_sent_time = 0
        
        # Performans sayaçları
        self.frame_count = 0
        self.skip_counter = 0
        
        # Başlangıç frame'i
        self._update_status_frame("BAŞLATILIYOR")
    
    def _update_status_frame(self, text):
        """Durum frame'i oluştur"""
        res = PERF.get('resolution')
        img = np.zeros((res[1], res[0], 3), dtype=np.uint8)
        
        # Metin
        cv2.putText(img, text, (res[0]//4, res[1]//2), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
        cv2.putText(img, self.camera_id, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        _, jpeg = cv2.imencode('.jpg', img, 
                               [cv2.IMWRITE_JPEG_QUALITY, PERF.get('jpeg_quality')])
        
        with buffer_lock:
            jpeg_buffers[self.camera_id] = jpeg.tobytes()
    
    def update_config(self, new_config):
        """Kamera konfigürasyonunu güncelle"""
        if self.config == new_config:
            return
        
        with self.cap_lock:
            # Eski bağlantıyı kapat
            if self.rtsp_reader:
                self.rtsp_reader.stop()
                self.rtsp_reader = None
            if self.cap:
                self.cap.release()
                self.cap = None
            
            self.config = new_config
            self.is_connected = False
        
        if new_config:
            print(f"[{self.camera_id}] Yapılandırıldı: {new_config['name']}")
        else:
            self._update_status_frame("SLOT BOŞ")
    
    def _connect(self):
        """Kameraya bağlan"""
        with self.cap_lock:
            try:
                src = self.config['source']
                cam_type = self.config['type']
                
                if cam_type == 'WEBCAM':
                    # Webcam bağlantısı
                    if str(src).isdigit():
                        src = int(src)
                    
                    if sys.platform == 'win32':
                        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
                    else:
                        self.cap = cv2.VideoCapture(src)
                    
                    if self.cap.isOpened():
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        self.cap.set(cv2.CAP_PROP_FPS, 30)
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        self.is_connected = True
                        return True
                
                else:
                    # RTSP bağlantısı
                    url = src
                    if self.config.get('rtsp_user'):
                        url = src.replace(
                            "rtsp://", 
                            f"rtsp://{self.config['rtsp_user']}:{self.config['rtsp_pass']}@"
                        )
                    
                    print(f"[{self.camera_id}] RTSP Bağlanıyor: {url[:50]}...")
                    
                    # Optimize RTSP reader kullan
                    self.rtsp_reader = RTSPStreamReader(url, self.camera_id)
                    self.rtsp_reader.start()
                    
                    # Bağlantı bekle
                    for _ in range(30):  # 3 saniye bekle
                        time.sleep(0.1)
                        if self.rtsp_reader.connected:
                            self.is_connected = True
                            return True
                    
                    print(f"⚠️ [{self.camera_id}] RTSP bağlantı zaman aşımı")
                    
            except Exception as e:
                print(f"❌ [{self.camera_id}] Bağlantı hatası: {e}")
            
            self.is_connected = False
            return False
    
    def send_to_api(self, plate, image_filename):
        """Plaka bilgisini API'ye gönder"""
        try:
            response = requests.post(
                f"{API_URL}/api/log-plate",
                json={
                    "plate": plate,
                    "confidence": 0.99,
                    "camera_id": self.camera_id,
                    "image_path": f"{API_URL}/images/{image_filename}"
                },
                timeout=2
            )
            
            if response.status_code == 200:
                data = response.json()
                if data.get("gate_opened"):
                    print(f"   🚪 Kapı Açıldı!")
                    
        except Exception as e:
            pass
    
    def run(self):
        """Ana döngü"""
        frame_skip = PERF.get('frame_skip')
        target_res = PERF.get('resolution')
        jpeg_quality = PERF.get('jpeg_quality')
        
        while self.running:
            # Konfigürasyon yoksa bekle
            if not self.config:
                time.sleep(1)
                continue
            
            # Bağlantı yoksa bağlan
            if not self.is_connected:
                self._update_status_frame("BAĞLANIYOR...")
                if not self._connect():
                    time.sleep(2)
                    continue
                
                # Overlay başlat
                with buffer_lock:
                    detection_overlays[self.camera_id] = {
                        'boxes': [], 
                        'text': '', 
                        'timer': 0
                    }
            
            # Frame oku
            frame = None
            
            if self.rtsp_reader:
                # RTSP
                frame, connected = self.rtsp_reader.get_frame()
                if not connected or frame is None:
                    if self.rtsp_reader.is_stale():
                        self.is_connected = False
                    time.sleep(0.01)
                    continue
            elif self.cap:
                # Webcam
                with self.cap_lock:
                    if self.cap and self.cap.isOpened():
                        ret, frame = self.cap.read()
                        if not ret:
                            self.is_connected = False
                            continue
            
            if frame is None:
                continue
            
            self.frame_count += 1
            
            # Frame skip (performans için)
            self.skip_counter += 1
            process_this_frame = (self.skip_counter >= frame_skip)
            if process_this_frame:
                self.skip_counter = 0
            
            # Çözünürlük ölçekleme
            frame = cv2.resize(frame, target_res, interpolation=cv2.INTER_NEAREST)
            
            # Buffer'a ekle
            with buffer_lock:
                raw_frames[self.camera_id] = frame.copy()
                
                # Display frame oluştur
                display_frame = frame.copy()
                
                # Overlay çiz
                overlay_data = detection_overlays.get(self.camera_id, {})
                boxes = overlay_data.get('boxes', [])
                plate_text = overlay_data.get('text', '')
                timer = overlay_data.get('timer', 0)
                
                # Tespit kutuları
                for (x1, y1, x2, y2) in boxes:
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Dijital plaka animasyonu
                if plate_text and time.time() < timer:
                    h, w = display_frame.shape[:2]
                    remaining = timer - time.time()
                    elapsed = 4.0 - remaining
                    
                    # Animasyon ölçeği
                    anim_scale = 1.0
                    if elapsed < 0.3:
                        anim_scale = elapsed / 0.3
                    elif remaining < 0.5:
                        anim_scale = remaining / 0.5
                    
                    if anim_scale > 0.1:
                        draw_digital_plate(
                            display_frame, 
                            plate_text,
                            center_x=w // 2,
                            center_y=h - 60,
                            scale=1.0 * anim_scale
                        )
                
                # Kamera adı
                if self.config:
                    cv2.putText(display_frame, self.config['name'], (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # JPEG encode
                _, jpeg = cv2.imencode('.jpg', display_frame, 
                                       [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                jpeg_buffers[self.camera_id] = jpeg.tobytes()
            
            # CPU rahatlatma
            time.sleep(0.005)


# ==========================================
# 🔍 MERKEZ DEDEKTÖR
# ==========================================
class CentralDetector(threading.Thread):
    """Merkezi plaka tespit motoru"""
    
    def __init__(self):
        super().__init__()
        self.daemon = True
        self.last_detection = 0
        self.prev_frames = {}
        self.motion_detected = {}
        self.roi_cache = {}
        self.roi_last_check = 0
    
    def load_roi_settings(self):
        """ROI ayarlarını API'den yükle"""
        try:
            res = requests.get(f"{API_URL}/api/camera/roi-all", timeout=1)
            if res.status_code == 200:
                data = res.json()
                # JSON key'leri int'e çevir
                self.roi_cache = {int(k): v for k, v in data.items()} if data else {}
        except Exception as e:
            pass  # Sessizce devam et, ROI olmadan da çalışır
    
    def get_roi_for_camera(self, cam_id):
        """Kamera için ROI döndür"""
        try:
            slot = int(cam_id.split("-")[1])
            if slot in self.roi_cache:
                roi_data = self.roi_cache[slot]
                if roi_data.get('enabled') and roi_data.get('roi'):
                    return roi_data['roi']
        except:
            pass
        return None
    
    def run(self):
        print(">> Dedektör Devrede (Grid-Based YOLO + ROI)")
        
        detection_interval = PERF.get('detection_interval')
        motion_threshold = PERF.get('motion_threshold')
        yolo_conf = PERF.get('yolo_conf')
        yolo_imgsz = PERF.get('yolo_imgsz')
        
        # Hareket algılama için kernel
        blur_kernel = (11, 11)
        
        # Grid boyutları (2x2 grid, her kamera için boyut)
        GRID_CELL_W = 640
        GRID_CELL_H = 480
        
        # ROI ayarlarını yükle
        self.load_roi_settings()
        
        while True:
            # Interval kontrolü
            current_time = time.time()
            elapsed = current_time - self.last_detection
            if elapsed < detection_interval:
                time.sleep(0.005)
                continue
            
            self.last_detection = current_time
            
            # Aktif kameraları al
            with buffer_lock:
                active_cams = list(raw_frames.items())
            
            if not active_cams:
                time.sleep(0.01)
                continue
            
            # ROI ayarlarını periyodik olarak yükle (her 30 saniyede)
            if current_time - self.roi_last_check > 30:
                self.load_roi_settings()
                self.roi_last_check = current_time
            
            # Tek kamera varsa doğrudan işle
            if len(active_cams) == 1:
                self._process_single_camera(active_cams[0], blur_kernel, motion_threshold, yolo_conf, yolo_imgsz)
            else:
                # Çoklu kamera: Grid-based detection
                self._process_grid_cameras(active_cams, blur_kernel, motion_threshold, yolo_conf, yolo_imgsz, GRID_CELL_W, GRID_CELL_H)
            
            # Bellek temizliği (her 100 iterasyonda)
            if int(current_time) % 100 == 0:
                gc.collect()
    
    def _process_single_camera(self, cam_data, blur_kernel, motion_threshold, yolo_conf, yolo_imgsz):
        """Tek kamera için optimized processing"""
        cam_id, frame = cam_data
        
        try:
            # 1. Hareket algılama
            small_frame = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_NEAREST)
            gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, blur_kernel, 0)
            
            if cam_id not in self.prev_frames:
                self.prev_frames[cam_id] = gray
                return
            
            delta = cv2.absdiff(self.prev_frames[cam_id], gray)
            thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)[1]
            motion_level = np.count_nonzero(thresh)
            self.prev_frames[cam_id] = gray
            
            scaled_threshold = motion_threshold // 16
            if motion_level < scaled_threshold:
                with buffer_lock:
                    if cam_id in detection_overlays:
                        detection_overlays[cam_id]['boxes'] = []
                return
            
            # 2. ROI kontrolü
            roi = self.get_roi_for_camera(cam_id)
            detection_frame = frame
            roi_offset = (0, 0)
            
            if roi and roi.get('x1') is not None:
                frame_h, frame_w = frame.shape[:2]
                scale_x = frame_w / 640.0
                scale_y = frame_h / 480.0
                
                rx1 = int(max(0, roi['x1'] * scale_x))
                ry1 = int(max(0, roi['y1'] * scale_y))
                rx2 = int(min(frame_w, roi['x2'] * scale_x))
                ry2 = int(min(frame_h, roi['y2'] * scale_y))
                
                if rx2 > rx1 and ry2 > ry1:
                    detection_frame = frame[ry1:ry2, rx1:rx2]
                    roi_offset = (rx1, ry1)
            
            # 3. YOLO ile plaka tespiti
            results = GLOBAL_YOLO(
                detection_frame, 
                conf=yolo_conf, 
                classes=TARGET_CLASSES, 
                imgsz=yolo_imgsz,
                verbose=False,
                half=HARDWARE.has_cuda
            )
            
            self._process_detections(results, cam_id, frame, roi_offset)
            
        except Exception as e:
            pass
    
    def _process_grid_cameras(self, active_cams, blur_kernel, motion_threshold, yolo_conf, yolo_imgsz, cell_w, cell_h):
        """Çoklu kamera için grid-based processing - TEK YOLO ÇAĞRISI"""
        
        # Hareket algılama ile aktif kameraları filtrele
        cams_with_motion = []
        cam_positions = {}  # cam_id -> (grid_x, grid_y)
        
        for idx, (cam_id, frame) in enumerate(active_cams[:4]):  # Max 4 kamera
            try:
                # Hareket algılama
                small_frame = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_NEAREST)
                gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, blur_kernel, 0)
                
                if cam_id not in self.prev_frames:
                    self.prev_frames[cam_id] = gray
                    continue
                
                delta = cv2.absdiff(self.prev_frames[cam_id], gray)
                thresh = cv2.threshold(delta, 25, 255, cv2.THRESH_BINARY)[1]
                motion_level = np.count_nonzero(thresh)
                self.prev_frames[cam_id] = gray
                
                scaled_threshold = motion_threshold // 16
                if motion_level >= scaled_threshold:
                    cams_with_motion.append((cam_id, frame))
                    # Grid pozisyonu: 0->sol üst, 1->sağ üst, 2->sol alt, 3->sağ alt
                    grid_x = (idx % 2) * cell_w
                    grid_y = (idx // 2) * cell_h
                    cam_positions[cam_id] = (grid_x, grid_y, idx)
                else:
                    # Hareketsiz kameranın overlay'ini temizle
                    with buffer_lock:
                        if cam_id in detection_overlays:
                            detection_overlays[cam_id]['boxes'] = []
            except:
                pass
        
        if not cams_with_motion:
            return
        
        # Grid frame oluştur (2x2)
        num_cams = len(cams_with_motion)
        if num_cams == 1:
            # Tek hareketi olan kamera, doğrudan işle
            self._process_single_camera(cams_with_motion[0], blur_kernel, motion_threshold, yolo_conf, yolo_imgsz)
            return
        
        # 2x2 grid oluştur
        grid_w = cell_w * 2
        grid_h = cell_h * 2
        grid_frame = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
        
        cam_roi_offsets = {}  # cam_id -> (roi_offset_x, roi_offset_y)
        
        for cam_id, frame in cams_with_motion:
            if cam_id not in cam_positions:
                continue
            
            gx, gy, idx = cam_positions[cam_id]
            
            # ROI kontrolü
            roi = self.get_roi_for_camera(cam_id)
            roi_offset = (0, 0)
            
            if roi and roi.get('x1') is not None:
                frame_h, frame_w = frame.shape[:2]
                scale_x = frame_w / 640.0
                scale_y = frame_h / 480.0
                
                rx1 = int(max(0, roi['x1'] * scale_x))
                ry1 = int(max(0, roi['y1'] * scale_y))
                rx2 = int(min(frame_w, roi['x2'] * scale_x))
                ry2 = int(min(frame_h, roi['y2'] * scale_y))
                
                if rx2 > rx1 and ry2 > ry1:
                    frame = frame[ry1:ry2, rx1:rx2]
                    roi_offset = (rx1, ry1)
            
            cam_roi_offsets[cam_id] = roi_offset
            
            # Frame'i grid hücresine yerleştir (resize)
            resized = cv2.resize(frame, (cell_w, cell_h), interpolation=cv2.INTER_LINEAR)
            grid_frame[gy:gy+cell_h, gx:gx+cell_w] = resized
        
        # TEK YOLO ÇAĞRISI - Tüm grid için
        try:
            results = GLOBAL_YOLO(
                grid_frame, 
                conf=yolo_conf, 
                classes=TARGET_CLASSES, 
                imgsz=max(yolo_imgsz, 1280),  # Grid için daha büyük imgsz
                verbose=False,
                half=HARDWARE.has_cuda
            )
            
            # Tespitleri kameralara dağıt
            for r in results:
                for box in r.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = map(int, box[:4])
                    
                    # Hangi kameraya ait?
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    
                    # Grid hücresini bul
                    grid_col = center_x // cell_w
                    grid_row = center_y // cell_h
                    grid_idx = grid_row * 2 + grid_col
                    
                    # Kamerayı bul
                    target_cam_id = None
                    original_frame = None
                    for cam_id, frame in cams_with_motion:
                        if cam_id in cam_positions and cam_positions[cam_id][2] == grid_idx:
                            target_cam_id = cam_id
                            original_frame = frame
                            break
                    
                    if not target_cam_id or original_frame is None:
                        continue
                    
                    # Grid koordinatlarından orijinal frame koordinatlarına dönüştür
                    gx, gy, _ = cam_positions[target_cam_id]
                    local_x1 = x1 - gx
                    local_y1 = y1 - gy
                    local_x2 = x2 - gx
                    local_y2 = y2 - gy
                    
                    # Orijinal frame boyutuna ölçekle
                    orig_h, orig_w = original_frame.shape[:2]
                    scale_x = orig_w / cell_w
                    scale_y = orig_h / cell_h
                    
                    final_x1 = int(local_x1 * scale_x)
                    final_y1 = int(local_y1 * scale_y)
                    final_x2 = int(local_x2 * scale_x)
                    final_y2 = int(local_y2 * scale_y)
                    
                    # ROI offset ekle
                    if target_cam_id in cam_roi_offsets:
                        roi_off = cam_roi_offsets[target_cam_id]
                        final_x1 += roi_off[0]
                        final_y1 += roi_off[1]
                        final_x2 += roi_off[0]
                        final_y2 += roi_off[1]
                    
                    # Boundary check
                    final_x1 = max(0, final_x1)
                    final_y1 = max(0, final_y1)
                    final_x2 = min(orig_w, final_x2)
                    final_y2 = min(orig_h, final_y2)
                    
                    # Çok küçük tespitleri atla
                    if (final_x2 - final_x1) < 30 or (final_y2 - final_y1) < 15:
                        continue
                    
                    # Orijinal frame'i al (raw_frames'den)
                    with buffer_lock:
                        orig_raw = raw_frames.get(target_cam_id)
                    
                    if orig_raw is not None:
                        # Overlay güncelle
                        with buffer_lock:
                            if target_cam_id in detection_overlays:
                                detection_overlays[target_cam_id]['boxes'] = [(final_x1, final_y1, final_x2, final_y2)]
                        
                        # Plaka crop'ı OCR'a gönder
                        crop = orig_raw[final_y1:final_y2, final_x1:final_x2].copy()
                        
                        if crop.size > 0 and ocr_queue.qsize() < PERF.get('buffer_size'):
                            cam_obj = None
                            for engine in engines:
                                if engine.camera_id == target_cam_id:
                                    cam_obj = engine
                                    break
                            
                            if cam_obj:
                                try:
                                    ocr_queue.put_nowait((cam_obj, crop, orig_raw.copy()))
                                except queue.Full:
                                    pass
        except Exception as e:
            print(f"[Grid YOLO Error] {e}")
    
    def _process_detections(self, results, cam_id, frame, roi_offset):
        """Tespit sonuçlarını işle"""
        boxes_found = []
        
        for r in results:
            for box in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box[:4])
                
                # ROI offset'i ekle
                x1 += roi_offset[0]
                y1 += roi_offset[1]
                x2 += roi_offset[0]
                y2 += roi_offset[1]
                
                # Çok küçük tespitleri atla
                if (x2 - x1) < 30 or (y2 - y1) < 15:
                    continue
                
                boxes_found.append((x1, y1, x2, y2))
                
                # Plaka crop'ı OCR'a gönder
                crop = frame[y1:y2, x1:x2].copy()
                
                if crop.size > 0 and ocr_queue.qsize() < PERF.get('buffer_size'):
                    cam_obj = None
                    for engine in engines:
                        if engine.camera_id == cam_id:
                            cam_obj = engine
                            break
                    
                    if cam_obj:
                        try:
                            ocr_queue.put_nowait((cam_obj, crop, frame.copy()))
                        except queue.Full:
                            pass
                
                break  # İlk tespiti al
        
        # Overlay güncelle
        with buffer_lock:
            if cam_id in detection_overlays:
                detection_overlays[cam_id]['boxes'] = boxes_found


# ==========================================
# 🌐 FLASK ENDPOINTS
# ==========================================
def generate_mjpeg(camera_id):
    """MJPEG stream generator"""
    while True:
        with buffer_lock:
            data = jpeg_buffers.get(camera_id)
        
        if data:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + data + b'\r\n')
        
        time.sleep(0.03)  # ~30 FPS

@app.route('/video_feed/<camera_id>')
def video_feed(camera_id):
    return Response(
        generate_mjpeg(camera_id), 
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/images/<path:filename>')
def serve_image(filename):
    return send_from_directory(IMAGE_FOLDER, filename)

@app.route('/health')
def health_check():
    """Sistem sağlık kontrolü"""
    return {
        'status': 'ok',
        'cameras': len([e for e in engines if e.is_connected]),
        'mode': PERF.current_mode,
        'hardware': HARDWARE.device
    }


# ==========================================
# 🔄 KONFİGÜRASYON DİNLEYİCİ
# ==========================================
def config_listener(streams):
    """API'den kamera konfigürasyonlarını dinle"""
    last_perf_check = 0
    
    while True:
        try:
            # Kamera ayarlarını al
            res = requests.get(f"{API_URL}/api/cameras", timeout=2)
            if res.status_code == 200:
                cams = res.json()
                slot_map = {1: None, 2: None, 3: None, 4: None}
                
                for cam in cams:
                    slot_map[cam['slot']] = cam
                
                for stream in streams:
                    stream.update_config(slot_map[stream.slot_id])
            
            # Performans modunu kontrol et (her 30 saniyede)
            if time.time() - last_perf_check > 30:
                PERF.reload()
                last_perf_check = time.time()
                
        except:
            pass
        
        time.sleep(5)


# ==========================================
# 🚀 ANA BAŞLATICI
# ==========================================
if __name__ == "__main__":
    print("\n>> 3. OCR Workers Başlatılıyor...")
    
    # OCR Worker'ları başlat
    ocr_worker_count = PERF.get('ocr_workers')
    for i in range(ocr_worker_count):
        OCRWorker(i + 1).start()
    
    print("\n>> 4. Kamera Stream'leri Başlatılıyor...")
    
    # Kamera stream'lerini başlat
    engines = []
    for i in range(4):
        cam = CameraStream(i + 1)
        cam.start()
        engines.append(cam)
    
    print("\n>> 5. Merkez Dedektör Başlatılıyor...")
    CentralDetector().start()
    
    print("\n>> 6. Konfigürasyon Dinleyici Başlatılıyor...")
    threading.Thread(target=config_listener, args=(engines,), daemon=True).start()
    
    print("\n" + "="*50)
    print("   ✅ SİSTEM HAZIR")
    print(f"   📊 Mod: {PERF.current_mode.upper()}")
    print(f"   🖥️ Donanım: {HARDWARE.device.upper()}")
    print(f"   🔧 OCR Workers: {ocr_worker_count}")
    print("="*50 + "\n")
    
    # Flask sunucusu
    app.run(
        host="0.0.0.0", 
        port=5001, 
        debug=False, 
        use_reloader=False, 
        threaded=True
    )
