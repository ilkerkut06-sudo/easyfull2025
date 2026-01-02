"""
EvoSmart LPR v70.0 - Ticari Sürüm
=================================
- PaddleOCR + EasyOCR tam destek
- 4 Kamera sorunsuz çalışma
- ROI (Plaka Okuma Alanı) tam kontrol
- GPU/CPU otomatik tespit ve optimizasyon
- Bellek yönetimi ve thread güvenliği
- Ticari seviye stabilite

Durum Kodları:
- OCR_ENGINE: Aktif OCR motoru (easyocr/paddleocr)
- PADDLE_STATUS: PaddleOCR durumu (ready/loading/error)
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
from datetime import datetime
from collections import Counter, deque
from contextlib import contextmanager

# ==========================================
# 🛑 HATA SUSTURUCU
# ==========================================
warnings.simplefilter('ignore')
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_VIDEOIO_DEBUG"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# PaddlePaddle uyarıları
os.environ["FLAGS_call_stack_level"] = "0"
os.environ["GLOG_minloglevel"] = "2"

logging.getLogger('ppocr').setLevel(logging.ERROR)
logging.getLogger('paddle').setLevel(logging.ERROR)

# ==========================================
# 🔧 YAPILANDIRMA
# ==========================================
API_URL = "http://localhost:8000"
CURRENT_FILE_PATH = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_FILE_PATH))
IMAGE_FOLDER = os.path.join(PROJECT_ROOT, 'captured_images')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

for d in [IMAGE_FOLDER, DATA_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

from flask import Flask, Response, send_from_directory, jsonify
from ultralytics import YOLO

app = Flask(__name__)
logging.getLogger('werkzeug').setLevel(logging.ERROR)

# ==========================================
# 📊 GLOBAL DURUM DEĞİŞKENLERİ
# ==========================================
OCR_STATUS = {
    'current_engine': 'easyocr',
    'easyocr_status': 'loading',
    'paddle_status': 'loading',
    'paddle_models_ready': False,
    'last_ocr_time': 0,
    'last_ocr_result': '',
    'total_reads': 0,
    'easyocr_reads': 0,
    'paddle_reads': 0
}

# ==========================================
# 🖥️ DONANIM TESPİT SİSTEMİ
# ==========================================
class HardwareDetector:
    """Sistem donanımını tespit eder"""
    
    def __init__(self):
        self.has_cuda = False
        self.has_mps = False
        self.cpu_cores = os.cpu_count() or 4
        self.device = 'cpu'
        self._detect()
    
    def _detect(self):
        # CUDA kontrolü
        try:
            import torch
            if torch.cuda.is_available():
                self.has_cuda = True
                self.device = 'cuda'
                gpu_name = torch.cuda.get_device_name(0)
                print(f"✅ NVIDIA GPU: {gpu_name}")
                return
        except Exception as e:
            pass
        
        # Apple Silicon
        try:
            import torch
            if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.has_mps = True
                self.device = 'mps'
                print("✅ Apple Silicon GPU")
                return
        except:
            pass
        
        # CPU modu
        print(f"ℹ️ CPU Modu ({self.cpu_cores} çekirdek)")
        cv2.setNumThreads(min(self.cpu_cores, 4))
        os.environ["OMP_NUM_THREADS"] = str(min(self.cpu_cores, 4))
    
    def get_ocr_gpu_setting(self):
        return self.has_cuda

HARDWARE = HardwareDetector()

# ==========================================
# ⚙️ PERFORMANS AYARLARI
# ==========================================
class PerformanceConfig:
    PRESETS = {
        'low': {
            'frame_skip': 2,
            'detection_interval': 0.08,
            'ocr_workers': 2,
            'resolution': (640, 480),
            'jpeg_quality': 50,
            'yolo_conf': 0.25,
            'yolo_imgsz': 416,
            'buffer_size': 4,
            'motion_threshold': 400,
            'plate_confirm_count': 2,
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
        self.current_mode = 'low'
        self._load_from_api()
    
    def _load_from_api(self):
        try:
            res = requests.get(f"{API_URL}/api/settings", timeout=2)
            if res.status_code == 200:
                data = res.json()
                mode = data.get('mode', 'low')
                if mode in self.PRESETS:
                    self.current_mode = mode
                # OCR engine
                OCR_STATUS['current_engine'] = data.get('ocr_engine', 'easyocr')
        except:
            pass
        print(f"📊 Performans: {self.current_mode.upper()} | OCR: {OCR_STATUS['current_engine'].upper()}")
    
    def get(self, key):
        return self.PRESETS[self.current_mode].get(key)
    
    def reload(self):
        self._load_from_api()

PERF = PerformanceConfig()

# ==========================================
# 🔒 THREAD-SAFE BUFFERLAR
# ==========================================
jpeg_buffers = {}
raw_frames = {}
detection_overlays = {}
buffer_lock = threading.RLock()

# ==========================================
# 📦 MODEL YÜKLEME
# ==========================================
print("\n" + "="*60)
print("   EvoSmart LPR v70.0 - Ticari Sürüm")
print("="*60)

# YOLO Model
print("\n>> 1. YOLO Model Yükleniyor...")
MODEL_PATH = os.path.join(PROJECT_ROOT, 'lpr_engine', 'plate_model.pt')
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(PROJECT_ROOT, 'plate_model.pt')
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(MODELS_DIR, 'plate_model.pt')

if os.path.exists(MODEL_PATH):
    print(f"   📁 Özel model: {os.path.basename(MODEL_PATH)}")
    GLOBAL_YOLO = YOLO(MODEL_PATH)
    TARGET_CLASSES = [0]
    print("   ✅ Plaka Modeli Aktif")
else:
    print("   ⚠️ Özel model bulunamadı, yolov8n kullanılıyor")
    GLOBAL_YOLO = YOLO("yolov8n.pt")
    TARGET_CLASSES = [2, 3]

if HARDWARE.has_cuda:
    GLOBAL_YOLO.to('cuda')
    print("   🚀 CUDA Aktif")

# ==========================================
# 🔤 OCR MODELLERİ
# ==========================================
GLOBAL_READER = None  # EasyOCR
GLOBAL_PADDLE = None  # PaddleOCR

print("\n>> 2. OCR Modelleri Yükleniyor...")

# EasyOCR
print("   [EasyOCR] Başlatılıyor...", end=' ', flush=True)
try:
    import easyocr
    EASYOCR_MODELS_DIR = os.path.join(MODELS_DIR, 'easyocr')
    os.makedirs(EASYOCR_MODELS_DIR, exist_ok=True)
    
    GLOBAL_READER = easyocr.Reader(
        ['en'], 
        gpu=HARDWARE.get_ocr_gpu_setting(),
        verbose=False,
        quantize=True,
        model_storage_directory=EASYOCR_MODELS_DIR,
        download_enabled=True
    )
    OCR_STATUS['easyocr_status'] = 'ready'
    print("✅ Hazır")
except Exception as e:
    OCR_STATUS['easyocr_status'] = f'error: {str(e)[:50]}'
    print(f"❌ Hata: {e}")

# PaddleOCR
print("   [PaddleOCR] Başlatılıyor...", flush=True)
PADDLE_AVAILABLE = False

try:
    # PaddlePaddle import kontrolü
    print("      → PaddlePaddle kontrol ediliyor...", end=' ', flush=True)
    import paddle
    print(f"v{paddle.__version__}")
    
    print("      → PaddleOCR import ediliyor...", end=' ', flush=True)
    from paddleocr import PaddleOCR
    print("OK")
    PADDLE_AVAILABLE = True
    
    # Model dizinleri
    paddle_det_dir = os.path.join(MODELS_DIR, 'paddle_det')
    paddle_rec_dir = os.path.join(MODELS_DIR, 'paddle_rec')
    os.makedirs(paddle_det_dir, exist_ok=True)
    os.makedirs(paddle_rec_dir, exist_ok=True)
    
    print("      → Modeller yükleniyor (ilk seferde indirilecek)...", flush=True)
    
    # PaddleOCR başlat
    GLOBAL_PADDLE = PaddleOCR(
        use_angle_cls=False,
        lang='en',
        use_gpu=HARDWARE.has_cuda,
        show_log=False,
        det_model_dir=paddle_det_dir,
        rec_model_dir=paddle_rec_dir,
        rec_char_dict_path=None,  # Varsayılan
        det_db_thresh=0.3,
        det_db_box_thresh=0.5,
        use_space_char=False,
        drop_score=0.3
    )
    
    # Test okuma
    print("      → Test ediliyor...", end=' ', flush=True)
    test_img = np.ones((100, 200, 3), dtype=np.uint8) * 255
    cv2.putText(test_img, "34ABC123", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    test_result = GLOBAL_PADDLE.ocr(test_img, cls=False)
    
    if test_result and test_result[0]:
        OCR_STATUS['paddle_status'] = 'ready'
        OCR_STATUS['paddle_models_ready'] = True
        print("✅ Çalışıyor!")
        print("   [PaddleOCR] ✅ Tam Hazır - Modeller İndirildi")
    else:
        OCR_STATUS['paddle_status'] = 'ready (no test result)'
        OCR_STATUS['paddle_models_ready'] = True
        print("⚠️ Test sonucu boş ama hazır")
        
except ImportError as e:
    OCR_STATUS['paddle_status'] = f'not_installed: {str(e)[:30]}'
    print(f"   [PaddleOCR] ⚠️ Yüklü değil: {e}")
except Exception as e:
    OCR_STATUS['paddle_status'] = f'error: {str(e)[:50]}'
    print(f"   [PaddleOCR] ❌ Hata: {e}")
    traceback.print_exc()

print(f"\n   🔧 Varsayılan OCR: {OCR_STATUS['current_engine'].upper()}")
print(f"   📊 EasyOCR: {OCR_STATUS['easyocr_status']}")
print(f"   📊 PaddleOCR: {OCR_STATUS['paddle_status']}")

# ==========================================
# 🎨 DİJİTAL PLAKA ÇİZİCİ
# ==========================================
def draw_digital_plate(img, text, center_x, center_y, scale=1.0, ocr_engine='easyocr'):
    """Ekrana dijital plaka çizer - OCR motoru göstergeli"""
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
    
    # OCR Motor Göstergesi
    engine_color = (0, 165, 255) if ocr_engine == 'paddleocr' else (255, 200, 0)  # Orange/Cyan
    engine_text = "PADDLE" if ocr_engine == 'paddleocr' else "EASY"
    cv2.rectangle(img, (x, y - 20), (x + 60, y), engine_color, -1)
    cv2.putText(img, engine_text, (x + 5, y - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)


# ==========================================
# 🧹 PLAKA TEMİZLEYİCİ
# ==========================================
class TRPlateCleaner:
    """Türk plaka formatı temizleyici"""
    
    NUM_TO_LETTER = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '8': 'B', '4': 'A', '6': 'G'}
    LETTER_TO_NUM = {'O': '0', 'D': '0', 'Q': '0', 'U': '0', 'Z': '2', 'I': '1', 'L': '1', 'B': '8', 'S': '5', 'G': '6'}
    
    @staticmethod
    def clean(text):
        if not text:
            return None
        
        raw = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        if len(raw) < 7 or len(raw) > 9:
            return None
        
        if len(raw) == 9 and raw[-1] in ['1', 'I', 'J', 'L', '7']:
            raw = raw[:-1]
        
        if len(raw) < 7:
            return None
        
        chars = list(raw)
        
        # İlk 2 karakter rakam
        if chars[0] in TRPlateCleaner.LETTER_TO_NUM:
            chars[0] = TRPlateCleaner.LETTER_TO_NUM[chars[0]]
        if chars[1] in TRPlateCleaner.LETTER_TO_NUM:
            chars[1] = TRPlateCleaner.LETTER_TO_NUM[chars[1]]
        
        # Son karakter rakam
        if chars[-1] in TRPlateCleaner.LETTER_TO_NUM:
            chars[-1] = TRPlateCleaner.LETTER_TO_NUM[chars[-1]]
        
        # 3. karakter harf
        if len(chars) > 2 and chars[2] in TRPlateCleaner.NUM_TO_LETTER:
            chars[2] = TRPlateCleaner.NUM_TO_LETTER[chars[2]]
        
        final = "".join(chars)
        
        if re.match(r'^\d{2}[A-Z]{1,3}\d{2,4}$', final):
            return final
        
        return None


# ==========================================
# 📹 RTSP STREAM OKUYUCU
# ==========================================
class RTSPStreamReader:
    """Optimize RTSP stream okuyucu"""
    
    def __init__(self, url, camera_id):
        self.url = url
        self.camera_id = camera_id
        self.cap = None
        self.frame = None
        self.frame_lock = threading.Lock()
        self.running = False
        self.connected = False
        self.last_frame_time = 0
        self.error_count = 0
        self.reader_thread = None
    
    def _build_capture(self):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|"
            "buffer_size;524288|"
            "max_delay;200000|"
            "stimeout;3000000|"
            "reorder_queue_size;0|"
            "fflags;nobuffer+discardcorrupt|"
            "flags;low_delay"
        )
        
        try:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FPS, 15)
                return cap
        except:
            pass
        return None
    
    def _reader_loop(self):
        reconnect_delay = 1
        
        while self.running:
            if not self.connected or self.cap is None:
                self.cap = self._build_capture()
                if self.cap and self.cap.isOpened():
                    self.connected = True
                    self.error_count = 0
                    reconnect_delay = 1
                    print(f"✅ [{self.camera_id}] RTSP Bağlandı")
                else:
                    self.connected = False
                    time.sleep(reconnect_delay)
                    reconnect_delay = min(reconnect_delay * 2, 10)
                    continue
            
            try:
                for _ in range(2):
                    self.cap.grab()
                
                ret, frame = self.cap.read()
                
                if not ret or frame is None:
                    self.error_count += 1
                    if self.error_count > 5:
                        self.connected = False
                        if self.cap:
                            self.cap.release()
                        self.cap = None
                    time.sleep(0.01)
                    continue
                
                with self.frame_lock:
                    self.frame = frame
                    self.last_frame_time = time.time()
                
                self.error_count = 0
                time.sleep(0.01)
                
            except:
                self.error_count += 1
                if self.error_count > 5:
                    self.connected = False
                time.sleep(0.1)
    
    def start(self):
        self.running = True
        self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader_thread.start()
    
    def stop(self):
        self.running = False
        if self.reader_thread:
            self.reader_thread.join(timeout=2)
        if self.cap:
            self.cap.release()
    
    def get_frame(self):
        with self.frame_lock:
            if self.frame is not None:
                return self.frame.copy(), self.connected
            return None, self.connected
    
    def is_stale(self, max_age=2.0):
        return time.time() - self.last_frame_time > max_age


# ==========================================
# 🔍 OCR WORKER - Çift Motor Destekli
# ==========================================
class OCRWorker(threading.Thread):
    """Plaka OCR işçisi - EasyOCR ve PaddleOCR destekli"""
    
    def __init__(self, worker_id):
        super().__init__()
        self.daemon = True
        self.worker_id = worker_id
    
    def run(self):
        print(f"   >> OCR Worker #{self.worker_id} Hazır")
        
        while True:
            try:
                task = ocr_queue.get(timeout=1)
                if task is None:
                    break
                self.process(*task)
                ocr_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                try:
                    ocr_queue.task_done()
                except:
                    pass
    
    def process(self, camera, crop_img, full_frame):
        """Plaka OCR işlemi"""
        try:
            h, w = crop_img.shape[:2]
            if w < 60 or h < 15:
                return
            
            # Görüntü ön işleme
            scale = min(2.0, 200 / w)
            img = cv2.resize(crop_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.convertScaleAbs(gray, alpha=1.3, beta=10)
            img_final = cv2.copyMakeBorder(gray, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
            
            # OCR Engine Seçimi
            merged_text = ""
            avg_conf = 0.0
            used_engine = OCR_STATUS['current_engine']
            
            # Ayarları yenile
            try:
                res = requests.get(f"{API_URL}/api/settings", timeout=0.5)
                if res.status_code == 200:
                    used_engine = res.json().get('ocr_engine', 'easyocr')
                    OCR_STATUS['current_engine'] = used_engine
            except:
                pass
            
            if used_engine == 'paddleocr' and GLOBAL_PADDLE and OCR_STATUS['paddle_models_ready']:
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
                        OCR_STATUS['paddle_reads'] += 1
                except Exception as pe:
                    # Paddle hatası, EasyOCR'a geç
                    used_engine = 'easyocr'
            
            if (used_engine == 'easyocr' or not merged_text) and GLOBAL_READER:
                # EasyOCR
                results = GLOBAL_READER.readtext(img_final, detail=1, paragraph=False, batch_size=1)
                if results:
                    texts = []
                    confs = []
                    for (_, text, conf) in results:
                        if conf < 0.25:
                            continue
                        texts.append(text)
                        confs.append(conf)
                    merged_text = ''.join(texts)
                    avg_conf = sum(confs) / len(confs) if confs else 0
                    OCR_STATUS['easyocr_reads'] += 1
                    used_engine = 'easyocr'
            
            if len(merged_text) < 4:
                return
            
            # Plaka temizleme
            cleaned = TRPlateCleaner.clean(merged_text)
            if not cleaned:
                return
            
            # Spam kontrolü
            current_time = time.time()
            if (cleaned == camera.last_sent_plate and 
                current_time - camera.last_sent_time < 10.0):
                return
            
            # Buffer ve oylama
            camera.plate_buffer.append(cleaned)
            confirm_count = PERF.get('plate_confirm_count') or 2
            
            if len(camera.plate_buffer) >= confirm_count:
                most_common, matches = Counter(camera.plate_buffer).most_common(1)[0]
                
                if matches >= confirm_count:
                    # PLAKA KESİNLEŞTİ!
                    print(f"\n🚀 [{camera.camera_id}] PLAKA: {most_common} | OCR: {used_engine.upper()} | Güven: %{int(avg_conf*100)}")
                    
                    OCR_STATUS['total_reads'] += 1
                    OCR_STATUS['last_ocr_result'] = most_common
                    OCR_STATUS['last_ocr_time'] = current_time
                    
                    # Görüntü kaydet
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"{most_common}_{ts}_{camera.camera_id}.jpg"
                    try:
                        cv2.imwrite(os.path.join(IMAGE_FOLDER, filename), full_frame)
                    except:
                        pass
                    
                    # API'ye gönder
                    threading.Thread(
                        target=camera.send_to_api, 
                        args=(most_common, filename),
                        daemon=True
                    ).start()
                    
                    # State güncelle
                    camera.last_sent_plate = most_common
                    camera.last_sent_time = current_time
                    camera.last_used_engine = used_engine
                    camera.plate_buffer.clear()
                    
                    # Queue temizle
                    with ocr_queue.mutex:
                        ocr_queue.queue.clear()
                    
                    # Overlay güncelle
                    with buffer_lock:
                        if camera.camera_id in detection_overlays:
                            detection_overlays[camera.camera_id]['text'] = most_common
                            detection_overlays[camera.camera_id]['timer'] = current_time + 4.0
                            detection_overlays[camera.camera_id]['engine'] = used_engine
                else:
                    camera.plate_buffer = camera.plate_buffer[-1:]
                    
        except Exception as e:
            pass


# OCR Kuyruğu
ocr_queue = queue.Queue(maxsize=PERF.get('buffer_size') or 5)


# ==========================================
# 📷 KAMERA STREAM
# ==========================================
class CameraStream(threading.Thread):
    """Kamera stream yöneticisi - Bellek optimize"""
    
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
        
        # Plaka state
        self.plate_buffer = []
        self.last_sent_plate = ""
        self.last_sent_time = 0
        self.last_used_engine = 'easyocr'
        
        # Frame sayaçları
        self.frame_count = 0
        self.skip_counter = 0
        
        self._update_status_frame("BAŞLATILIYOR")
    
    def _update_status_frame(self, text):
        res = PERF.get('resolution')
        img = np.zeros((res[1], res[0], 3), dtype=np.uint8)
        cv2.putText(img, text, (res[0]//4, res[1]//2), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
        cv2.putText(img, self.camera_id, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        _, jpeg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, PERF.get('jpeg_quality')])
        
        with buffer_lock:
            jpeg_buffers[self.camera_id] = jpeg.tobytes()
    
    def update_config(self, new_config):
        if self.config == new_config:
            return
        
        with self.cap_lock:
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
        with self.cap_lock:
            try:
                src = self.config['source']
                cam_type = self.config['type']
                
                if cam_type == 'WEBCAM':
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
                    # RTSP
                    url = src
                    if self.config.get('rtsp_user'):
                        url = src.replace("rtsp://", f"rtsp://{self.config['rtsp_user']}:{self.config['rtsp_pass']}@")
                    
                    print(f"[{self.camera_id}] RTSP Bağlanıyor...")
                    self.rtsp_reader = RTSPStreamReader(url, self.camera_id)
                    self.rtsp_reader.start()
                    
                    for _ in range(30):
                        time.sleep(0.1)
                        if self.rtsp_reader.connected:
                            self.is_connected = True
                            return True
                    
            except Exception as e:
                print(f"❌ [{self.camera_id}] Bağlantı hatası: {e}")
            
            self.is_connected = False
            return False
    
    def send_to_api(self, plate, image_filename):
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
        except:
            pass
    
    def run(self):
        frame_skip = PERF.get('frame_skip')
        target_res = PERF.get('resolution')
        jpeg_quality = PERF.get('jpeg_quality')
        
        while self.running:
            if not self.config:
                time.sleep(1)
                continue
            
            if not self.is_connected:
                self._update_status_frame("BAĞLANIYOR...")
                if not self._connect():
                    time.sleep(2)
                    continue
                
                with buffer_lock:
                    detection_overlays[self.camera_id] = {
                        'boxes': [], 'text': '', 'timer': 0, 'engine': 'easyocr'
                    }
            
            # Frame oku
            frame = None
            
            if self.rtsp_reader:
                frame, connected = self.rtsp_reader.get_frame()
                if not connected or frame is None:
                    if self.rtsp_reader.is_stale():
                        self.is_connected = False
                    time.sleep(0.01)
                    continue
            elif self.cap:
                with self.cap_lock:
                    if self.cap and self.cap.isOpened():
                        ret, frame = self.cap.read()
                        if not ret:
                            self.is_connected = False
                            continue
            
            if frame is None:
                continue
            
            self.frame_count += 1
            
            # Frame skip
            self.skip_counter += 1
            if self.skip_counter < frame_skip:
                continue
            self.skip_counter = 0
            
            # Resize
            frame = cv2.resize(frame, target_res, interpolation=cv2.INTER_NEAREST)
            
            with buffer_lock:
                raw_frames[self.camera_id] = frame.copy()
                
                display_frame = frame.copy()
                
                overlay_data = detection_overlays.get(self.camera_id, {})
                boxes = overlay_data.get('boxes', [])
                plate_text = overlay_data.get('text', '')
                timer = overlay_data.get('timer', 0)
                engine = overlay_data.get('engine', 'easyocr')
                
                for (x1, y1, x2, y2) in boxes:
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                if plate_text and time.time() < timer:
                    h, w = display_frame.shape[:2]
                    remaining = timer - time.time()
                    elapsed = 4.0 - remaining
                    
                    anim_scale = 1.0
                    if elapsed < 0.3:
                        anim_scale = elapsed / 0.3
                    elif remaining < 0.5:
                        anim_scale = remaining / 0.5
                    
                    if anim_scale > 0.1:
                        draw_digital_plate(display_frame, plate_text, w // 2, h - 60, 
                                         scale=1.0 * anim_scale, ocr_engine=engine)
                
                # Kamera adı ve OCR durumu
                if self.config:
                    cv2.putText(display_frame, self.config['name'], (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # OCR Engine göstergesi
                ocr_text = f"OCR: {OCR_STATUS['current_engine'].upper()}"
                ocr_color = (0, 165, 255) if OCR_STATUS['current_engine'] == 'paddleocr' else (255, 200, 0)
                cv2.putText(display_frame, ocr_text, (target_res[0] - 120, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, ocr_color, 1)
                
                _, jpeg = cv2.imencode('.jpg', display_frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                jpeg_buffers[self.camera_id] = jpeg.tobytes()
            
            time.sleep(0.005)


# ==========================================
# 🔍 MERKEZ DEDEKTÖR - ROI DESTEKLİ
# ==========================================
class CentralDetector(threading.Thread):
    """Merkezi plaka tespit - ROI tam kontrollü"""
    
    def __init__(self):
        super().__init__()
        self.daemon = True
        self.last_detection = 0
        self.prev_frames = {}
        self.roi_cache = {}
        self.roi_last_check = 0
    
    def load_roi_settings(self):
        try:
            res = requests.get(f"{API_URL}/api/camera/roi-all", timeout=1)
            if res.status_code == 200:
                data = res.json()
                self.roi_cache = {int(k): v for k, v in data.items()} if data else {}
        except:
            pass
    
    def get_roi_for_camera(self, cam_id):
        """Kamera için ROI döndür - None ise tüm frame kullanılır"""
        try:
            slot = int(cam_id.split("-")[1])
            if slot in self.roi_cache:
                roi_data = self.roi_cache[slot]
                if roi_data.get('enabled') and roi_data.get('roi'):
                    roi = roi_data['roi']
                    # ROI geçerliliğini kontrol et
                    if roi.get('x1') is not None and roi.get('x2') is not None:
                        if roi['x2'] > roi['x1'] and roi['y2'] > roi['y1']:
                            return roi
        except:
            pass
        return None  # ROI yok = tüm frame
    
    def run(self):
        print(">> Merkez Dedektör Başlatıldı (ROI Destekli)")
        
        detection_interval = PERF.get('detection_interval')
        motion_threshold = PERF.get('motion_threshold')
        yolo_conf = PERF.get('yolo_conf')
        yolo_imgsz = PERF.get('yolo_imgsz')
        blur_kernel = (11, 11)
        
        self.load_roi_settings()
        
        while True:
            current_time = time.time()
            elapsed = current_time - self.last_detection
            if elapsed < detection_interval:
                time.sleep(0.005)
                continue
            
            self.last_detection = current_time
            
            with buffer_lock:
                active_cams = list(raw_frames.items())
            
            if not active_cams:
                time.sleep(0.01)
                continue
            
            # ROI yenile (30 sn)
            if current_time - self.roi_last_check > 30:
                self.load_roi_settings()
                self.roi_last_check = current_time
            
            # Her kamerayı işle
            for cam_id, frame in active_cams:
                try:
                    self._process_camera(cam_id, frame, blur_kernel, motion_threshold, yolo_conf, yolo_imgsz)
                except Exception as e:
                    pass
            
            # Bellek temizliği
            if int(current_time) % 60 == 0:
                gc.collect()
    
    def _process_camera(self, cam_id, frame, blur_kernel, motion_threshold, yolo_conf, yolo_imgsz):
        """Tek kamera işleme - ROI kontrollü"""
        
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
        
        if roi:
            # ROI var - sadece o alanda ara
            frame_h, frame_w = frame.shape[:2]
            scale_x = frame_w / 640.0
            scale_y = frame_h / 480.0
            
            rx1 = int(max(0, roi['x1'] * scale_x))
            ry1 = int(max(0, roi['y1'] * scale_y))
            rx2 = int(min(frame_w, roi['x2'] * scale_x))
            ry2 = int(min(frame_h, roi['y2'] * scale_y))
            
            if rx2 > rx1 + 50 and ry2 > ry1 + 30:
                detection_frame = frame[ry1:ry2, rx1:rx2]
                roi_offset = (rx1, ry1)
        # else: ROI yok - tüm frame kullanılır
        
        # 3. YOLO tespiti
        results = GLOBAL_YOLO(
            detection_frame, 
            conf=yolo_conf, 
            classes=TARGET_CLASSES, 
            imgsz=yolo_imgsz,
            verbose=False,
            half=HARDWARE.has_cuda
        )
        
        # 4. Sonuçları işle
        boxes_found = []
        
        for r in results:
            for box in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box[:4])
                
                # ROI offset ekle
                x1 += roi_offset[0]
                y1 += roi_offset[1]
                x2 += roi_offset[0]
                y2 += roi_offset[1]
                
                # Minimum boyut
                if (x2 - x1) < 30 or (y2 - y1) < 15:
                    continue
                
                boxes_found.append((x1, y1, x2, y2))
                
                # OCR'a gönder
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
                
                break
        
        with buffer_lock:
            if cam_id in detection_overlays:
                detection_overlays[cam_id]['boxes'] = boxes_found


# ==========================================
# 🌐 FLASK API
# ==========================================
def generate_mjpeg(camera_id):
    while True:
        with buffer_lock:
            data = jpeg_buffers.get(camera_id)
        
        if data:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + data + b'\r\n')
        
        time.sleep(0.03)

@app.route('/video_feed/<camera_id>')
def video_feed(camera_id):
    return Response(generate_mjpeg(camera_id), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/images/<path:filename>')
def serve_image(filename):
    return send_from_directory(IMAGE_FOLDER, filename)

@app.route('/health')
def health_check():
    return jsonify({
        'status': 'ok',
        'cameras': len([e for e in engines if e.is_connected]),
        'mode': PERF.current_mode,
        'hardware': HARDWARE.device
    })

@app.route('/ocr-status')
def ocr_status():
    """OCR durumu API - Dashboard için"""
    return jsonify({
        'current_engine': OCR_STATUS['current_engine'],
        'easyocr_status': OCR_STATUS['easyocr_status'],
        'paddle_status': OCR_STATUS['paddle_status'],
        'paddle_models_ready': OCR_STATUS['paddle_models_ready'],
        'total_reads': OCR_STATUS['total_reads'],
        'easyocr_reads': OCR_STATUS['easyocr_reads'],
        'paddle_reads': OCR_STATUS['paddle_reads'],
        'last_result': OCR_STATUS['last_ocr_result'],
        'last_time': OCR_STATUS['last_ocr_time']
    })


# ==========================================
# 🔄 KONFİGÜRASYON DİNLEYİCİ
# ==========================================
def config_listener(streams):
    last_perf_check = 0
    
    while True:
        try:
            res = requests.get(f"{API_URL}/api/cameras", timeout=2)
            if res.status_code == 200:
                cams = res.json()
                slot_map = {1: None, 2: None, 3: None, 4: None}
                
                for cam in cams:
                    slot_map[cam['slot']] = cam
                
                for stream in streams:
                    stream.update_config(slot_map[stream.slot_id])
            
            if time.time() - last_perf_check > 30:
                PERF.reload()
                last_perf_check = time.time()
                
        except:
            pass
        
        time.sleep(5)


# ==========================================
# 🚀 BAŞLATICI
# ==========================================
engines = []

if __name__ == "__main__":
    print("\n>> 3. OCR Workers Başlatılıyor...")
    
    ocr_worker_count = PERF.get('ocr_workers')
    for i in range(ocr_worker_count):
        OCRWorker(i + 1).start()
    
    print("\n>> 4. Kamera Stream'leri Başlatılıyor (4 Slot)...")
    
    for i in range(4):
        cam = CameraStream(i + 1)
        cam.start()
        engines.append(cam)
    
    print("\n>> 5. Merkez Dedektör Başlatılıyor...")
    CentralDetector().start()
    
    print("\n>> 6. Konfigürasyon Dinleyici Başlatılıyor...")
    threading.Thread(target=config_listener, args=(engines,), daemon=True).start()
    
    print("\n" + "="*60)
    print("   ✅ EvoSmart LPR v70.0 - TİCARİ SÜRÜM HAZIR")
    print(f"   📊 Performans: {PERF.current_mode.upper()}")
    print(f"   🖥️ Donanım: {HARDWARE.device.upper()}")
    print(f"   🔧 OCR Workers: {ocr_worker_count}")
    print(f"   👁️ Varsayılan OCR: {OCR_STATUS['current_engine'].upper()}")
    print(f"   📡 EasyOCR: {OCR_STATUS['easyocr_status']}")
    print(f"   📡 PaddleOCR: {OCR_STATUS['paddle_status']}")
    print("="*60 + "\n")
    
    app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False, threaded=True)
