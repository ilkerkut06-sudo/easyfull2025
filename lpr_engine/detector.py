"""
EvoSmart LPR v70.1 - Hızlı Ticari Sürüm
- Orijinal hızlı yapı korundu
- PaddleOCR + EasyOCR seçenekli
- ROI desteği
- 4 Kamera desteği
"""

import cv2
import time
import requests
import threading
import numpy as np
import re
import os
import warnings
import queue
from flask import Flask, Response, send_from_directory, jsonify
from ultralytics import YOLO
from collections import Counter
from datetime import datetime

# --- AYARLAR ---
warnings.simplefilter('ignore')
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|buffer_size;1024"

API_URL = "http://localhost:8000"
CURRENT_FILE_PATH = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_FILE_PATH))
IMAGE_FOLDER = os.path.join(PROJECT_ROOT, 'captured_images')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

if not os.path.exists(IMAGE_FOLDER): os.makedirs(IMAGE_FOLDER)
if not os.path.exists(DATA_DIR): os.makedirs(DATA_DIR)

app = Flask(__name__)

# --- GLOBAL ---
jpeg_buffers = {} 
raw_frames = {}
detection_overlays = {} 
buffer_lock = threading.Lock()
ocr_queue = queue.Queue(maxsize=5)

# OCR Durumu
OCR_STATUS = {
    'current_engine': 'easyocr',
    'easyocr_ready': False,
    'paddle_ready': False,
    'total_reads': 0,
    'last_plate': '',
    'last_engine_used': ''
}

# ROI Cache
ROI_CACHE = {}
ROI_LAST_CHECK = 0

print("\n" + "="*50)
print("   EvoSmart LPR v70.1 - Hızlı Ticari Sürüm")
print("="*50)

# --- MODEL ---
print("\n>> 1. YOLO Model Yükleniyor...")
MODEL_PATH = os.path.join(PROJECT_ROOT, 'lpr_engine', 'plate_model.pt')
if not os.path.exists(MODEL_PATH): MODEL_PATH = os.path.join(PROJECT_ROOT, 'plate_model.pt')

if os.path.exists(MODEL_PATH):
    GLOBAL_YOLO = YOLO(MODEL_PATH)
    TARGET_CLASSES = [0]
    print("   ✅ Özel Plaka Modeli Aktif")
else:
    print("   ⚠️ Standart Model Aktif (yolov8n)")
    GLOBAL_YOLO = YOLO("yolov8n.pt")
    TARGET_CLASSES = [2, 3]

# --- OCR MOTORLARI ---
print("\n>> 2. OCR Motorları Yükleniyor...")

# EasyOCR
GLOBAL_READER = None
print("   [EasyOCR] Başlatılıyor...", end=' ', flush=True)
try:
    import easyocr
    GLOBAL_READER = easyocr.Reader(['en'], gpu=False, verbose=False, quantize=True)
    OCR_STATUS['easyocr_ready'] = True
    print("✅ Hazır")
except Exception as e:
    print(f"❌ Hata: {e}")

# PaddleOCR
GLOBAL_PADDLE = None
print("   [PaddleOCR] Başlatılıyor...", end=' ', flush=True)
try:
    from paddleocr import PaddleOCR
    GLOBAL_PADDLE = PaddleOCR(
        use_angle_cls=False,
        lang='en',
        use_gpu=False,
        show_log=False,
        det_db_thresh=0.3,
        det_db_box_thresh=0.5,
        drop_score=0.3
    )
    # Test
    test_img = np.ones((50, 150, 3), dtype=np.uint8) * 255
    cv2.putText(test_img, "TEST", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)
    test_result = GLOBAL_PADDLE.ocr(test_img, cls=False)
    OCR_STATUS['paddle_ready'] = True
    print("✅ Hazır")
except Exception as e:
    print(f"❌ {e}")

# Varsayılan OCR engine'i API'den al
try:
    res = requests.get(f"{API_URL}/api/settings", timeout=1)
    if res.status_code == 200:
        OCR_STATUS['current_engine'] = res.json().get('ocr_engine', 'easyocr')
except: pass

print(f"\n   🔧 Aktif OCR: {OCR_STATUS['current_engine'].upper()}")
print(f"   📊 EasyOCR: {'✅' if OCR_STATUS['easyocr_ready'] else '❌'}")
print(f"   📊 PaddleOCR: {'✅' if OCR_STATUS['paddle_ready'] else '❌'}")

# --- TEMİZLEYİCİ ---
class TRPlateCleaner:
    @staticmethod
    def clean(text):
        if not text: return None
        raw = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        if len(raw) < 7 or len(raw) > 9: return None
        if len(raw) == 9 and raw[-1] in ['1', 'I', 'J', 'L']: raw = raw[:-1]
        if len(raw) < 7: return None

        chars = list(raw)
        num_map = {'O': '0', 'D': '0', 'Q': '0', 'U': '0', 'Z': '2', 'I': '1', 'L': '1', 'B': '8', 'S': '5', 'G': '6'}
        let_map = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '8': 'B', '4': 'A', '6': 'G'}

        if chars[0] in num_map: chars[0] = num_map[chars[0]]
        if chars[1] in num_map: chars[1] = num_map[chars[1]]
        if chars[-1] in num_map: chars[-1] = num_map[chars[-1]]
        if len(chars) > 2 and chars[2] in let_map: chars[2] = let_map[chars[2]]

        final = "".join(chars)
        if re.match(r'^\d{2}[A-Z]{1,3}\d{2,4}$', final): return final
        return None

# --- ROI FONKSİYONLARI ---
def load_roi_settings():
    global ROI_CACHE, ROI_LAST_CHECK
    try:
        res = requests.get(f"{API_URL}/api/camera/roi-all", timeout=1)
        if res.status_code == 200:
            data = res.json()
            ROI_CACHE = {int(k): v for k, v in data.items()} if data else {}
            ROI_LAST_CHECK = time.time()
    except: pass

def get_roi_for_slot(slot):
    """Slot için ROI döndür, yoksa None"""
    if slot in ROI_CACHE:
        roi_data = ROI_CACHE[slot]
        if roi_data.get('enabled') and roi_data.get('roi'):
            roi = roi_data['roi']
            if roi.get('x1') is not None and roi.get('x2', 0) > roi.get('x1', 0):
                return roi
    return None

# --- OCR FONKSİYONU ---
def do_ocr(img):
    """OCR işlemi - seçilen motora göre"""
    global OCR_STATUS
    
    # Ayarları kontrol et
    try:
        res = requests.get(f"{API_URL}/api/settings", timeout=0.3)
        if res.status_code == 200:
            OCR_STATUS['current_engine'] = res.json().get('ocr_engine', 'easyocr')
    except: pass
    
    engine = OCR_STATUS['current_engine']
    merged_text = ""
    
    # PaddleOCR
    if engine == 'paddleocr' and GLOBAL_PADDLE and OCR_STATUS['paddle_ready']:
        try:
            result = GLOBAL_PADDLE.ocr(img, cls=False)
            if result and result[0]:
                for line in result[0]:
                    if line and len(line) > 1:
                        text = line[1][0] if isinstance(line[1], tuple) else str(line[1])
                        conf = line[1][1] if isinstance(line[1], tuple) else 0.5
                        if conf > 0.3:
                            merged_text += text
                OCR_STATUS['last_engine_used'] = 'paddleocr'
                return merged_text
        except Exception as e:
            print(f"   PaddleOCR hata: {e}")
    
    # EasyOCR (varsayılan veya fallback)
    if GLOBAL_READER and OCR_STATUS['easyocr_ready']:
        try:
            results = GLOBAL_READER.readtext(img, detail=1, paragraph=False)
            for (_, text, conf) in results:
                if conf < 0.30: continue
                if "WEBCAM" in text.upper(): continue
                merged_text += text
            OCR_STATUS['last_engine_used'] = 'easyocr'
        except: pass
    
    return merged_text

# --- OCR İŞÇİSİ ---
class OCRWorker(threading.Thread):
    def __init__(self): 
        super().__init__()
        self.daemon = True
    
    def run(self):
        print(">> OCR Worker Hazır")
        while True:
            try:
                task = ocr_queue.get(timeout=1)
                if task is None: break
                self.process(*task)
                ocr_queue.task_done()
            except queue.Empty:
                continue
            except: pass
    
    def process(self, camera, img, full_frame):
        try:
            # Görüntü işleme
            img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img_final = cv2.copyMakeBorder(gray, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            
            # OCR
            merged_text = do_ocr(img_final)
            if len(merged_text) < 4: return
            
            cleaned = TRPlateCleaner.clean(merged_text)
            
            if cleaned:
                # Spam kontrolü
                if cleaned == camera.last_sent_plate and (time.time() - camera.last_sent_time < 10.0):
                    return

                camera.plate_buffer.append(cleaned)
                
                # OYLAMA (3'te 2)
                if len(camera.plate_buffer) >= 3:
                    most_common, matches = Counter(camera.plate_buffer).most_common(1)[0]
                    
                    if matches >= 2:
                        engine_used = OCR_STATUS['last_engine_used'].upper()
                        print(f"\n🚀 [{camera.camera_id}] PLAKA: {most_common} | OCR: {engine_used}")
                        
                        OCR_STATUS['total_reads'] += 1
                        OCR_STATUS['last_plate'] = most_common
                        
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                        filename = f"{most_common}_{ts}_{camera.camera_id}.jpg"
                        try: cv2.imwrite(os.path.join(IMAGE_FOLDER, filename), full_frame)
                        except: pass
                        
                        threading.Thread(target=camera.send_data, args=(most_common, filename), daemon=True).start()
                        
                        camera.last_sent_plate = most_common
                        camera.last_sent_time = time.time()
                        
                        # Queue temizle
                        with ocr_queue.mutex:
                            ocr_queue.queue.clear()
                        
                        camera.plate_buffer = []
                        
                        with buffer_lock:
                            if camera.camera_id in detection_overlays:
                                detection_overlays[camera.camera_id]['text'] = most_common
                                detection_overlays[camera.camera_id]['timer'] = time.time() + 4.0
                                detection_overlays[camera.camera_id]['engine'] = OCR_STATUS['last_engine_used']
                    else:
                        camera.plate_buffer = camera.plate_buffer[-2:]

        except Exception as e:
            pass

# --- KAMERA ---
class CameraStream(threading.Thread):
    def __init__(self, slot_id):
        super().__init__()
        self.daemon = True
        self.slot_id = slot_id
        self.camera_id = f"CAM-0{slot_id}"
        self.config = None
        self.cap = None
        self.is_connected = False
        self.running = True
        self.cap_lock = threading.Lock()
        self.plate_buffer = []
        self.last_sent_plate = ""
        self.last_sent_time = 0
        self.update_black_frame("BASLATILIYOR")
    
    def update_config(self, new_config):
        if self.config == new_config: return
        with self.cap_lock:
            self.config = new_config
            self.is_connected = False
            if self.cap: 
                try: self.cap.release()
                except: pass
                self.cap = None
        if self.config: 
            print(f"[{self.camera_id}] Ayarlandı: {self.config['name']}")
        else: 
            self.update_black_frame("SLOT BOŞ")
    
    def connect(self):
        with self.cap_lock:
            try:
                src = self.config['source']
                if self.config['type'] == 'WEBCAM':
                    if str(src).isdigit(): src = int(src)
                    self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
                    self.cap.set(cv2.CAP_PROP_FPS, 30)
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                else:
                    url = src
                    if self.config.get('rtsp_user'):
                        url = src.replace("rtsp://", f"rtsp://{self.config['rtsp_user']}:{self.config['rtsp_pass']}@")
                    self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if self.cap.isOpened(): 
                    self.is_connected = True
                    return True
            except: pass
            self.is_connected = False
            return False
    
    def update_black_frame(self, text):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(img, text, (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
        cv2.putText(img, self.camera_id, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        _, jpeg = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
        with buffer_lock: 
            jpeg_buffers[self.camera_id] = jpeg.tobytes()
    
    def send_data(self, plate, image_filename):
        try: 
            requests.post(f"{API_URL}/api/log-plate", 
                json={"plate": plate, "confidence": 0.99, "camera_id": self.camera_id, 
                      "image_path": f"{API_URL}/images/{image_filename}"}, timeout=1.0)
        except: pass
    
    def run(self):
        while self.running:
            if not self.config: 
                time.sleep(1)
                continue
            
            if not self.is_connected:
                self.update_black_frame("BAGLANIYOR...")
                if self.connect(): 
                    with buffer_lock: 
                        detection_overlays[self.camera_id] = {'boxes':[], 'text':'', 'timer':0, 'engine':''}
                else: 
                    time.sleep(2)
                    continue
            
            frame = None
            with self.cap_lock:
                if self.cap and self.cap.isOpened():
                    try: 
                        ret, frame = self.cap.read()
                    except: 
                        ret = False
                    if not ret: 
                        self.is_connected = False
                        try: self.cap.release()
                        except: pass
            
            if frame is None: 
                continue
            
            frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_NEAREST)
            
            with buffer_lock:
                raw_frames[self.camera_id] = frame.copy()
                
                display_frame = frame.copy()
                
                if self.camera_id in detection_overlays:
                    overlay = detection_overlays[self.camera_id]
                    
                    # Tespit kutuları
                    for box in overlay.get('boxes', []):
                        cv2.rectangle(display_frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                    
                    # Plaka gösterimi
                    if overlay.get('text') and time.time() < overlay.get('timer', 0):
                        plate = overlay['text']
                        engine = overlay.get('engine', 'easy')
                        
                        # Plaka kutusu
                        cv2.rectangle(display_frame, (50, 50), (320, 115), (0, 128, 0), -1)
                        cv2.putText(display_frame, plate, (60, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
                        
                        # OCR Motor göstergesi
                        engine_text = "PADDLE" if engine == 'paddleocr' else "EASY"
                        engine_color = (0, 165, 255) if engine == 'paddleocr' else (255, 200, 0)
                        cv2.rectangle(display_frame, (50, 115), (120, 135), engine_color, -1)
                        cv2.putText(display_frame, engine_text, (55, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
                
                # Kamera adı
                cv2.putText(display_frame, self.config['name'], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # OCR durumu
                ocr_text = f"OCR:{OCR_STATUS['current_engine'][:4].upper()}"
                cv2.putText(display_frame, ocr_text, (540, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 0), 1)
                
                _, jpeg = cv2.imencode('.jpg', display_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
                jpeg_buffers[self.camera_id] = jpeg.tobytes()
            
            time.sleep(0.01)

# --- DEDEKTÖR ---
class CentralDetector(threading.Thread):
    def __init__(self): 
        super().__init__()
        self.daemon = True
        self.last_check = 0
    
    def run(self):
        global ROI_LAST_CHECK
        print(">> Dedektör Devrede (ROI Destekli)")
        load_roi_settings()
        
        while True:
            # Hız kontrolü - 100ms aralık
            if time.time() - self.last_check < 0.10: 
                time.sleep(0.01)
                continue
            self.last_check = time.time()
            
            # ROI güncelle (30 saniyede bir)
            if time.time() - ROI_LAST_CHECK > 30:
                load_roi_settings()
            
            with buffer_lock: 
                active_cams = list(raw_frames.items())
            
            if not active_cams: 
                continue
            
            for cam_id, frame in active_cams:
                try:
                    # Slot numarasını al
                    slot = int(cam_id.split("-")[1])
                    
                    # ROI kontrolü
                    roi = get_roi_for_slot(slot)
                    detection_frame = frame
                    roi_offset = (0, 0)
                    
                    if roi:
                        # ROI varsa sadece o alanda ara
                        x1 = max(0, int(roi['x1']))
                        y1 = max(0, int(roi['y1']))
                        x2 = min(640, int(roi['x2']))
                        y2 = min(480, int(roi['y2']))
                        
                        if x2 > x1 + 50 and y2 > y1 + 30:
                            detection_frame = frame[y1:y2, x1:x2]
                            roi_offset = (x1, y1)
                    
                    # YOLO tespiti
                    results = GLOBAL_YOLO(detection_frame, verbose=False, conf=0.25, classes=TARGET_CLASSES)
                    
                    boxes_found = []
                    for r in results:
                        boxes = r.boxes.xyxy.cpu().numpy()
                        for box in boxes:
                            bx1, by1, bx2, by2 = map(int, box[:4])
                            
                            # ROI offset ekle
                            bx1 += roi_offset[0]
                            by1 += roi_offset[1]
                            bx2 += roi_offset[0]
                            by2 += roi_offset[1]
                            
                            # Çok küçük tespitleri atla
                            if (bx2 - bx1) < 40: continue
                            
                            boxes_found.append((bx1, by1, bx2, by2))
                            
                            # Plaka crop'ı
                            plate_crop = frame[by1:by2, bx1:bx2].copy()
                            
                            target_cam = None
                            for engine in engines: 
                                if engine.camera_id == cam_id: 
                                    target_cam = engine
                                    break
                            
                            if target_cam and plate_crop.size > 0 and ocr_queue.qsize() < 3:
                                try: 
                                    ocr_queue.put_nowait((target_cam, plate_crop, frame.copy()))
                                except: pass
                            break
                    
                    with buffer_lock:
                        if cam_id in detection_overlays:
                            detection_overlays[cam_id]['boxes'] = boxes_found
                            
                except Exception as e:
                    pass

# --- FLASK ---
def generate_mjpeg(camera_id):
    while True:
        with buffer_lock: 
            jpeg_data = jpeg_buffers.get(camera_id)
        if jpeg_data: 
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + jpeg_data + b'\r\n')
        else: 
            time.sleep(0.1)
            continue
        time.sleep(0.03)

@app.route('/video_feed/<camera_id>')
def video_feed(camera_id): 
    return Response(generate_mjpeg(camera_id), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/images/<path:filename>')
def serve_image(filename): 
    return send_from_directory(IMAGE_FOLDER, filename)

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'cameras': len([e for e in engines if e.is_connected])})

@app.route('/ocr-status')
def ocr_status():
    return jsonify({
        'current_engine': OCR_STATUS['current_engine'],
        'easyocr_status': 'ready' if OCR_STATUS['easyocr_ready'] else 'error',
        'paddle_status': 'ready' if OCR_STATUS['paddle_ready'] else 'error',
        'total_reads': OCR_STATUS['total_reads'],
        'last_plate': OCR_STATUS['last_plate'],
        'last_engine_used': OCR_STATUS['last_engine_used']
    })

def config_listener(streams):
    while True:
        try:
            res = requests.get(f"{API_URL}/api/cameras", timeout=2)
            if res.status_code == 200:
                data = res.json()
                slot_map = {1: None, 2: None, 3: None, 4: None}
                for cam in data: 
                    slot_map[cam['slot']] = cam
                for stream in streams: 
                    stream.update_config(slot_map[stream.slot_id])
        except: pass
        time.sleep(5)

# --- BAŞLATICI ---
engines = []

if __name__ == "__main__":
    print("\n>> 3. OCR Workers Başlatılıyor...")
    OCRWorker().start()
    OCRWorker().start()
    
    print(">> 4. Kamera Stream'leri Başlatılıyor...")
    for i in range(4):
        stream = CameraStream(slot_id=i+1)
        stream.start()
        engines.append(stream)
    
    print(">> 5. Dedektör Başlatılıyor...")
    CentralDetector().start()
    
    print(">> 6. Konfigürasyon Dinleyici Başlatılıyor...")
    threading.Thread(target=config_listener, args=(engines,), daemon=True).start()
    
    print("\n" + "="*50)
    print("   ✅ SİSTEM HAZIR")
    print(f"   🔧 OCR: {OCR_STATUS['current_engine'].upper()}")
    print(f"   📊 EasyOCR: {'✅' if OCR_STATUS['easyocr_ready'] else '❌'}")
    print(f"   📊 PaddleOCR: {'✅' if OCR_STATUS['paddle_ready'] else '❌'}")
    print("="*50 + "\n")
    
    app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False, threaded=True)
