from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
# DÜZELTME BURADA: 'Response' eklendi
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from datetime import datetime
from typing import Optional, List
from contextlib import asynccontextmanager
import json
import uvicorn
import os
import sqlite3
import requests
import psutil
import asyncio
import csv
import io
import shutil
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
from openpyxl.utils import get_column_letter

@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(broadcast_system_stats())
    yield
    task.cancel()

app = FastAPI(lifespan=lifespan)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_DIR = os.path.join(BASE_DIR, "captured_images")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
DB_PATH = os.path.join(BASE_DIR, "lpr.db")
DATA_DIR = os.path.join(BASE_DIR, "data")

if not os.path.exists(DATA_DIR): os.makedirs(DATA_DIR)

if not os.path.exists(IMAGE_DIR): os.makedirs(IMAGE_DIR)
app.mount("/images", StaticFiles(directory=IMAGE_DIR), name="images")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

# --- MODELLER ---
class SiteModel(BaseModel): name: str
class BlockModel(BaseModel): site_id: int; name: str; flat_count: int
class ResidentModel(BaseModel): block_id: int; flat_number: int; name: str; phone: str; plates: List[dict]
class GateModel(BaseModel): name: str; ip_address: str; endpoint: str
class CameraModel(BaseModel): 
    name: str; type: str; source: str; rtsp_user: Optional[str]=""; rtsp_pass: Optional[str]=""
    slot: int; gate_id: Optional[int]=None; direction: Optional[str]="GIRIS"
class PlateLog(BaseModel): plate: str; confidence: float; camera_id: str; image_path: Optional[str]=None
class SettingsModel(BaseModel): mode: str
class QuotaSettingsModel(BaseModel): 
    quota_enabled: bool; quota_limit: int; gate_trigger_enabled: bool
    tabela_display_time: Optional[int] = 10
    tabela_refresh_rate: Optional[int] = 500
    ocr_engine: Optional[str] = 'easyocr'
class ROIModel(BaseModel):
    slot: int
    roi: dict
    enabled: bool
class CamSettingsModel(BaseModel):
    slot: int
    brightness: int = 0
    contrast: float = 1.0

# Global: Son tespit edilen plaka (Tabela için)
LAST_PLATE_INFO = {"plate": "", "owner": "", "status": "", "site": "", "timestamp": ""}

# Global: Kamera ROI ve ayarları
CAMERA_ROI = {}  # {slot: {x1, y1, x2, y2, enabled}}
CAMERA_SETTINGS = {}  # {slot: {brightness, contrast}}

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL;") 
    c = conn.cursor()
    c.execute('CREATE TABLE IF NOT EXISTS sites (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT)')
    c.execute('CREATE TABLE IF NOT EXISTS blocks (id INTEGER PRIMARY KEY AUTOINCREMENT, site_id INTEGER, name TEXT, flat_count INTEGER)')
    c.execute('CREATE TABLE IF NOT EXISTS residents (id INTEGER PRIMARY KEY AUTOINCREMENT, block_id INTEGER, flat_number INTEGER, name TEXT, phone TEXT)')
    c.execute('CREATE TABLE IF NOT EXISTS plates (id INTEGER PRIMARY KEY AUTOINCREMENT, resident_id INTEGER, plate TEXT, status TEXT)')
    c.execute('CREATE TABLE IF NOT EXISTS gates (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, ip_address TEXT, endpoint TEXT)')
    c.execute('''CREATE TABLE IF NOT EXISTS cameras (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, type TEXT, source TEXT, rtsp_user TEXT, rtsp_pass TEXT, slot INTEGER, gate_id INTEGER, direction TEXT DEFAULT 'GIRIS')''')
    c.execute('CREATE TABLE IF NOT EXISTS logs (id INTEGER PRIMARY KEY AUTOINCREMENT, plate TEXT, timestamp TEXT, camera_id TEXT, image_path TEXT, status TEXT, owner TEXT, direction TEXT)')
    c.execute('CREATE TABLE IF NOT EXISTS parking_status (id INTEGER PRIMARY KEY AUTOINCREMENT, resident_id INTEGER, plate TEXT, is_inside INTEGER DEFAULT 0, entry_time TEXT)')
    c.execute('CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT)')
    c.execute("INSERT OR IGNORE INTO settings (key, value) VALUES ('performance_mode', 'low')")
    c.execute("INSERT OR IGNORE INTO settings (key, value) VALUES ('quota_enabled', 'false')")
    c.execute("INSERT OR IGNORE INTO settings (key, value) VALUES ('quota_limit', '2')")
    c.execute("INSERT OR IGNORE INTO settings (key, value) VALUES ('gate_trigger_enabled', 'true')")
    # Kamera tablosuna direction sütunu ekle (varsa hata vermez)
    try: c.execute("ALTER TABLE cameras ADD COLUMN direction TEXT DEFAULT 'GIRIS'")
    except: pass
    try: c.execute("ALTER TABLE logs ADD COLUMN direction TEXT")
    except: pass
    c.execute("SELECT count(*) FROM gates")
    if c.fetchone()[0] == 0: c.execute("INSERT INTO gates (name, ip_address, endpoint) VALUES (?, ?, ?)", ("Ana Giriş", "192.168.1.200", "/open"))
    conn.commit(); conn.close()

init_db()

class ConnectionManager:
    def __init__(self): self.active_connections: list[WebSocket] = []
    async def connect(self, websocket: WebSocket): await websocket.accept(); self.active_connections.append(websocket)
    def disconnect(self, websocket: WebSocket): self.active_connections.remove(websocket)
    async def broadcast(self, message: str):
        for c in self.active_connections:
            try: await c.send_text(message)
            except: pass
manager = ConnectionManager()

async def broadcast_system_stats():
    while True:
        try:
            msg = json.dumps({"type": "sys_stats", "cpu": psutil.cpu_percent(), "ram": psutil.virtual_memory().percent})
            await manager.broadcast(msg)
        except: pass
        await asyncio.sleep(5)

# --- IMPORT / EXPORT ---

@app.get("/api/backup/download")
def download_backup():
    """Veritabanı dosyasını indirir"""
    if os.path.exists(DB_PATH):
        return FileResponse(DB_PATH, filename=f"lpr_backup_{datetime.now().strftime('%Y%m%d')}.db", media_type='application/x-sqlite3')
    return {"error": "Veritabanı bulunamadı"}

@app.post("/api/backup/restore")
async def restore_backup(file: UploadFile = File(...)):
    """Veritabanı yedeğini geri yükler"""
    try:
        # Mevcut DB'yi yedekle
        if os.path.exists(DB_PATH):
            shutil.copy(DB_PATH, DB_PATH + ".bak")
        
        # Yeni dosyayı kaydet
        with open(DB_PATH, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        return {"status": "ok", "message": "Yedek başarıyla yüklendi. Lütfen sistemi yeniden başlatın."}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/api/export/template")
def get_template():
    """Excel şablonu oluşturur - Format: Durum 1=İzinli, 0=Yasaklı"""
    wb = Workbook()
    ws = wb.active
    ws.title = "Sakinler"
    
    # Başlık stilleri
    header_font = Font(bold=True, color="FFFFFF", size=11)
    header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
    header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin_border = Border(
        left=Side(style='thin'), right=Side(style='thin'),
        top=Side(style='thin'), bottom=Side(style='thin')
    )
    
    # Başlıklar
    headers = ['Site Adı', 'Blok Adı', 'Daire No', 'Ad Soyad', 'Telefon', 
               'Plaka1', 'Durum1', 'Plaka2', 'Durum2', 'Plaka3', 'Durum3', 
               'Plaka4', 'Durum4', 'Plaka5', 'Durum5']
    
    for col, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
        cell.border = thin_border
    
    # Örnek veriler (Durum: 1=İzinli, 0=Yasaklı)
    sample_data = [
        ['Güneş Sitesi', 'A Blok', 10, 'Ahmet Yılmaz', '05551234567', 
         '06ABC123', 1, '34XYZ99', 1, '', '', '', '', '', ''],
        ['Güneş Sitesi', 'B Blok', 5, 'Mehmet Demir', '05559876543', 
         '34ABC456', 1, '06DEF789', 0, '', '', '', '', '', ''],
    ]
    
    data_alignment = Alignment(horizontal="center", vertical="center")
    for row_idx, row_data in enumerate(sample_data, 2):
        for col_idx, value in enumerate(row_data, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.border = thin_border
            cell.alignment = data_alignment
    
    # Sütun genişlikleri
    column_widths = [15, 12, 10, 20, 15, 12, 8, 12, 8, 12, 8, 12, 8, 12, 8]
    for i, width in enumerate(column_widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    
    # Açıklama satırı
    ws.cell(row=5, column=1, value="📌 NOT: Durum sütunları için 1=İzinli, 0=Yasaklı kullanın")
    ws.merge_cells('A5:O5')
    ws.cell(row=5, column=1).font = Font(italic=True, color="FF0000", size=10)
    
    # Excel'i byte olarak kaydet
    output = io.BytesIO()
    wb.save(output)
    output.seek(0)
    
    return Response(
        output.getvalue(), 
        media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        headers={"Content-Disposition": "attachment; filename=sakinler_sablon.xlsx"}
    )

@app.get("/api/export/residents")
def export_residents():
    """Tüm sakinleri Excel olarak dışa aktar (Durum: 1=İzinli, 0=Yasaklı)"""
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        
        # Tüm sakinleri ve ilişkili verileri çek
        c.execute("""
            SELECT r.id, r.flat_number, r.name, r.phone, 
                   b.name as block_name, s.name as site_name
            FROM residents r 
            JOIN blocks b ON r.block_id = b.id 
            JOIN sites s ON b.site_id = s.id
            ORDER BY s.name, b.name, r.flat_number
        """)
        residents = c.fetchall()
        
        # Excel oluştur
        wb = Workbook()
        ws = wb.active
        ws.title = "Sakinler"
        
        # Başlık stilleri
        header_font = Font(bold=True, color="FFFFFF", size=11)
        header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        header_alignment = Alignment(horizontal="center", vertical="center")
        thin_border = Border(
            left=Side(style='thin'), right=Side(style='thin'),
            top=Side(style='thin'), bottom=Side(style='thin')
        )
        
        # Başlıklar
        headers = ['Site Adı', 'Blok Adı', 'Daire No', 'Ad Soyad', 'Telefon', 
                   'Plaka1', 'Durum1', 'Plaka2', 'Durum2', 'Plaka3', 'Durum3', 
                   'Plaka4', 'Durum4', 'Plaka5', 'Durum5']
        
        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=header)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_alignment
            cell.border = thin_border
        
        # Veri satırları
        data_alignment = Alignment(horizontal="center", vertical="center")
        izinli_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
        yasakli_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
        
        for row_idx, res in enumerate(residents, 2):
            # Bu sakinin plakalarını çek
            c.execute("SELECT plate, status FROM plates WHERE resident_id=?", (res['id'],))
            plates = c.fetchall()
            
            # Satır verisi
            row_data = [
                res['site_name'],
                res['block_name'],
                res['flat_number'],
                res['name'],
                res['phone'] or ''
            ]
            
            # Plakaları ekle (max 5) - Durum: 1=İzinli, 0=Yasaklı
            for i in range(5):
                if i < len(plates):
                    row_data.append(plates[i]['plate'])
                    row_data.append(1 if plates[i]['status'] == 'IZINLI' else 0)
                else:
                    row_data.append('')
                    row_data.append('')
            
            # Hücrelere yaz
            for col_idx, value in enumerate(row_data, 1):
                cell = ws.cell(row=row_idx, column=col_idx, value=value)
                cell.border = thin_border
                cell.alignment = data_alignment
                
                # Durum hücrelerini renklendir
                if col_idx in [7, 9, 11, 13, 15] and value != '':
                    cell.fill = izinli_fill if value == 1 else yasakli_fill
        
        conn.close()
        
        # Sütun genişlikleri
        column_widths = [15, 12, 10, 20, 15, 12, 8, 12, 8, 12, 8, 12, 8, 12, 8]
        for i, width in enumerate(column_widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = width
        
        # Excel'i byte olarak kaydet
        output = io.BytesIO()
        wb.save(output)
        output.seek(0)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return Response(
            output.getvalue(), 
            media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            headers={"Content-Disposition": f"attachment; filename=sakinler_export_{timestamp}.xlsx"}
        )
        
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/api/import/residents")
async def import_residents(file: UploadFile = File(...)):
    """Excel dosyasından toplu veri yükler - Format: Durum 1=İzinli, 0=Yasaklı"""
    try:
        content = await file.read()
        filename = file.filename.lower()
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        count = 0
        errors = []
        
        # Excel veya CSV dosyasını oku
        if filename.endswith(('.xlsx', '.xls')):
            # Excel dosyası
            wb = load_workbook(io.BytesIO(content), data_only=True)
            ws = wb.active
            
            rows = list(ws.iter_rows(min_row=2, values_only=True))  # İlk satır başlık
            
            for line_num, row in enumerate(rows, start=2):
                try:
                    if not row or len(row) < 5:
                        continue
                    
                    site_name = str(row[0]).strip() if row[0] else ''
                    block_name = str(row[1]).strip() if row[1] else ''
                    flat_num = str(row[2]).strip() if row[2] else ''
                    name = str(row[3]).strip() if row[3] else ''
                    phone = str(row[4]).strip() if row[4] else ''
                    
                    if not site_name or not block_name or not name or site_name == 'None':
                        continue
                    
                    # Plakaları çıkar (Excel format: Plaka, Durum çiftleri - Durum: 1/0)
                    plates_data = []
                    i = 5
                    while i < len(row) - 1:
                        plate_val = row[i] if i < len(row) else None
                        status_val = row[i+1] if i+1 < len(row) else None
                        
                        plate = str(plate_val).strip().upper().replace(" ", "") if plate_val and str(plate_val) != 'None' else ''
                        
                        if plate:
                            # Durum: 1=İzinli, 0=Yasaklı, veya metin IZINLI/YASAKLI
                            if status_val is not None:
                                if str(status_val) in ['1', '1.0', 'True', 'IZINLI', 'İZİNLİ']:
                                    status = 'IZINLI'
                                elif str(status_val) in ['0', '0.0', 'False', 'YASAKLI']:
                                    status = 'YASAKLI'
                                else:
                                    status = 'IZINLI'  # Varsayılan
                            else:
                                status = 'IZINLI'
                            
                            plates_data.append({'plate': plate, 'status': status})
                        i += 2
                    
                    # Veritabanı işlemleri
                    # 1. Siteyi Bul veya Oluştur
                    c.execute("SELECT id FROM sites WHERE name=?", (site_name,))
                    site = c.fetchone()
                    if not site:
                        c.execute("INSERT INTO sites (name) VALUES (?)", (site_name,))
                        site_id = c.lastrowid
                    else:
                        site_id = site[0]
                    
                    # 2. Bloğu Bul veya Oluştur
                    c.execute("SELECT id FROM blocks WHERE site_id=? AND name=?", (site_id, block_name))
                    block = c.fetchone()
                    if not block:
                        c.execute("INSERT INTO blocks (site_id, name, flat_count) VALUES (?, ?, ?)", (site_id, block_name, 50))
                        block_id = c.lastrowid
                    else:
                        block_id = block[0]
                    
                    # 3. Sakini Ekle veya Güncelle
                    c.execute("SELECT id FROM residents WHERE block_id=? AND flat_number=?", (block_id, flat_num))
                    res = c.fetchone()
                    if res:
                        res_id = res[0]
                        c.execute("UPDATE residents SET name=?, phone=? WHERE id=?", (name, phone, res_id))
                    else:
                        c.execute("INSERT INTO residents (block_id, flat_number, name, phone) VALUES (?, ?, ?, ?)", (block_id, flat_num, name, phone))
                        res_id = c.lastrowid
                    
                    # 4. Plakaları Ekle
                    c.execute("DELETE FROM plates WHERE resident_id=?", (res_id,))
                    for p_data in plates_data[:5]:
                        c.execute("INSERT INTO plates (resident_id, plate, status) VALUES (?, ?, ?)", 
                                 (res_id, p_data['plate'], p_data['status']))
                    
                    count += 1
                    
                except Exception as row_error:
                    errors.append(f"Satır {line_num}: {str(row_error)}")
        
        else:
            # CSV desteği (geriye uyumluluk)
            decoded = content.decode('utf-8-sig').splitlines()
            reader = csv.reader(decoded)
            headers = next(reader, None)
            
            for line_num, row in enumerate(reader, start=2):
                try:
                    if len(row) < 5:
                        continue
                    
                    site_name = row[0].strip()
                    block_name = row[1].strip()
                    flat_num = row[2].strip()
                    name = row[3].strip()
                    phone = row[4].strip() if len(row) > 4 else ''
                    
                    if not site_name or not block_name or not name:
                        continue
                    
                    plates_data = []
                    i = 5
                    while i < len(row) - 1:
                        plate = row[i].strip().upper().replace(" ", "") if row[i] else ''
                        status_raw = row[i+1].strip() if len(row) > i+1 and row[i+1] else '1'
                        if plate:
                            if status_raw in ['1', 'IZINLI', 'İZİNLİ']:
                                status = 'IZINLI'
                            elif status_raw in ['0', 'YASAKLI']:
                                status = 'YASAKLI'
                            else:
                                status = 'IZINLI'
                            plates_data.append({'plate': plate, 'status': status})
                        i += 2
                    
                    # Veritabanı işlemleri (yukarıdaki ile aynı)
                    c.execute("SELECT id FROM sites WHERE name=?", (site_name,))
                    site = c.fetchone()
                    if not site:
                        c.execute("INSERT INTO sites (name) VALUES (?)", (site_name,))
                        site_id = c.lastrowid
                    else:
                        site_id = site[0]
                    
                    c.execute("SELECT id FROM blocks WHERE site_id=? AND name=?", (site_id, block_name))
                    block = c.fetchone()
                    if not block:
                        c.execute("INSERT INTO blocks (site_id, name, flat_count) VALUES (?, ?, ?)", (site_id, block_name, 50))
                        block_id = c.lastrowid
                    else:
                        block_id = block[0]
                    
                    c.execute("SELECT id FROM residents WHERE block_id=? AND flat_number=?", (block_id, flat_num))
                    res = c.fetchone()
                    if res:
                        res_id = res[0]
                        c.execute("UPDATE residents SET name=?, phone=? WHERE id=?", (name, phone, res_id))
                    else:
                        c.execute("INSERT INTO residents (block_id, flat_number, name, phone) VALUES (?, ?, ?, ?)", (block_id, flat_num, name, phone))
                        res_id = c.lastrowid
                    
                    c.execute("DELETE FROM plates WHERE resident_id=?", (res_id,))
                    for p_data in plates_data[:5]:
                        c.execute("INSERT INTO plates (resident_id, plate, status) VALUES (?, ?, ?)", 
                                 (res_id, p_data['plate'], p_data['status']))
                    
                    count += 1
                    
                except Exception as row_error:
                    errors.append(f"Satır {line_num}: {str(row_error)}")
        
        conn.commit()
        conn.close()
        
        message = f"✅ {count} kayıt başarıyla aktarıldı."
        if errors:
            message += f" ⚠️ ({len(errors)} satırda hata)"
        
        return {"status": "ok", "message": message, "errors": errors[:10]}
        
    except Exception as e:
        return {"status": "error", "message": f"Hata: {str(e)}"}

# --- API ---
@app.get("/api/settings")
def get_settings():
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    settings = {}
    c.execute("SELECT key, value FROM settings")
    for row in c.fetchall():
        settings[row[0]] = row[1]
    conn.close()
    return {
        "mode": settings.get('performance_mode', 'low'),
        "quota_enabled": settings.get('quota_enabled', 'false') == 'true',
        "quota_limit": int(settings.get('quota_limit', '2')),
        "gate_trigger_enabled": settings.get('gate_trigger_enabled', 'true') == 'true',
        "tabela_display_time": int(settings.get('tabela_display_time', '10')),
        "tabela_refresh_rate": int(settings.get('tabela_refresh_rate', '500')),
        "ocr_engine": settings.get('ocr_engine', 'easyocr')
    }

@app.get("/api/tabela/settings")
def get_tabela_settings():
    """Tabela için ayarları döndür"""
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    settings = {}
    c.execute("SELECT key, value FROM settings")
    for row in c.fetchall():
        settings[row[0]] = row[1]
    conn.close()
    return {
        "display_time": int(settings.get('tabela_display_time', '10')),
        "refresh_rate": int(settings.get('tabela_refresh_rate', '500'))
    }

@app.post("/api/settings")
def set_settings(s: SettingsModel):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("REPLACE INTO settings (key, value) VALUES ('performance_mode', ?)", (s.mode,))
    return {"status": "ok", "mode": s.mode}

@app.post("/api/settings/quota")
def set_quota_settings(s: QuotaSettingsModel):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("REPLACE INTO settings (key, value) VALUES ('quota_enabled', ?)", (str(s.quota_enabled).lower(),))
        conn.execute("REPLACE INTO settings (key, value) VALUES ('quota_limit', ?)", (str(s.quota_limit),))
        conn.execute("REPLACE INTO settings (key, value) VALUES ('gate_trigger_enabled', ?)", (str(s.gate_trigger_enabled).lower(),))
        conn.execute("REPLACE INTO settings (key, value) VALUES ('tabela_display_time', ?)", (str(s.tabela_display_time),))
        conn.execute("REPLACE INTO settings (key, value) VALUES ('tabela_refresh_rate', ?)", (str(s.tabela_refresh_rate),))
        conn.execute("REPLACE INTO settings (key, value) VALUES ('ocr_engine', ?)", (s.ocr_engine or 'easyocr',))
    return {"status": "ok"}

# ROI (Plaka Okuma Alanı) API'leri
@app.post("/api/camera/roi")
def set_camera_roi(data: ROIModel):
    global CAMERA_ROI
    CAMERA_ROI[data.slot] = {
        "roi": data.roi,
        "enabled": data.enabled
    }
    # Dosyaya da kaydet (kalıcılık için)
    roi_file = os.path.join(DATA_DIR, "camera_roi.json")
    try:
        with open(roi_file, "w") as f:
            json.dump(CAMERA_ROI, f)
    except: pass
    return {"status": "ok"}

@app.get("/api/camera/roi/{slot}")
def get_camera_roi(slot: int):
    global CAMERA_ROI
    # Dosyadan yükle
    roi_file = os.path.join(DATA_DIR, "camera_roi.json")
    if os.path.exists(roi_file):
        try:
            with open(roi_file, "r") as f:
                CAMERA_ROI = json.load(f)
                # JSON keys are strings, convert to int
                CAMERA_ROI = {int(k): v for k, v in CAMERA_ROI.items()}
        except: pass
    
    if slot in CAMERA_ROI:
        return CAMERA_ROI[slot]
    return {"roi": None, "enabled": False}

@app.get("/api/camera/roi-all")
def get_all_roi():
    """Tüm ROI ayarlarını döndür (detector için)"""
    global CAMERA_ROI
    roi_file = os.path.join(DATA_DIR, "camera_roi.json")
    if os.path.exists(roi_file):
        try:
            with open(roi_file, "r") as f:
                CAMERA_ROI = json.load(f)
                CAMERA_ROI = {int(k): v for k, v in CAMERA_ROI.items()}
        except: pass
    return CAMERA_ROI

# Kamera Görüntü Ayarları
@app.post("/api/camera/settings")
def set_camera_settings(data: CamSettingsModel):
    global CAMERA_SETTINGS
    CAMERA_SETTINGS[data.slot] = {
        "brightness": data.brightness,
        "contrast": data.contrast
    }
    # Dosyaya kaydet
    settings_file = os.path.join(DATA_DIR, "camera_settings.json")
    try:
        with open(settings_file, "w") as f:
            json.dump(CAMERA_SETTINGS, f)
    except: pass
    return {"status": "ok"}

@app.get("/api/camera/settings/{slot}")
def get_camera_settings(slot: int):
    global CAMERA_SETTINGS
    settings_file = os.path.join(DATA_DIR, "camera_settings.json")
    if os.path.exists(settings_file):
        try:
            with open(settings_file, "r") as f:
                CAMERA_SETTINGS = json.load(f)
                CAMERA_SETTINGS = {int(k): v for k, v in CAMERA_SETTINGS.items()}
        except: pass
    
    if slot in CAMERA_SETTINGS:
        return CAMERA_SETTINGS[slot]
    return {"brightness": 0, "contrast": 1.0}

# Kapı Tetikleme Test API
@app.post("/api/gate/test/{gate_id}")
async def test_gate(gate_id: int):
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row; c = conn.cursor()
    c.execute("SELECT * FROM gates WHERE id=?", (gate_id,))
    gate = c.fetchone()
    conn.close()
    if not gate:
        return {"status": "error", "message": "Kapı bulunamadı"}
    try:
        url = f"http://{gate['ip_address']}{gate['endpoint']}"
        response = requests.get(url, timeout=3)
        return {"status": "ok", "message": f"Kapı tetiklendi: {gate['name']}"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

# LED/Tabela API - Son tespit edilen plaka bilgisi
@app.get("/api/led/status")
def led_status():
    """P10 LED paneller için son plaka bilgisi"""
    return LAST_PLATE_INFO

@app.get("/api/tabela/status")
def tabela_status():
    """Tabela ekranı için son plaka bilgisi"""
    return LAST_PLATE_INFO

@app.post("/api/sites")
def add_site(site: SiteModel):
    with sqlite3.connect(DB_PATH) as conn: conn.execute("INSERT INTO sites (name) VALUES (?)", (site.name,))
    return {"status": "ok"}
@app.put("/api/sites/{id}")
def update_site(id: int, site: SiteModel):
    with sqlite3.connect(DB_PATH) as conn: conn.execute("UPDATE sites SET name=? WHERE id=?", (site.name, id))
    return {"status": "updated"}
@app.get("/api/sites")
def get_sites():
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row; c = conn.cursor()
    c.execute("SELECT * FROM sites"); sites = [dict(row) for row in c.fetchall()]
    for s in sites: c.execute("SELECT * FROM blocks WHERE site_id = ?", (s["id"],)); s["blocks"] = [dict(row) for row in c.fetchall()]
    conn.close(); return sites
@app.delete("/api/sites/{id}")
def del_site(id: int):
    with sqlite3.connect(DB_PATH) as conn: conn.execute("DELETE FROM sites WHERE id=?", (id,)); conn.execute("DELETE FROM blocks WHERE site_id=?", (id,))
    return {"status": "ok"}
@app.post("/api/blocks")
def add_block(block: BlockModel):
    with sqlite3.connect(DB_PATH) as conn: conn.execute("INSERT INTO blocks (site_id, name, flat_count) VALUES (?, ?, ?)", (block.site_id, block.name, block.flat_count))
    return {"status": "ok"}
@app.put("/api/blocks/{id}")
def update_block(id: int, block: BlockModel):
    with sqlite3.connect(DB_PATH) as conn: conn.execute("UPDATE blocks SET name=?, flat_count=? WHERE id=?", (block.name, block.flat_count, id))
    return {"status": "updated"}

@app.post("/api/residents")
def add_res(res: ResidentModel):
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    c.execute("INSERT INTO residents (block_id, flat_number, name, phone) VALUES (?, ?, ?, ?)", (res.block_id, res.flat_number, res.name, res.phone))
    rid = c.lastrowid
    for p in res.plates[:5]: c.execute("INSERT INTO plates (resident_id, plate, status) VALUES (?, ?, ?)", (rid, p['plate'].upper().replace(" ", ""), p['status']))
    conn.commit(); conn.close(); return {"status": "ok"}
@app.put("/api/residents/{id}")
def upd_res(id: int, res: ResidentModel):
    conn = sqlite3.connect(DB_PATH); c = conn.cursor()
    c.execute("UPDATE residents SET block_id=?, flat_number=?, name=?, phone=? WHERE id=?", (res.block_id, res.flat_number, res.name, res.phone, id))
    c.execute("DELETE FROM plates WHERE resident_id=?", (id,))
    for p in res.plates[:5]: 
        if p['plate']: c.execute("INSERT INTO plates (resident_id, plate, status) VALUES (?, ?, ?)", (id, p['plate'].upper().replace(" ", ""), p['status']))
    conn.commit(); conn.close(); return {"status": "updated"}
@app.get("/api/residents")
def get_res():
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row; c = conn.cursor()
    c.execute("SELECT r.*, b.name as block_name, b.id as block_id_real, s.name as site_name FROM residents r JOIN blocks b ON r.block_id = b.id JOIN sites s ON b.site_id = s.id")
    res = [dict(row) for row in c.fetchall()]
    for r in res: c.execute("SELECT plate, status FROM plates WHERE resident_id=?", (r["id"],)); r["plates"] = [dict(row) for row in c.fetchall()]
    conn.close(); return res
@app.delete("/api/residents/{id}")
def del_res_api(id: int):
    with sqlite3.connect(DB_PATH) as conn: conn.execute("DELETE FROM residents WHERE id=?", (id,)); conn.execute("DELETE FROM plates WHERE resident_id=?", (id,))
    return {"status": "ok"}
@app.post("/api/gates")
def add_gate(g: GateModel):
    with sqlite3.connect(DB_PATH) as conn: conn.execute("INSERT INTO gates (name, ip_address, endpoint) VALUES (?,?,?)", (g.name, g.ip_address, g.endpoint))
    return {"status": "ok"}
@app.put("/api/gates/{id}")
def update_gate(id: int, g: GateModel):
    with sqlite3.connect(DB_PATH) as conn: conn.execute("UPDATE gates SET name=?, ip_address=?, endpoint=? WHERE id=?", (g.name, g.ip_address, g.endpoint, id))
    return {"status": "updated"}
@app.get("/api/gates")
def get_gates():
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row; c = conn.cursor()
    c.execute("SELECT * FROM gates"); res = [dict(row) for row in c.fetchall()]
    conn.close(); return res
@app.delete("/api/gates/{id}")
def del_gate(id: int):
    with sqlite3.connect(DB_PATH) as conn: conn.execute("DELETE FROM gates WHERE id=?", (id,))
    return {"status": "ok"}
@app.post("/api/cameras")
def add_cam(cm: CameraModel):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM cameras WHERE slot=?", (cm.slot,)) 
        conn.execute("INSERT INTO cameras (name, type, source, rtsp_user, rtsp_pass, slot, gate_id, direction) VALUES (?,?,?,?,?,?,?,?)", 
                    (cm.name, cm.type, cm.source, cm.rtsp_user, cm.rtsp_pass, cm.slot, cm.gate_id, cm.direction or 'GIRIS'))
    return {"status": "ok"}
@app.put("/api/cameras/{id}")
def update_cam(id: int, cm: CameraModel):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("UPDATE cameras SET name=?, type=?, source=?, rtsp_user=?, rtsp_pass=?, slot=?, gate_id=?, direction=? WHERE id=?", 
                    (cm.name, cm.type, cm.source, cm.rtsp_user, cm.rtsp_pass, cm.slot, cm.gate_id, cm.direction or 'GIRIS', id))
    return {"status": "updated"}
@app.get("/api/cameras")
def get_cams():
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row; c = conn.cursor()
    c.execute("SELECT c.*, g.name as gate_name FROM cameras c LEFT JOIN gates g ON c.gate_id=g.id ORDER BY c.slot ASC")
    res = [dict(row) for row in c.fetchall()]
    conn.close(); return res
@app.delete("/api/cameras/{id}")
def del_cam(id: int):
    with sqlite3.connect(DB_PATH) as conn: conn.execute("DELETE FROM cameras WHERE id=?", (id,))
    return {"status": "ok"}

@app.post("/api/log-plate")
async def log_plate(data: PlateLog):
    global LAST_PLATE_INFO
    print(f"📥 LOG: {data.plate} from {data.camera_id}")
    timestamp = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row; c = conn.cursor()
    
    # Ayarları al
    settings = {}
    c.execute("SELECT key, value FROM settings")
    for row in c.fetchall(): settings[row[0]] = row[1]
    quota_enabled = settings.get('quota_enabled', 'false') == 'true'
    quota_limit = int(settings.get('quota_limit', '2'))
    gate_trigger_enabled = settings.get('gate_trigger_enabled', 'true') == 'true'
    
    # Kamera yönünü al
    cam_direction = "GIRIS"
    try:
        slot_num = int(data.camera_id.split("-")[1])
        c.execute("SELECT direction FROM cameras WHERE slot = ?", (slot_num,))
        cam_row = c.fetchone()
        if cam_row: cam_direction = cam_row['direction'] or 'GIRIS'
    except: pass
    
    # Plaka bilgisini al
    c.execute("""SELECT p.status, p.resident_id, r.name as owner, r.phone, r.flat_number, 
                 b.name as block_name, s.name as site_name 
                 FROM plates p 
                 JOIN residents r ON p.resident_id = r.id 
                 JOIN blocks b ON r.block_id = b.id 
                 JOIN sites s ON b.site_id = s.id
                 WHERE p.plate = ?""", (data.plate,))
    result = c.fetchone()
    
    plate_status = "MİSAFİR"; owner_info = "Tanımsız Araç"; access_granted = False
    site_name = ""; quota_message = ""
    resident_id = None
    
    if result:
        plate_status = result["status"]
        owner_info = f"{result['block_name']} / D:{result['flat_number']} - {result['owner']}"
        site_name = result["site_name"]
        resident_id = result["resident_id"]
        
        if plate_status == "IZINLI":
            # Kota kontrolü
            if quota_enabled and cam_direction == "GIRIS":
                # Bu dairenin içeride kaç aracı var?
                c.execute("""SELECT COUNT(*) as cnt FROM parking_status ps 
                           JOIN plates pl ON ps.plate = pl.plate 
                           WHERE pl.resident_id = ? AND ps.is_inside = 1""", (resident_id,))
                inside_count = c.fetchone()['cnt']
                
                if inside_count >= quota_limit:
                    access_granted = False
                    plate_status = "KOTA_DOLU"
                    quota_message = f"Otopark kotası dolu ({inside_count}/{quota_limit})"
                    print(f"⚠️ KOTA DOLU: {data.plate} - {owner_info}")
                else:
                    access_granted = True
            else:
                access_granted = True
            
            # Giriş/Çıkış kaydı (kota aktifse)
            if quota_enabled and access_granted:
                if cam_direction == "GIRIS":
                    c.execute("INSERT OR REPLACE INTO parking_status (resident_id, plate, is_inside, entry_time) VALUES (?, ?, 1, ?)", 
                             (resident_id, data.plate, timestamp))
                elif cam_direction == "CIKIS":
                    c.execute("UPDATE parking_status SET is_inside = 0 WHERE plate = ?", (data.plate,))
            
    # Log kaydet
    c.execute("INSERT INTO logs (plate, timestamp, camera_id, image_path, status, owner, direction) VALUES (?, ?, ?, ?, ?, ?, ?)", 
             (data.plate, timestamp, data.camera_id, data.image_path, plate_status, owner_info, cam_direction))
    conn.commit()
    
    # Tabela için son plaka bilgisini güncelle
    LAST_PLATE_INFO = {
        "plate": data.plate,
        "owner": owner_info,
        "status": plate_status,
        "site": site_name,
        "timestamp": timestamp,
        "direction": cam_direction,
        "quota_message": quota_message
    }
    
    # Kapı tetikleme
    if access_granted and gate_trigger_enabled:
        try:
            slot_num = int(data.camera_id.split("-")[1])
            c.execute("SELECT g.ip_address, g.endpoint FROM cameras c JOIN gates g ON c.gate_id = g.id WHERE c.slot = ? LIMIT 1", (slot_num,))
            gate_info = c.fetchone()
            if gate_info:
                url = f"http://{gate_info['ip_address']}{gate_info['endpoint']}"
                print(f"🚪 Kapı tetikleniyor: {url}")
                try: requests.get(url, timeout=2)
                except Exception as e: print(f"❌ Kapı hatası: {e}")
        except: pass
    conn.close()
    
    msg = json.dumps({
        "type": "log", 
        "plate": data.plate, 
        "time": timestamp, 
        "timestamp": timestamp,
        "camera": data.camera_id, 
        "image_path": data.image_path, 
        "status": plate_status, 
        "owner": owner_info,
        "gate_opened": access_granted,
        "direction": cam_direction,
        "quota_message": quota_message
    })
    await manager.broadcast(msg)
    return {"status": "ok", "gate_opened": access_granted}

@app.get("/")
async def get_dashboard():
    html_path = os.path.join(FRONTEND_DIR, "dashboard.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f: return HTMLResponse(content=f.read())
    return HTMLResponse(content="Dashboard Yok!", status_code=404)

@app.get("/tabela")
async def get_tabela():
    html_path = os.path.join(FRONTEND_DIR, "tabela.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f: return HTMLResponse(content=f.read())
    return HTMLResponse(content="Tabela sayfası bulunamadı!", status_code=404)
@app.get("/api/history")
async def get_history():
    conn = sqlite3.connect(DB_PATH); conn.row_factory = sqlite3.Row; c = conn.cursor()
    c.execute("SELECT * FROM logs ORDER BY id DESC LIMIT 50"); history = [dict(row) for row in c.fetchall()]; conn.close()
    return JSONResponse(content=history)
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try: 
        while True: await websocket.receive_text()
    except WebSocketDisconnect: manager.disconnect(websocket)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)