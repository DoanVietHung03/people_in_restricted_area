# Restricted Area Monitor

Flask app nhan dien nguoi di vao restricted area tu RTSP hoac `test.mp4`, tracking bang `supervision.ByteTrack`, luu crop event va lich su CSV.

## Chay nhanh

1. Cai package Python:

   ```powershell
   venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Tao RTSP tu `test.mp4` bang MediaMTX va FFmpeg:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\start_rtsp_stream.ps1
   ```

   Script mac dinh publish vao:

   ```text
   rtsp://127.0.0.1:8554/restricted-area
   ```

3. Chay Flask:

   ```powershell
   venv\Scripts\python.exe main.py
   ```

4. Mo:

   ```text
   http://127.0.0.1:5000
   ```

## Luong su dung

- Tab `Zone`: chon frame tu RTSP, live, hoac `test.mp4`; click len video de tao polygon; bam `Save zone`.
- Tab `Live`: chon `Auto`, `RTSP`, hoac `test.mp4`; bam `Start`.
- Tab `Crops`: xem anh crop cua nguoi di vao restricted area.
- Tab `History`: xem bang event va tai CSV.

## Workflow runtime

Kien truc runtime hoc theo project LPR/OCR tham khao, nhung rut gon cho mot luong restricted-area:

```text
MediaMTX/RTSP hoac test.mp4
  -> capture thread
  -> latest-frame queue, tu bo frame cu khi xu ly cham
  -> AI consumer thread
  -> YOLO person detection
  -> supervision.ByteTrack
  -> polygon restricted-zone check
  -> async event logger
  -> Flask MJPEG stream + crops + history CSV
```

Trong tab `Live` co cac chi so `Captured`, `Processed`, `Dropped`, `Queue`, `Reconnects`, `Warm-up` de biet pipeline co bi tre hoac mat RTSP hay khong.

## Output

- Event JSON: `data/events.json`
- History CSV: `data/history.csv`, tai qua `/api/history.csv`
- Anh crop: `static/crops/`
- Video offline da xu ly: `outputs/`

## Chay offline khong can web

Dung `local_process_clip.py` de doc MP4, chay YOLO + ByteTrack, tim frame dau tien co nguoi, roi luu video da annotate tu do den 60 giay sau:

```powershell
venv\Scripts\python.exe local_process_clip.py --input test.mp4
```

Output mac dinh:

```text
outputs/test_processed_person_clip.mp4
```

Neu muon trigger theo nguoi vao zone da luu trong `data/zone.json`:

```powershell
venv\Scripts\python.exe local_process_clip.py --input test.mp4 --trigger zone
```

Tuy chinh ten file output hoac thoi luong:

```powershell
venv\Scripts\python.exe local_process_clip.py --input test.mp4 --output outputs\clip_zone.mp4 --duration 60
```

Gia lap dieu kien buoi toi hoac camera hong ngoai IR:

```powershell
venv\Scripts\python.exe local_process_clip.py --input test.mp4 --effect night --output outputs\night_clip.mp4
venv\Scripts\python.exe local_process_clip.py --input test.mp4 --effect ir --output outputs\ir_clip.mp4
```

`--effect night` lam toi khung hinh, giam saturation, them noise va vignette. Co 3 muc:

```powershell
venv\Scripts\python.exe local_process_clip.py --input test.mp4 --effect night --night-strength dusk
venv\Scripts\python.exe local_process_clip.py --input test.mp4 --effect night --night-strength night
venv\Scripts\python.exe local_process_clip.py --input test.mp4 --effect night --night-strength deep-night
```

Mac dinh la `night`; `dusk` nhe hon, `deep-night` la muc nang.
`--effect ir` chuyen sang grayscale tuong phan cao, them hotspot/noise giong camera IR.

## Ghi chu moi truong

- May can co `mediamtx` va `ffmpeg` trong PATH de publish `test.mp4` thanh RTSP.
- Neu chua cai MediaMTX/FFmpeg, van co the chon source `test.mp4` trong tab Live de test web, YOLO, ByteTrack, zone va crop.
- Lan dau chay model `yolo11n.pt`, Ultralytics co the can tai weights. Co the dat weights san trong thu muc project hoac cau hinh bang bien moi truong:

  ```powershell
  $env:YOLO_MODEL="D:\path\to\yolo11n.pt"
  ```

## Cau hinh huu ich

```powershell
$env:RTSP_URL="rtsp://127.0.0.1:8554/restricted-area"
$env:TEST_VIDEO="D:\HProjecT\People_restricted_area\test.mp4"
$env:CONFIDENCE_THRESHOLD="0.35"
$env:CROP_COOLDOWN_SECONDS="8"
$env:PROCESS_WIDTH="960"
$env:FRAME_QUEUE_SIZE="2"
$env:MODEL_WARMUP_RUNS="1"
```
