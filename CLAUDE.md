# Bangkok CCTV → Fire Truck Routing (2110531 Data Science Project, Grad)

## เป้าหมายโปรเจกต์
แนะนำเส้นทางรถดับเพลิงในกรุงเทพฯ โดยใช้สภาพรถติดจริงที่นับได้จากภาพ CCTV
คำถามหลัก: "เมื่อเกิดไฟไหม้ รถดับเพลิงควรออกจากสถานีไหน และไปทางไหนเร็วที่สุด ในแต่ละชั่วโมง"

## ข้อมูล
- ภาพ CCTV จาก BMA: 100 กล้อง, 604–631 ภาพ/กล้อง (รวม 61,319), 25–31 ส.ค. 2026
- เก็บภาพทุก ~10 นาที เฉพาะช่วง 06:00–21:00 เท่านั้น (ไม่มีภาพช่วงกลางคืนดึก) → วิเคราะห์/routing รายชั่วโมงได้แค่ 06–20 น.
- ต้นฉบับอยู่ที่ `data/raw/download/` (`cctv_images.zip`, `cctv_info.csv` = camera_id, ชื่อจุด, lat/lon, image_count)
- แตก zip ด้วย `python -m src.pipeline.extract_images` → `data/raw/images/<camera_id>/<camera_id>_<location>_<detail>_YYYYMMDD_HHMMSS.jpg`
- ภาพขนาด 352×288 มีทั้งกลางวัน/โพล้เพล้/ฝน/แสงสะท้อน มุมกล้องต่างกัน
- ภาพเสีย ~504 ไฟล์ (<5KB): จริง ๆ เป็น PNG สีขาวล้วน (กล้องออฟไลน์) แต่ตั้งนามสกุลเป็น .jpg → ต้องกรองออกตอน cleaning

## องค์ประกอบที่ต้องมี (ตามเกณฑ์)
1. Data Engineering: cleaning + pipeline รันจบ end-to-end (Prefect)
2. Data Science: วิเคราะห์ pattern เวลา/พื้นที่ + โมเดล
3. BI Dashboard: Streamlit + Folium
4. Insights
+ Web scraping/API ≥ 3 แหล่ง (ไม่นับเป็น DE): OSM (OSMnx/Overpass: ถนน + สถานีดับเพลิง), Open-Meteo (ฝนรายชั่วโมง), ข่าว/ข้อมูลไฟไหม้จริง
+ ห้ามใช้โมเดลจาก Midterm: ต้อง fine-tune YOLO ใหม่ด้วยภาพ CCTV ของเรา

## โมเดล
1. YOLO (ultralytics) fine-tune: car, motorcycle, bus, truck → นับรถ + occupancy ต่อภาพ
2. LightGBM: ประมาณความหนาแน่นของถนนที่ไม่มีกล้อง (features: ประเภทถนน, lanes, betweenness, ชั่วโมง, weekday/weekend) — split ตามกล้อง
3. Routing: Dijkstra บนกราฟ OSMnx, edge weight = travel_time × f(density) (BPR-style) + isochrone 10 นาที

## โครงสร้างโฟลเดอร์
```
data/raw/        ข้อมูลดิบ (ห้ามแก้)
data/interim/    ผลกลางทาง
data/processed/  ตารางพร้อมใช้ (Parquet)
src/scraping/    scraper/API แต่ละแหล่ง
src/pipeline/    Prefect flows
src/vision/      label prep, train, inference YOLO
src/analysis/    analysis + LightGBM
src/routing/     graph + routing + isochrone
dashboard/       Streamlit app
notebooks/       exploration เท่านั้น
```

## กติกาการทำงาน
- Python 3.11, จัดการ package ด้วย `requirements.txt`
- เทรน YOLO และ inference ภาพทั้งหมดทำบน Google Colab GPU → เขียนเป็น notebook ใน `notebooks/colab/`
- ทุกสคริปต์ต้องรันซ้ำได้ (idempotent) และอ่าน path จาก `config.yaml` (ผ่าน `src/config.py`)
- เก็บ cache ผลการเรียก API ไว้ใน `data/raw/` ไม่เรียกซ้ำถ้ามีแล้ว
- ห้ามอ่านหรือเก็บป้ายทะเบียนรถ
- ทำทีละขั้น และสรุปสั้น ๆ ว่าเปลี่ยนอะไรหลังทำเสร็จแต่ละขั้น
- Deadline: ส่ง อา 6 ธ.ค. 2026, อัดคลิป ส 5 ธ.ค.

## สถานะ / การตัดสินใจสำคัญ (ดูละเอียดใน `reports/progress.md`)
- รันด้วย `.venv` (Python 3.11 จาก `uv`) แบบ `python -m src.<module>` จาก root; ทั้ง pipeline: `python -m src.pipeline.flow`
- ผล detection ปัจจุบันเป็น **baseline YOLO11s COCO** (`data/interim/detections_baseline_coco.parquet`) — downstream จะสลับไปใช้ `data/interim/detections.parquet` (fine-tuned จาก Colab) อัตโนมัติเมื่อไฟล์มี
- baseline ตรวจจับกลางคืนแย่ → ผล 18–20 น. ยังเชื่อไม่ได้
- target ของ LightGBM = congestion index (PCU / P95 ของกล้องนั้น) เพราะกล้องแต่ละตัว zoom/มุมไม่เท่ากัน
- สถานีดับเพลิงใช้ข้อมูลทางการของ BMA (48 สถานี) ไม่ใช่ OSM (29)
- **feed ค้าง**: เซิร์ฟเวอร์ BMA บางครั้งส่งภาพเก่าซ้ำใต้ timestamp ใหม่ (pixel เหมือนเดิม แต่ md5 ต่าง) 585 เฟรม (#150 20%) → `src/pipeline/detect_stale.py` → `data/interim/stale_frames.parquet`; ใช้กรองแล้วใน violations แต่ **ยังไม่ได้รวมเข้า `build_inventory`**
- งานตรวจการทำผิดกฎจราจร/คนเดินบนถนน: ผู้ใช้ให้ดู **เฉพาะกล้อง 11–186** → `src/analysis/violations.py`, ผลใน `reports/violations_cam11-186*.{csv,md}`
- โซนบนถนนที่ mark ด้วยมือ: `annotations/road_zones.json` (ทางม้าลาย/กรอบเหลือง), `annotations/camera_features_11-186.csv` (แยก/ทางม้าลาย/ขาวแดง)
- ภาพที่มีคน (contact sheets) อยู่ใน `data/interim/` เท่านั้น — ห้าม commit/เผยแพร่
