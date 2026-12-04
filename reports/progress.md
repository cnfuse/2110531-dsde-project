# Progress Report — Bangkok CCTV → Fire Truck Routing

อัปเดตต่อท้ายหลังจบแต่ละขั้น (ใหม่สุดอยู่ล่างสุด)

---

## ขั้น 0 — Environment (29 พ.ย. 2026)
- สร้าง `.venv` ด้วย `uv venv --python 3.11` (Python 3.11.16) + `uv pip install -r requirements.txt`
- `brew install libomp` (LightGBM บน macOS ต้องใช้)
- เวอร์ชันหลัก: osmnx 2.1.2, lightgbm 4.7.0, ultralytics 8.4.220, prefect 3.9.5, streamlit 1.67.0, torch 2.15.0 (MPS ใช้ได้บน M2)
- วิธีใช้: `source .venv/bin/activate` แล้วรันสคริปต์แบบ `python -m src.<module>` จาก root

## ขั้น 1 — ดาวน์โหลด + แตกภาพ
- `gdown --folder` → `data/raw/download/` (`cctv_images.zip` 1.59 GB, `cctv_info.csv`)
- `python -m src.pipeline.extract_images` → `data/raw/images/<camera_id>/` 61,319 ภาพ ตรงกับ `image_count` ใน CSV ทุกกล้อง

## ขั้น 2 — Inventory + Cleaning
สคริปต์: `python -m src.pipeline.build_inventory` (~1 นาที)

| Output | เนื้อหา |
|---|---|
| `data/processed/cameras.parquet` | 100 กล้อง: id, ชื่อจุด TH/EN, lat/lon (ตัด ip_address ทิ้ง) |
| `data/interim/image_inventory.parquet` | ทุกไฟล์ + flag คุณภาพ (is_jpeg, is_blank, is_frozen, brightness, contrast) |
| `data/processed/images_clean.parquet` | เฉพาะภาพใช้ได้ 60,815 ภาพ + date/hour/weekday/is_weekend/light |

ข้อค้นพบ:
- ภาพเสีย 504 ไฟล์ = PNG ขาวล้วน ทั้งหมดอยู่ช่วง **07:00–08:59** ทุกกล้องพร้อมกัน → ระบบ BMA ล่ม ไม่ใช่กล้องรายตัว (ชั่วโมงเร่งด่วนเช้ามีข้อมูลน้อยลงเล็กน้อย)
- ไม่มีกล้องค้างภาพเดิม (md5 ซ้ำติดกัน = 0)
- ช่วงข้อมูล อ. 25 – จ. 31 ส.ค. 2026 → weekend = ส. 29, อา. 30 (2 วัน)
- ความละเอียดไม่เท่ากัน: 352×288 (ส่วนใหญ่), 348×261 (608), 246×205 (33) → ต้อง resize ตอน YOLO (ultralytics letterbox ให้อยู่แล้ว)
- ภาพกลางคืน (หลัง 19:00) สว่างเฉลี่ย 96 vs กลางวัน 114 — ไม่มืดมาก (ไฟถนน) น่าจะตรวจจับได้

## ขั้น 3 — Web scraping / API (4 แหล่ง)
| แหล่ง | สคริปต์ | Cache (`data/raw/api_cache/`) | Output |
|---|---|---|---|
| OSM (OSMnx/Overpass) | `src/scraping/osm.py` | `osm/bangkok_drive.graphml` (159,766 nodes / 343,000 edges, มี speed_kph + travel_time), `osm/fire_stations.geojson` (29), `osm/districts.geojson` (50 เขต) | — |
| BMA Open Data (CKAN) | `src/scraping/bma_opendata.py` | `bma_opendata/fire_station.csv` (**48 สถานีทางการ** + lat/lon), `fire_monthly.csv` (สถิติไฟไหม้รายเดือน 2555–2557) | — |
| Open-Meteo archive | `src/scraping/weather.py` | `open_meteo/*.json` (grid 3×3 ครอบพื้นที่กล้อง) | `data/processed/weather_hourly.parquet` |
| Google News RSS (ข่าวไฟไหม้จริง) | `src/scraping/fire_news.py` | `fire_news/rss_<week>.xml` (48 สัปดาห์ ม.ค.–พ.ย. 2569) | `data/interim/fire_news_all.parquet`, `data/processed/fire_events.parquet` |

ข้อค้นพบ / การตัดสินใจ:
- **ใช้สถานีดับเพลิงจาก BMA (48) เป็นหลัก** — OSM มีแค่ 29 แห่งและ tag ไม่ครบ ใช้ OSM ไว้ cross-check
- ฝนช่วง 25–31 ส.ค.: ตกทุกวัน, หนักสุด 13.9 มม./ชม. (27 ส.ค.) → ใช้เป็น feature/วิเคราะห์ฝน vs รถติดได้
- ข่าวไฟไหม้: 374 หัวข่าว → ระบุเขตได้ 146 → **88 เหตุการณ์** (เขต × วัน) ม.ค.–พ.ย. 2569; geocode ระดับ centroid ของเขต
  - ข้อจำกัด: ชื่อ "ลาดพร้าว" ตรงทั้งเขตและชื่อถนน (ถนนลาดพร้าวผ่านหลายเขต) → เขตลาดพร้าวนับเกินจริง
- Google News rate limit (429) → เพิ่ม backoff + หน่วง 4 วิ/คำขอ, cache ทุกสัปดาห์จึงรันต่อได้
- OSM `admin_level=6` คืนอำเภอจังหวัดข้างเคียงมาด้วย (337) → กรองเฉพาะชื่อขึ้นต้น "เขต" = 50 เขต ✔

## ขั้น 4 — Vision (YOLO)
**Label set** — `python -m src.vision.prepare_label_set` → `data/interim/label_set/` (รูปแบบ ultralytics + `data.yaml`, `manifest.csv`)
- 800 ภาพ = 8/กล้อง (กลางวัน 5, รุ่งเช้า/โพล้เพล้ 1, กลางคืน 2) กระจายคนละวัน
- **split ตามกล้อง**: train 70 กล้อง (560 ภาพ) / val 15 (120) / test 15 (120) → ไม่มีกล้องรั่วข้าม split
- pre-annotate ด้วย YOLO11x (COCO) → เฉลี่ย 6.7 กล่อง/ภาพ: car 3,954 · truck 794 · motorcycle 499 · bus 149
- ⚠️ **label เป็นร่าง ต้องตรวจแก้ด้วยมือก่อนเทรน** (Label Studio / Roboflow / CVAT) จุดที่เห็นจากการสุ่มดู:
  - กระบะถูกนับเป็น `truck` (นิยาม COCO) → ต้องกำหนดกติกา แนะนำ: กระบะ = car, truck = รถบรรทุก 6 ล้อขึ้นไป
  - มอเตอร์ไซค์ไกล ๆ หลุด หรือถูกนับเป็น car
  - รถจอดริมทางก็ถูกนับ (ยอมรับได้ — ยังกินพื้นที่ถนน)

**Colab notebooks** (เรียกโค้ดเดียวกับ `src/vision/` ไม่ copy logic)
- `notebooks/colab/01_train_yolo.ipynb` — fine-tune YOLO11s 100 epochs, aug แสง (hsv_v 0.5), ประเมิน mAP บน **กล้อง test**
- `notebooks/colab/02_inference_all.ipynb` — รัน `best.pt` ทั้ง 60,815 ภาพ → `detections.parquet` (resume ได้, checkpoint ทุก 2,000)
- สิ่งที่ต้องอัปขึ้น Drive `MyDrive/bkk-fire-routing/`: `code.zip`, `label_set.zip`, `cctv_images.zip`, `images_clean.parquet`

**Output ต่อภาพ** (`src/vision/infer.py`): n_car, n_motorcycle, n_bus, n_truck, n_total, **pcu** (car 1, moto 0.5, bus/truck 2), **occupancy** (พื้นที่กล่องรวม / พื้นที่ภาพ), mean_conf — ไม่เก็บ crop / ไม่อ่านป้ายทะเบียน

**Baseline (ระหว่างรอ fine-tune)**: รัน YOLO11s COCO pretrained บนเครื่อง (M2/MPS) → `data/interim/detections_baseline_coco.parquet`
- ใช้ 2 อย่าง: (1) ให้ขั้น analysis/LightGBM/routing/dashboard ต่อสายได้เลย (2) เป็นตัวเทียบ before/after fine-tune ในรายงาน
- **ไม่ใช่โมเดลส่งงาน** — เมื่อได้ `detections.parquet` จาก Colab ให้ชี้ downstream ไปไฟล์นั้น
- ปัญหาที่เจอ: ส่ง path ให้ ultralytics ช้ามาก (~280 ms/ภาพ) → โหลดภาพเองด้วย cv2 ก่อน เหลือ ~47 ms/ภาพ; batch 64 ทำ MPS OOM → ใช้ 16

## ขั้น 5 — Road graph features + Router
`python -m src.routing.graph` (~8 นาที — ส่วนใหญ่คือ betweenness)
- `edges.parquet` 343,000 edges: highway, lanes (เติมค่าหายด้วย median ตามประเภทถนน + flag), speed_kph, travel_time,
  **betweenness** (approx, k=300 sources, ถ่วงด้วย travel_time), dist_center_km, district
- `nodes.parquet` 159,766 nodes
- `camera_edges.parquet`: snap กล้อง → ถนนสายหลักที่ใกล้สุด — **ครบ 100/100 ภายใน 22 ม.** (median 2.6 ม.)
  ถนนของกล้อง: primary 45, secondary 43, tertiary 11, trunk 1
- ⚠️ 86% ของ edge เป็น residential แต่ไม่มีกล้องบนถนนประเภทนี้เลย → ตั้งสมมติฐานชัด ๆ ใน config:
  `unobserved_ci_scale: 0.5` (ถนนประเภทที่ไม่มีกล้อง ใช้ CI ที่ทำนาย × 0.5) + flag `ci_extrapolated`

Router (`src/routing/router.py`) ใช้ `scipy.sparse.csgraph.dijkstra` (C) แทน networkx:
- edge time = `t0 × (1 + 0.15 × (CI × 1.5)^4)` (BPR; CI=1 → ×1.76)
- **เลือกสถานี**: Dijkstra ครั้งเดียวบนกราฟกลับทิศจากจุดเกิดเหตุ → ได้ ETA ของทั้ง 48 สถานีพร้อมกัน + path
- **coverage**: multi-source Dijkstra จาก 48 สถานี (`min_only=True`) → ETA สถานีที่ใกล้ที่สุดของทุก node
- ความเร็ว: โหลด 1.5 วิ · route 0.17 วิ · coverage ทั้งเมือง 0.16 วิ/scenario → ใช้ใน dashboard แบบ interactive ได้
- ทดสอบ (ถนนโล่ง): ราชประสงค์ → สถานีพญาไท 3.1 กม. 3.3 นาที · node ไปไม่ถึง 0.3% (ชิ้นถนนที่ขาดจากกราฟหลัก)

## โค้ดที่เขียนเสร็จแล้ว รอข้อมูล detection ครบ
- `src/analysis/camera_hourly.py` — รวมเป็นกล้อง × วัน × ชั่วโมง, **congestion index (CI) = PCU / P95 ของกล้องนั้น**
  (แก้ปัญหากล้องแต่ละตัว zoom/มุมต่างกัน → เทียบกันได้), join ฝนจาก grid ที่ใกล้สุด, ตัดชั่วโมง 21 (มีภาพเดียว/วัน)
- `src/analysis/patterns.py` — กราฟ 5 รูป + `reports/analysis_summary.json` (profile, KMeans cluster กล้อง, ผลของฝนแบบ paired, vehicle mix)
- `src/analysis/density_model.py` — LightGBM + GroupKFold(5) ตามกล้อง เทียบกับ baseline 3 แบบ → ทำนาย CI ทุก edge × 15 ชม. × วันธรรมดา/หยุด
- `src/routing/coverage.py` — % ความยาวถนนที่ถึงใน 5/8/10/15 นาที ต่อ scenario และต่อเขต
- `src/pipeline/flow.py` — Prefect flow ครบทุกขั้น (`python -m src.pipeline.flow`)
- `dashboard/app.py` — Streamlit 5 แท็บ: ภาพรวม · แนะนำเส้นทาง (คลิกแผนที่/เลือกข่าวไฟไหม้) · coverage 10 นาทีรายเขต · เหตุไฟไหม้จริง · โมเดล
- `README.md`

## ขั้น 6 — Analysis (ผลจาก baseline COCO — ตัวเลขจะเปลี่ยนเมื่อได้โมเดล fine-tune)
`python -m src.analysis.camera_hourly && python -m src.analysis.patterns` → `reports/figures/01–05`, `reports/analysis_summary.json`
- 10,305 กล้อง-ชั่วโมง (100 กล้อง × 7 วัน × 06–20 น.)
- **วันธรรมดา**: ติดตั้งแต่ 07:00 แล้วทรงตัวทั้งวัน, พีค **17:00** (CI 0.77) · **เสาร์–อาทิตย์**: ค่อย ๆ ขึ้นจนพีค **12:00** (0.68), เช้าโล่งกว่ามาก (06:00 CI 0.27 vs 0.53)
- **KMeans 3 กลุ่ม** (profile วันธรรมดา): flat all-day 52 กล้อง · evening-peak + กลางวันคึก 29 · evening-peak + กลางวันเงียบ 19
- **ฝน** (paired: กล้องเดียวกัน ชั่วโมงเดียวกัน ฝน vs ไม่ฝน, 1,153 คู่): CI ต่ำลงเล็กน้อย −0.016 (Wilcoxon p<0.001)
  → ไม่ได้แปลว่าฝนทำให้รถน้อยลง น่าจะเป็นเพราะ detector พลาดมากขึ้นตอนฝน/แสงสะท้อน (ต้องดูซ้ำหลัง fine-tune)
- สัดส่วนรถ: car 73.5% · truck 13.8% · motorcycle 7.6% · bus 5.1% — **มอเตอร์ไซค์ต่ำเกินจริงมาก** (baseline พลาด)
- กล้องที่รถเยอะสุด (PCU/ภาพ): #277 อนุสาวรีย์ชัยฯ 18.3 · #11 ราชวิถี 17.9 · #112 เทียมร่วมมิตร 17.5

⚠️ **ข้อจำกัดสำคัญของ baseline** (ตรวจด้วยตาแล้ว — เทียบภาพ 17:30 vs 19:30):
1. **กลางคืนตรวจจับตก**: CI ร่วงจาก 0.77 (17:00) → 0.31 (19:00) ส่วนใหญ่เป็น artifact ไม่ใช่รถหายจริง
   (กล้อง #277 19:30 มีกลุ่มไฟหน้ารถหนาแน่นแต่ตรวจได้แค่ 7 คัน เทียบ 15 ตอน 17:30) → **ผล 18–20 น. ยังเชื่อไม่ได้**
2. **False positive คงที่**: ป้ายเหลือง/อาคาร → truck, ไฟจราจร → motorcycle (เห็นในกล้อง #277, #11) — นับเพิ่มทุกภาพ
→ ทั้งสองข้อคือเหตุผลหลักที่ต้อง fine-tune (label set มีภาพกลางคืน 200 ภาพ) — ตอนรีวิว label ให้ลบกล่องพวกนี้ทิ้ง

## ขั้น 7 — LightGBM (ประมาณ CI ถนนที่ไม่มีกล้อง)
`python -m src.analysis.density_model` → `models/lgbm_ci.txt`, `data/processed/edge_ci.parquet`, `reports/lgbm_cv.csv`, `lgbm_importance.csv`

GroupKFold 5 fold **ตามกล้อง** (ทุกคะแนนมาจากกล้องที่โมเดลไม่เคยเห็น):

| โมเดล | MAE | R² |
|---|---|---|
| **LightGBM** (regularize แรง) | **0.177** ± 0.016 | **0.334** ± 0.097 |
| baseline: mean ตาม hour × weekend × highway | 0.179 | 0.330 |
| baseline: mean ตาม hour | 0.189 | 0.265 |
| baseline: ค่าเฉลี่ยรวม | 0.228 | −0.007 |

Ablation (`reports/lgbm_ablation.txt`): เฉพาะ feature เวลา R² 0.339 ≈ ใส่ feature ถนนครบ 0.334
- **ข้อค้นพบที่ต้องรายงานตรง ๆ**: feature ถนน (lanes, betweenness, ประเภทถนน) **แทบไม่ช่วย** ทำนายกล้องใหม่
  เหตุผล: CI ถูก normalize ต่อกล้อง → ตัดความต่าง "ระดับ" ระหว่างถนนทิ้งไปแล้ว เหลือแค่ "รูปทรง" ตามเวลาซึ่งคล้ายกันทุกถนน
  และมีแค่ 100 กล้อง (ใน config แรก feature `length` ได้ importance สูงอันดับ 2 = กำลังจำว่าเป็นกล้องไหน → เปลี่ยนเป็น regularize แรง: num_leaves 7, min_child_samples 200)
- ทางปรับ (ถ้ามีเวลา): ทำนาย cluster ของ profile แทน CI, หรือหา target ที่เทียบกันได้ข้ามกล้อง (เช่น นับรถเฉพาะใน ROI ช่องจราจร)

## ขั้น 8 — Routing, coverage, insights
`python -m src.routing.coverage` (10 วิ, 31 scenarios) · `python -m src.analysis.insights` · `python -m src.routing.new_stations`

**Coverage 10 นาที** (% ความยาวถนนใน กทม. ที่สถานีใดสถานีหนึ่งไปถึงใน 10 นาที):
- ถนนโล่ง **84.9%** → วันธรรมดาแย่สุด **16:00–17:00 = 72.9%** (−12 pt) · เสาร์–อาทิตย์แย่สุด 12:00 = 78.9%
- ETA มัธยฐานทั้งเมือง 5.8 → 7.0 นาที
- เขตที่แย่สุดตอน 17:00 วันธรรมดา: **คลองสามวา 24%** · หนองจอก 36% · ตลิ่งชัน 36% · สะพานสูง 39% · บึงกุ่ม 44%

**Replay เหตุไฟไหม้จริง 88 เหตุ** (จากข่าว) ทุกชั่วโมง:
- ETA มัธยฐาน 5.0 นาที (ถนนโล่ง) → 5.7 นาที (17:00) · เหตุที่ไปไม่ทัน 10 นาที 23% → **33%**
- ความล่าช้าสูงสุดจากรถติด +2.6 นาที
- **สถานีที่ดีที่สุดเปลี่ยนเพราะรถติดแค่ 1.7% ของกรณี** → ในทางปฏิบัติ "ส่งจากสถานีใกล้สุด" ยังถูกเกือบเสมอ
  สิ่งที่รถติดเปลี่ยนจริงคือ **เส้นทาง** และ **เวลาไปถึง** (ซึ่งตัดสินว่าทัน 10 นาทีหรือไม่)

**ควรตั้งสถานีใหม่ที่ไหน** (greedy maximal coverage, วันธรรมดา 17:00, ผู้สมัคร 1,500 จุดบนถนนสายหลัก):
1. บึงกุ่ม (13.815, 100.652) +912 กม. ถนน
2. คลองสามวา (13.862, 100.723) +727 กม.
3. มีนบุรี (13.812, 100.783) +640 กม.
→ coverage 72.9% → **80.0%** ด้วย 3 สถานี — ทั้งหมดอยู่ฝั่งตะวันออก (เขตชานเมืองที่โตเร็ว สถานีห่าง)

ข้อจำกัด routing: ความเร็วถนนโล่งมาจาก OSMnx (เติมตามประเภทถนน) ซึ่งมองโลกในแง่ดี → ETA สัมบูรณ์ต่ำกว่าจริง
แต่การเปรียบเทียบระหว่างชั่วโมง/เขตยังใช้ได้; รถดับเพลิงไม่ได้รับสิทธิ์เบี่ยงหลบรถติดในโมเดล (สมมติฐานอนุรักษ์นิยม)

## ขั้น 9 — Pipeline + Dashboard
- `python -m src.pipeline.flow` — **รันจบ end-to-end ใน 2 นาที 23 วินาที** ทุก task `Completed` (มี cache) + เพิ่ม task new_stations, insights
- `streamlit run dashboard/app.py` — ทดสอบด้วย `streamlit.testing.AppTest`: ไม่มี exception, เปลี่ยนชั่วโมง/วัน/เลือกเหตุจากข่าวแล้วค่าอัปเดต
  - แท็บ: ภาพรวม (แผนที่ CI กล้อง) · แนะนำเส้นทาง (คลิกแผนที่ → สถานีเรียงตาม ETA, เส้นทางรถติด vs ถนนโล่ง, ETA ตลอดวัน)
    · ความครอบคลุม 10 นาที (choropleth รายเขต + สถานีใหม่ที่เสนอ) · เหตุไฟไหม้จริง · โมเดล
  - ยังไม่ได้เปิดดูใน browser จริง (เช็คแค่ว่ารันผ่าน) → ควรเปิดดู layout ก่อนอัดคลิป

---

## 📋 สิ่งที่ต้องทำต่อ (เรียงตามความสำคัญ)
1. **รีวิว label 800 ภาพ** (`data/interim/label_set/`) ใน Label Studio/Roboflow — กติกา: กระบะ = car, ลบ false positive (ป้าย/ไฟจราจร), เพิ่มมอเตอร์ไซค์/รถกลางคืนที่หลุด — *นี่คือคอขวดของงานทั้งหมด*
2. อัปขึ้น Drive แล้วรัน `notebooks/colab/01_train_yolo.ipynb` → `02_inference_all.ipynb` → วาง `detections.parquet` ใน `data/interim/`
3. `python -m src.pipeline.flow --skip-vision` → ทุกตัวเลข/กราฟ/dashboard อัปเดตเอง; เทียบ baseline vs fine-tuned (กลางคืน, มอเตอร์ไซค์, ผลของฝน)
4. เปิด dashboard ดูใน browser, เตรียม storyline คลิป (ส 5 ธ.ค.)
5. git commit (ยังไม่ได้ commit อะไรเลย — รอคุณสั่ง)

## ขั้น 10 — คนเดินบนถนน + การทำผิดกฎจราจร (กล้อง 11–186 ตามที่ขอ)
โค้ด: `src/vision/detect_boxes.py` (เก็บกล่องทุกคลาสรวม person) · `src/analysis/crosswalks.py` (ภาพพื้นหลังถนนว่าง)
· `annotations/road_zones.json` (ทางม้าลาย 8 กล้อง + กรอบเหลือง 2 กล้อง ที่ mark ด้วยมือ) · `src/analysis/violations.py` · `src/analysis/violations_report.py`

- road mask ต่อกล้องเรียนจากข้อมูล (จุดที่ล้อรถแตะพื้นตลอด 7 วัน) → "กลางถนน" = ลึกจากขอบ ≥ 3 ช่อง grid
- ตรวจจับทางม้าลายอัตโนมัติ (stripe detection) recall ต่ำ/false positive เยอะ → เปลี่ยนเป็น mark ด้วยมือบน background
- **พบปัญหาข้อมูลใหม่: feed ค้าง** — เซิร์ฟเวอร์ BMA ส่งภาพเก่าซ้ำใต้ timestamp ใหม่ (pixel เหมือนเดิม 100% แต่ md5 ต่าง)
  585 เฟรม (0.96%) · หนักสุด #150 20%, #938 16%, #206 16%, #939 16%, #395 12% → `src/pipeline/detect_stale.py`
  (TODO: รวมเข้า `build_inventory` ให้ตัดออกจาก images_clean ทั้ง pipeline)

ผล (ผู้ต้องสงสัยให้คนตรวจ): `reports/violations_cam11-186.csv` / `.md` · ที่ตรวจด้วยตาแล้ว 44 ภาพ: `reports/violations_cam11-186_verified.csv`
| ประเภท | ภาพ | กล้อง | ความแม่นยำโดยประมาณ (ดูด้วยตา) |
|---|---|---|---|
| คนเดิน/ยืนบนผิวจราจร | 691 | 32 | ~75–80% (ผิด: คนขี่มอไซค์มองจากหลัง, จุดเล็กไกลกล้อง) |
| รถทับทางม้าลาย (ในแถวรถ) | 457 | 6 | #11 ช่วงรถติดชัดเจน; ภาพรถคันเดียวตัดสินไม่ได้ |
| หยุดในกรอบเหลือง | 71 | 2 | #150 ชัดเจน (แถวรถค้างในกรอบช่วงเช้า/เย็น) |
| จอดนิ่งบนผิวจราจร ≥ 20 นาที | 108 | 19 | ปนกัน — #70 #136 #139 ชัด, #112 อาจเป็นที่จอดถูกกฎหมาย |

## ขั้น 11 — ลักษณะถนนรายกล้อง (แยก / ทางม้าลาย / ขาวแดง) กล้อง 11–186
- ตาราง: `reports/camera_features_11-186.md` · ข้อมูล: `annotations/camera_features_11-186.csv` (ดูด้วยตาจากภาพพื้นหลัง)
- แยก 9 (+3 บางส่วน) · ทางม้าลาย 10 · ขอบทางขาวแดง 13 · ครบทั้ง 3 อย่าง: **#88, #150**
- ผลต่อรายการ "จอดนิ่ง" (ขั้น 10): มีแค่ #150 ที่มีขาวแดงในภาพ — #70 #136 #139 #177 ไม่มีขาวแดง จึงยังยืนยันไม่ได้ว่าเป็นที่ห้ามจอด
- TODO (ถ้าต้องการ): วาด polygon ขอบขาวแดง 13 กล้อง → หา "จอดทับขาวแดง"; วาดทางม้าลาย #32, #126 เพิ่ม
- งานตรวจจับกล่องทุกคลาส (`boxes_yolo11s.parquet`) หยุดไว้ที่กล้อง ≤ 186 (22,000/60,815 ภาพ) — สั่งต่อได้ resume จากจุดเดิม

## ขั้น 9 — Topic exploration (คืน 29→30 พ.ย.)
ลองแหล่งข้อมูล/หัวข้อใหม่ 18 การทดลองด้วยสคริปต์ใน `src/explore/` — รายละเอียด + ranking อยู่ใน **`reports/topic_exploration.md`**
- ข้อสรุป: ไม่เปลี่ยนหัวข้อ แต่เสริมด้วย (1) calibrate ETA กับเวลาเข้าถึงเหตุจริงของ กทม. + coverage ถ่วงประชากร
  (2) external validation ของ YOLO (BMA traffic survey, OSM bus routes, OTP) (3) live CCTV/กลางคืน + Longdo (4) เหตุไฟไหม้ทางการ (5) รถพยาบาล
- ⚠️ ตัวเลข coverage ในขั้น 8 ยังไม่ calibrate (ETA เร็วกว่า OSRM ~24%) → หลัง calibrate coverage ตามประชากรตอน 17:00 = 53% (ไม่ใช่ 73%)

## ขั้น 12 — Fine-tune YOLO บน Kaggle DSDE (2110531-dsde-2026-1.zip) + นับ 4 ประเภท (3 ธ.ค.)
เป้าหมาย: นับ **รถบัส / รถยนต์ (เก๋ง+กระบะ+สองแถว) / มอเตอร์ไซค์ / คนเดินถนน (ไม่นับคนบนมอไซค์)** ในกล้อง 31 ตัว
(`dsde.target_cameras` ใน config) — ไม่วาด label เพิ่ม

**เครื่อง**: เปลี่ยนมารันบน Windows laptop RTX 3060 6 GB (ไม่ใช่ Colab) → `.venv` Python 3.12 + torch 2.6 cu124, ultralytics 8.4.225
- `workers=4 + cache="ram"` ค้าง (RAM ว่างแค่ ~2 GB) → ใช้ `workers=2, cache=False` (~31 วิ/epoch สำหรับ yolo11s@640)

**ข้อมูล** `python -m src.vision.prepare_dsde` → `data/interim/dsde_yolo/`
- zip ไม่มีชื่อคลาส → ระบุจาก crop sheet: 0 เก๋ง · 1 มอเตอร์ไซค์ · 2 บัส · 3 รถบรรทุก · 4 ตุ๊กตุ๊ก · 5 รถตู้ · 6 กระบะ · 7 สองแถว
- **ไม่มีคลาสคน** ใน label ของ Kaggle
- รวมคลาส (`dsde.class_map`): car = 0,5,6,7 (รถตู้รวมเป็น car — เปลี่ยนได้ใน config) · motorcycle = 1 · bus = 2 · ตัด 3,4 ทิ้ง (เป็น background)
- เฉพาะ train split (test ของ Kaggle ไม่มี label), 15 กล้อง → **val แยกตามกล้อง** 1437/182/1427
  train 2,385 ภาพ (car 16,103 · moto 5,602 · bus 381) / val 606 ภาพ (car 2,627 · moto 961 · bus 101)
- กล้องเป้าหมาย 31 ตัวไม่ซ้ำกับกล้องใน Kaggle เลย → val แยกกล้องจึงเป็นตัวแทนที่ใช้ได้

**Hyper-parameter search** `python -m src.vision.tune_dsde` (resume ได้, ผล `models/dsde_tune/results.csv`)
- S1 สถาปัตยกรรม × ขนาดภาพ (s640, s960, m640 [+m960 ถ้าทั้ง m และ 960 ชนะ]) 30 epochs
- S2 ปรับทีละตัวบน proxy yolo11s: SGD/AdamW lr, แสง (hsv), scale 0.9, mixup, copy-paste
- S3 รวมตัวที่ชนะ · S4 รันยาวด้วยสถาปัตยกรรมที่ดีสุด (จำกัด 4 ชม.)
- เกณฑ์เลือก = val mAP50-95; รายงาน count MAE ต่อภาพต่อคลาสที่ conf ที่ดีที่สุดด้วย
- หลังทุกรัน `models/dsde_best.pt` + `dsde_best.json` (imgsz, count_conf) = ตัวดีที่สุดจนถึงตอนนั้น

**คนเดินถนน**: ใช้ COCO yolo11x `person` แล้วตัด "คนขี่" = กล่องคนที่ ≥30% อยู่ในกล่องมอเตอร์ไซค์ (ยืดขึ้นด้านบน 0.8 เท่าความสูง)
โดยใช้มอเตอร์ไซค์จากทั้งโมเดล fine-tune และ COCO

**นับ** `python -m src.pipeline.extract_images --dsde-targets` (19,036 ภาพ) → `python -m src.vision.count_targets`
→ `data/processed/counts_target_cams.parquet`

### ผล hyper-parameter search (จบ 4 ธ.ค. 03:10) — ตารางเต็ม `reports/dsde_tuning_results.{md,csv}`
| run | mAP50-95 | mAP50 | count MAE/ภาพ (car/moto/bus) |
|---|---|---|---|
| **s640 + SGD lr0.01 cos** ← เลือก | **0.562** | **0.836** | 0.83 / 0.47 / 0.06 |
| s4 final m640 + SGD, 100 ep | 0.558 | 0.815 | 0.87 / 0.45 / 0.07 |
| m640 | 0.557 | 0.832 | 0.85 / 0.44 / 0.07 |
| s640 combo (SGD+scale0.9+light) | 0.556 | 0.823 | 0.87 / 0.46 / 0.07 |
| s640 baseline (AdamW auto) | 0.550 | 0.823 | 0.82 / 0.45 / 0.07 |
| m960 (85 นาที) | 0.550 | 0.820 | 0.82 / 0.44 / 0.09 |

- SGD lr 0.01 + cosine ช่วยมากสุด (+0.013); scale/แสง ชนะ baseline เล็กน้อยแต่ **รวมกันแย่ลง** → final ใช้ SGD อย่างเดียว
- ขยายโมเดล (m) / ภาพ (960) / รันยาว 100 epoch ไม่ช่วย — ภาพ 352×288 + 3 คลาสน่าจะเป็นเพดาน
- copy_paste ไม่มีผล (ผลเท่า baseline เป๊ะ) เพราะต้องใช้ mask แต่ข้อมูลมีแค่กล่อง
- count error ทุกรัน 0.44–0.47 คัน/คลาส/ภาพ → ในเชิง "นับ" ทุกตัวใกล้เคียงกัน
- โมเดลที่ใช้: `models/dsde_best.pt` (yolo11s, imgsz 640, count conf 0.40) — ไม่ commit (.pt อยู่ใน .gitignore)
- ระหว่างทาง process ถูก Claude Code ปิด 2 ครั้งเพราะ RAM เครื่องต่ำ → ผู้ใช้รันต่อเองจาก terminal (resume ได้เพราะข้ามรันที่เสร็จแล้ว)

### นับ 31 กล้อง (4 ธ.ค.) — `reports/counts_target_cams.{md,_hourly.csv}`
- `python -m src.vision.count_targets` → `data/processed/counts_target_cams.parquet` (19,036 ภาพ, ใช้ได้ 18,879, ข้ามภาพขาว/ออฟไลน์ 157)
- ⚠️ yolo11x FP32 บน 3060 ช้ามาก (~230 ms/ภาพ) → ใช้ `half=True` (FP16) เหลือ ~18 ms/ภาพ — ทั้ง 31 กล้องใช้ ~12 นาที
- รวม: car 134,327 · motorcycle 39,919 · bus 3,613 · pedestrian 4,662 (เฉลี่ยต่อภาพ 7.1 / 2.1 / 0.19 / 0.25)
- รถยนต์พีค 17 น. (9.2 คัน/ภาพ), มอเตอร์ไซค์พีคเช้า 08 น. (2.9) และเย็น 17 น.; คนเดินพีค 16–17 น.
- ยังไม่ได้กรองเฟรม "feed ค้าง" (`detect_stale.py` ยังไม่ได้รันบนเครื่องนี้) — กล้อง #150 อาจนับซ้ำเฟรมเดิม
- คนเดิน: นับรวมคนบนทางเท้า; อาจมี false positive จากป้าย/เสา และคนยืนข้างมอเตอร์ไซค์จอดอาจถูกตัดเป็น "คนขี่"

### ขั้น 13 — คนบนถนน (นอกทางม้าลาย) + รถคร่อมเลน รายภาพ (4 ธ.ค.)
`python -m src.vision.count_targets` (ตอนนี้เก็บพิกัดกล่องด้วย → `data/interim/boxes_dsde/<cam>.parquet`)
→ `python -m src.analysis.road_flags` → **`data/processed/counts_by_camera/<camera_id>.csv`** (31 ไฟล์, 1 แถว/ภาพ)
คอลัมน์: camera_id, file, valid, timestamp, n_car, n_motorcycle, n_bus, n_pedestrian, n_rider, ped_on_road, lane_crossing, lane_crossing_moto
- zones: merge LabelMe จาก annotations_k (2 โฟลเดอร์) เข้า `annotations/labelme/` (เก็บ road เดิม + เพิ่มเลน/ทางเท้า), คัดเหลือเฉพาะ 31 กล้อง (277 ยังไม่มีไฟล์) แล้ว `labelme_to_zones`
- **ped_on_road**: จุดเท้าคน (กลางขอบล่างกล่อง) อยู่ใน road ∪ lane ∪ box_junction และไม่อยู่ใน crosswalk/sidewalk; conf ≥ 0.5 และไม่ชนขอบภาพ (คนที่ตกขอบ/conf ต่ำส่วนใหญ่คือคนขี่ที่หามอไซค์ไม่เจอ)
- **lane_crossing** (รถยนต์/บัส) และ **lane_crossing_moto**: จุดกลางขอบล่างกล่องอยู่ห่างเส้นแบ่งเลนไม่เกิน 10% ของความกว้างเลน ณ แถวนั้น
  และฝั่งตรงข้ามเป็นเลนอื่น; ข้ามรถที่สูง < 7% ของภาพ / เลนแคบ < ~20 px / ชนขอบภาพ; ช่องว่างระหว่างเลนที่วาดไว้ปิดด้วย nearest-lane map
  - ภาพห่างกัน ~10 นาที → เป็น "คร่อมเส้นในภาพนั้น" ไม่ใช่การติดตามการเปลี่ยนเลน; กล่อง 2D มุมเฉียงทำให้เป็น heuristic
  - รุ่นแรก ๆ ของกฎให้ค่า 50–88% (รถไกล ๆ/กล่องเฉียง) → ปรับจนตัวอย่างที่ flag ส่วนใหญ่คร่อมเส้นจริง
- ว่าง (NA) = ไม่มีโซน: ped_on_road ว่างเฉพาะ 277; lane_crossing ว่างที่ 123, 124, 179, 277 (มีแค่ road ไม่มีเลน)
- ⚠️ ปัญหา annotation: **136** เลนวาดทับทางเท้าฝั่งขวา (ped_on_road 17% สูงเกินจริง); **432** เลนไม่ตรงกับถนนจริง (lane_crossing 46% สูงเกินจริง)
- **อัปเดต (4 ธ.ค. เย็น)** ตามที่ผู้ใช้กำหนด: สนใจแค่ "รถคร่อม 2 เลนไหม" ไม่สนว่าเลนที่เท่าไร → ทุก polygon เลนนับเป็นเลนแยก (label lane_N ไม่มีผล; lane_1 ซ้ำใน 135 จึงไม่เป็นปัญหา)
  และ **ไม่ใช้ class `road` แล้ว** — ถนนสำหรับ ped_on_road = เลน (ปิดช่องว่าง) ∪ box_junction − crosswalk − sidewalk → 123, 124, 179, 277 ว่างทั้ง 2 คอลัมน์
- จุดตัดสินของรถ = กลางกล่อง แนวตั้งสูงจากขอบล่าง 25% ของกล่อง (กึ่งกลาง footprint) แทนขอบล่าง — กล้องมุมข้างอย่าง 432 ขอบล่างของกล่องตกเส้นทั้งที่อยู่ในเลน
- ผู้ใช้แก้โซน 136 (เลนทับทางเท้า) และ 432 (เลนไม่ตรงถนน) แล้ว: 136 ped_on_road 17% → 1%, 432 lane_crossing 46% → 19%
- ข้อจำกัดที่เหลือ: กลางคืน detector บางทีให้กล่อง "car" ครอบกลุ่มมอเตอร์ไซค์ → flag ผิด
