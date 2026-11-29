# Topic Exploration — หาหัวข้อ / แหล่งข้อมูลเพิ่ม (กลางคืน 29→30 พ.ย. 2026)

อ้างอิงเกณฑ์จาก slide (2110531 Grad project):
- Implementation 10%: **Completeness** (DE + DS + BI dashboard + insights + scraping ≥3 แหล่ง หรือ interactive 1 แหล่ง)
  และ **Interestingness** = effort (ข้อมูลเพิ่ม), execution, technical quality — "integrating multiple relevant data sources … may earn extra points"
- Submission 5%: คลิป 15 นาที (ข้อมูล, diagram component, demo) + slide PDF + source code

วิธีทำ: ทุกแหล่ง **ลองดึงจริง** ด้วยสคริปต์ใน `src/explore/` (cache ใน `data/raw/api_cache/explore/<source>/`)
แล้วทดสอบว่าข้อมูล **เชื่อมกับภาพ CCTV ได้จริงไหม** (ช่วงเวลาตรง 25–31 ส.ค. 2026? พิกัดใกล้กล้อง? สัมพันธ์กับจำนวนรถ?)

สรุปและ ranking อยู่ท้ายไฟล์ (อัปเดตเรื่อย ๆ)

---

## Log การทดลอง

### E1 — Traffy Fondue (เรื่องร้องเรียนประชาชน) ✅ ใช้ได้
- API สาธารณะ ไม่ต้องใช้ key: `publicapi.traffy.in.th/share/teamchadchart/search?start=&end=&limit=1000&offset=` (รวมทั้งระบบ 1.57 ล้านเรื่อง)
- สคริปต์: `python -m src.explore.traffy` → `data/interim/explore/traffy_week.parquet` (ดึง 2 นาที, cache รายวัน×หน้า)
- ช่วง 25–31 ส.ค.: **7,156 เรื่อง**, มีพิกัดทุกเรื่อง, **1,104 เรื่องอยู่ใน 500 ม. จากกล้อง** (94/100 กล้องมีอย่างน้อย 1 เรื่อง)
- ข้อจำกัด: field ประเภทปัญหา (`problem_type_abdul`) ว่างใน endpoint นี้ → จัดหมวดเองจากข้อความด้วย keyword
  (traffic 22%, road 21%, parking 10%, footpath 8%, flood 6% …) — ควรทำ text classifier ถ้าเลือกหัวข้อนี้
- ทดสอบการเชื่อม:
  - #เรื่อง traffic+parking ใกล้กล้อง vs PCU เฉลี่ยของกล้อง: Spearman **ρ = 0.20 (p = 0.044)** — สัมพันธ์อ่อน แต่มีนัยสำคัญ
  - #เรื่องทั้งหมด vs PCU: ρ = 0.14 (p = 0.16) — ไม่มีนัย
  - ฝนรายชั่วโมง vs เรื่องน้ำท่วมรายชั่วโมง (ไม่มี lag): ρ = 0.08 (p = 0.44) — ยังไม่เห็น (คนแจ้งช้ากว่าฝน → ต้องลอง lag)
- เวลาแจ้ง: พีค 08–11 น. และ 16–17 น. (ตรงกับชั่วโมงเร่งด่วน)

### E2 — OSM POI / land use รอบกล้อง ❌ ไม่ช่วย (negative result)
- Overpass (1 query, bbox ของกล้อง, cache `osm_poi/pois.json`): 22,563 จุด 12 กลุ่ม (shop, food, bus_stop, hotel, office, school, mall, rail_station …)
- feature = จำนวนในรัศมี 300/800 ม. + ระยะถึงจุดใกล้สุด → RandomForest 5-fold ตามกล้อง (n=100)
  - ทำนายระดับรถ (PCU เฉลี่ย): R² = −0.08 · รูปทรงเช้า-เย็น: R² = −0.05 · cluster profile: acc 0.47 < majority 0.52
- สรุป: กับกล้องแค่ 100 ตัว + count จาก baseline ที่ยัง noisy → land use **ไม่อธิบาย** traffic ได้ ไม่คุ้มทำเป็นหัวข้อ
  (ยืนยันผลเดิมของ LightGBM ว่า feature เชิงพื้นที่ไม่ช่วย) — ใช้เป็น "สิ่งที่ลองแล้วไม่เวิร์ก" ในคลิปได้
- ปัญหาที่เจอ: overpass-api.de ตอบ 406 ถ้า User-Agent เหมือน browser → ใช้ UA ชื่อโปรเจกต์ + retry เมื่อ 502

### E3 — BMA / data.go.th Open Data (CKAN) ✅ เจอชุดข้อมูลที่เกี่ยวมาก
สคริปต์: `python -m src.explore.ckan [package ...]` (ดาวน์โหลดทุก resource + สรุป shape)

| package | เนื้อหา | ช่วงเวลา | เชื่อมกับกล้อง |
|---|---|---|---|
| `traffic_volume2569` / `2568` | นับรถด้วยคนที่ทางแยก แยกประเภท (Car/Van/Bus/Minibus/Truck/3Cycle) × ช่วง 7-9 / 9-17 / 17-19 + lat/lon | ม.ค. 68 – ก.ค. 69 (ไม่มี ส.ค. 69) | 12 กล้องอยู่ใน 300 ม. (7 กล้อง < 30 ม.) |
| `otp_66_05` (สนข.) | speed / density / volume / v/c รายชั่วโมงจาก CCTV analytics 162 จุด | 5–11 ก.ย. 2565 | 24 จุดอยู่ใน 300 ม. |
| `frd_dds` | สถิติน้ำท่วมขังถนนสายหลัก (วันเวลาเริ่ม-หยุด, ความสูง, ช่องจราจรที่ท่วม) | 2564–2568 | ตามชื่อถนน |
| `flood_risk26` | จุดเสี่ยงน้ำท่วม 216 จุด (UTM) | 2568 | พิกัด |
| `bkk_accident_risk` | จุดเสี่ยงอุบัติเหตุ 2568 | 2568 | (xlsx) |
| `redlight` | จำนวนรถฝ่าไฟแดงรายเดือน 23 แยก (+ traffic volume) | 2568 | ชื่อแยก |
| `ced0065` | มอเตอร์ไซค์บนทางเท้าที่จับได้ด้วย AI CCTV รายจุด | 2568 | ชื่อจุด |
| `adaptive-signal` | 74 แยกที่ใช้ไฟจราจรแบบ adaptive + lat/lon | 2567 | พิกัด |
| `bma-cctv` | 238 กล้อง CCTV ของ กทม. + lat/lon | 2567 | พิกัด |
| `bts_bma_green`, `brt_bma_pass` | ผู้โดยสาร BTS/BRT รายเดือน | ถึง 2566 | ไม่ตรงช่วง |

### E4 — External ground truth ของจำนวนรถ (ใช้ E3) ✅ มีประโยชน์มากต่อ "technical quality"
สคริปต์: `python -m src.explore.ground_truth` → `data/interim/explore/ground_truth.json`
เทียบเฉพาะสิ่งที่ไม่ขึ้นกับ scale (ไม่ใช่สัปดาห์เดียวกัน): รูปทรงตามเวลา + สัดส่วนประเภทรถ
- **BMA survey (12 แยก)**:
  - ระดับรถ 9–17 น. ข้ามแยก: ρ = 0.11 — ไม่สัมพันธ์ (คาดไว้: BMA นับ flow ทุกขาของแยก, เรานับรถในเฟรมซึ่ง zoom ต่างกัน → จึงใช้ CI)
  - **สัดส่วนรถหนัก (bus+truck) ที่ baseline นับได้ 13–43% vs BMA 2–9%** ทุกแยก → หลักฐานเชิงตัวเลขว่า COCO นับกระบะ/รถตู้เป็น truck
    → ใช้เป็นเหตุผล fine-tune + กติกา label "กระบะ = car" ได้ดีมาก และหลัง fine-tune ควรเห็นตัวเลขนี้ลดลง
- **OTP hourly (24 คู่จุด-กล้อง)**: Pearson ของ profile รายชั่วโมง (06–18 น., วันทำงาน) ระหว่าง PCU ของเรา กับ
  volume ของ OTP: median **r = 0.31**, density r = 0.20, speed r = −0.18 (ทิศถูก: รถเยอะ → ช้า)
  บางคู่สูงมาก (ราชดำเนิน #569 r=0.73, วิภาวดี-สุทธิสาร #1112 r=0.80) แต่ต่างปี (2565) + กล้องคนละตัว
- **ใช้ยังไง**: เพิ่ม slide "External validation" ใน DS component และรันซ้ำหลังได้ `detections.parquet` (fine-tuned) เพื่อโชว์ before/after

### E5 — น้ำท่วม: ฝน × จุดเสี่ยงน้ำท่วม BMA × Traffy ⚠️ บางส่วนใช้ได้
สคริปต์: `python -m src.explore.flood` (ใช้ `flood_risk26` 216 จุด + Traffy จาก E1 + ฝนรายชั่วโมงเดิม)
- **ฝน → เรื่องร้องเรียนน้ำท่วม มี lag 1–2 ชม.**: Spearman (ทั้งวัน 24 ชม.) lag 0 = 0.24 → lag 1 = 0.31 → **lag 2 = 0.32** → lag 6 = 0.10
  → insight ที่เล่าได้: "คนแจ้งน้ำท่วมช้ากว่าฝน ~2 ชม." / ใช้ Traffy เป็น proxy น้ำท่วมแบบ real-time ได้
- กล้องที่อยู่ใน 1 กม. จากจุดเสี่ยงน้ำท่วม (74 กล้อง): CI ตอนฝน −0.003 vs กล้องไกล +0.019 (Mann-Whitney p = 0.12) → **ไม่มีนัยสำคัญ**
- กล้องที่มีเรื่องน้ำท่วมใน Traffy รอบ ๆ เยอะ → CI ตอนฝนลดลงมากกว่า (ρ = −0.20) — อ่อน และอาจปนกับ detector พลาดตอนฝน
- `frd_dds` (สถิติน้ำท่วมขังถนนสายหลัก) มีถึงปี 2568 เท่านั้น → ไม่ครอบสัปดาห์ของเรา

### E6 — Live CCTV จาก bmatraffic.com (แหล่งเดียวกับ dataset) ✅ ใช้ได้ — เปิดเก็บไว้แล้วคืนนี้
สคริปต์: `python -m src.explore.live_cctv --every 15 --until "2026-11-30 09:00"` → `data/raw/live/<cam>/` (gitignored), log `data/interim/explore/live_cctv.log`
- หน้าเว็บมี `preview_id` ของกล้อง 516 ตัว = **รหัสกล้องเดียวกับ dataset** (ตรง 78/100 ในหน้าแรก, ที่เหลือดึงตรงด้วย ID ได้)
- ขั้นตอน: `index.aspx` → `PlayVideo.aspx?ID=` → `show.aspx?image=<id>&&time=<ms>` ต้องมี cookie + Referer + browser UA (ไม่งั้นโดน connection reset)
- ได้ JPEG **352×288 แบบเดียวกับ dataset** (ทดสอบกล้อง #233 เวลา 22:45 — ภาพกลางคืน ชัดพอเห็นรถ)
- ทำไมสำคัญ:
  1. dataset **ไม่มี 21:00–06:00** → live เติมช่วงกลางคืนได้ (routing กลางคืน = ตอนที่ถนนโล่งที่สุด เป็น baseline ที่ดี)
  2. ทดสอบ **temporal/seasonal generalization** ของ YOLO ที่ fine-tune (ส.ค. ฤดูฝน → พ.ย. หน้าแล้ง)
  3. ทำ **"Live mode" ใน dashboard**: ดึงภาพล่าสุด → YOLO → CI → routing ตอนนี้ (demo ในคลิปได้ว้าวมาก)
- มารยาท: 1 คำขอ/1.5 วิ, 1 ภาพ/กล้อง/รอบ, ไม่เก็บภาพซ้ำ (feed ค้าง), ไม่อ่านป้ายทะเบียน, ไม่ commit ภาพ

### E7 — คุณภาพอากาศ ❌ ใช้ไม่ได้ในสัปดาห์นี้
สคริปต์: `python -m src.explore.air_quality`
- **Air4Thai (สถานีวัดจริงของ คพ.)**: API history มีข้อมูลตั้งแต่ **1 ก.ย. 2026** เท่านั้น → 25–31 ส.ค. ได้ 0 แถว (ทดสอบแล้ว)
  (ถ้าเก็บ live ตาม E6 ได้ จะจับคู่กับ Air4Thai ช่วง พ.ย.–ธ.ค. ได้ — แต่ ส.ค. ฤดูฝน PM2.5 ต่ำอยู่แล้ว)
- **Open-Meteo AQ (CAMS model ~11 กม.)**: หลังตัด cycle รายชั่วโมงออก NO2 ρ = 0.19, PM2.5 ρ = 0.03, CO ρ = −0.34 (ทิศผิด)
  → model ละเอียดไม่พอจะสะท้อนรถในจุดกล้อง ไม่แนะนำ

### E8 — Anomaly ของกล้อง × Traffy ❌ อธิบายไม่ได้
สคริปต์: `python -m src.explore.anomaly` → `data/interim/explore/anomalies.parquet`
- robust z (เทียบ median ของกล้องเดียวกัน ชั่วโมงเดียวกัน วันประเภทเดียวกัน) |z| ≥ 3: สูงผิดปกติ 194, ต่ำผิดปกติ 153 จาก 10,305 กล้อง-ชม.
- มีเรื่อง Traffy ใน 500 ม. ±2 ชม.: anomaly สูง 24.7% / ต่ำ 32.7% vs สุ่ม 23.3% → **ไม่ต่างจาก chance มากพอ**
- ตัวอย่างที่เล่าได้: วงเวียนใหญ่ #915 27 ส.ค. 08:00 (z = 9.9) มีคนแจ้ง "ไฟแดงวงเวียนใหญ่ระบบออโต้ไม่สัมพันธ์กับจำนวนรถ"
- anomaly ต่ำ **ไม่ได้** เกิดตอนฝนมากกว่าปกติ (36% vs 35%) → ฝนไม่ใช่สาเหตุหลักที่ detector พลาด (ขัดกับสมมติฐานใน progress.md เล็กน้อย)

### E9 — ตรวจ router กับ OSRM ✅ เจอ bias ที่ควรแก้
สคริปต์: `python -m src.explore.osrm_check` (OSRM public demo, 88 เหตุไฟไหม้จริง, สถานีที่ router เราเลือก)
- ระยะทางใกล้เคียง (median ratio km ours/OSRM = 0.93, IQR 0.89–1.00), เวลาสัมพันธ์กันสูง **r = 0.97**
- แต่ **ETA ถนนโล่งของเราเร็วกว่า OSRM ~24%** (median 5.0 vs 7.4 นาที, ratio 0.76) — OSRM คิด turn penalty + ไฟแดง, OSMnx travel_time ไม่คิด
- ข้อเสนอ: (ก) calibrate t0 × 1.3 หรือใส่ intersection delay ต่อ node, (ข) อ้างว่ารถดับเพลิงเปิดไซเรนเร็วกว่ารถทั่วไป — ต้องเลือกและเขียนให้ชัด
  → ตัวเลข "coverage 10 นาที 84.9% → 72.9%" ในตอนนี้ **มองโลกในแง่ดีเกินไป**

### E10 — เส้นทางรถเมล์ (OSM route relations) ✅ ใช้ validate class `bus` ได้
สคริปต์: `python -m src.explore.bus_routes` (Overpass `relation[route=bus]` + `out geom`, 504 เส้นทาง)
- นับจำนวนสายรถเมล์ที่ผ่านใน 40 ม. จากกล้อง: 98/100 กล้องมีอย่างน้อย 1 สาย, median 18.5 สาย
- **#สายรถเมล์ vs bus/ภาพที่ YOLO นับได้ (09–16 น.): Spearman ρ = 0.39 (p < 0.001)**; vs สัดส่วน bus ρ = 0.26
  กล้องที่ไม่มีสายผ่าน 0.15 คัน/ภาพ vs ≥ 5 สาย 0.38 คัน/ภาพ
- ใช้ได้ 2 ทาง: (1) external validation ของ detector (รันซ้ำหลัง fine-tune) (2) feature "bus_routes" ให้ density model
- BMA open data `route1/route2/route4` มีแค่ชื่อต้น-ปลายทาง ไม่มี geometry → ใช้ไม่ได้

### E11 — ความปลอดภัยทางถนน: จุดเสี่ยงอุบัติเหตุ BMA × violation candidates ⚠️ น่าสนใจแต่ n เล็ก
สคริปต์: `python -m src.explore.road_safety` (`bkk_accident_risk` 47 จุดมีพิกัด + จำนวนอุบัติเหตุ ThaiRSC/iTIC 2566)
- มีแค่ **6 กล้องอยู่ใน 500 ม. จากจุดเสี่ยง** (แยกบ้านแขก #595 = 59 อุบัติเหตุ, แยก SAB #913 = 20, วรจักร #68 = 20)
- ใน 33 กล้องที่สแกน violation แล้ว (11–186): ยิ่งใกล้จุดเสี่ยง ยิ่งมี **รถจอดในช่องจราจร** มาก ρ = −0.42 (p ≈ 0.02),
  คนบนผิวจราจร ρ = −0.26 (p ≈ 0.15) — candidates ยังไม่ verify ทั้งหมด
- ข้อมูลที่เกี่ยว: `redlight` (ฝ่าไฟแดงรายเดือน 23 แยก), `ced0065` (มอไซค์บนทางเท้าจาก AI CCTV) — ตรงกับงาน violations แต่จับคู่ได้แค่ด้วยชื่อแยก
