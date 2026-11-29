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
