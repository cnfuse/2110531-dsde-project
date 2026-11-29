"""Export violation candidates as a file list (CSV with everything + Markdown summary).

    python -m src.analysis.violations_report

Outputs: reports/violations_cam11-186.csv, reports/violations_cam11-186.md
Only file names, camera, time and violation type — no images, no plates.
"""
import pandas as pd

from src.config import ROOT, path

ORDER = ["pedestrian_in_road", "vehicle_on_crosswalk", "stopped_in_box_junction", "parked_in_lane"]
NOTE = {
    "pedestrian_in_road": "คน (ไม่ใช่คนขี่/ซ้อนมอเตอร์ไซค์) เท้าอยู่ลึกเข้ามาในผิวจราจร ≥ 3 ช่อง grid จากขอบถนน และไม่อยู่บนทางม้าลาย; ยืนยันด้วย YOLO11x",
    "vehicle_on_crosswalk": "รถทับทางม้าลาย ≥ 60% และมีรถต่อแถวชิดกันในเลนเดียวกัน (= หยุดรอในแถว ไม่ใช่วิ่งผ่าน)",
    "stopped_in_box_junction": "มีรถ ≥ 3 คันอยู่ในกรอบเหลืองพร้อมกัน (= แถวรถค้างในกรอบ)",
    "parked_in_lane": "รถคันเดิม (ตำแหน่ง IoU ≥ 0.6 + สีตรงกัน) อยู่จุดเดิม ≥ 3 เฟรมติดกัน (≥ 20 นาที) บนผิวจราจร",
}


def main(top: int = 10) -> None:
    df = pd.read_parquet(path("interim") / "violations" / "candidates.parquet")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    per_img = (df.sort_values("score", ascending=False)
               .groupby(["violation", "file"], as_index=False)
               .agg(violation_th=("violation_th", "first"), camera_id=("camera_id", "first"),
                    location=("location", "first"), timestamp=("timestamp", "first"),
                    n_objects=("cls", "size"), score=("score", "max"),
                    minutes=("minutes", "max") if "minutes" in df else ("score", "max"),
                    rel_path=("rel_path", "first")))
    per_img = per_img.sort_values(["violation", "camera_id", "timestamp"])
    csv = ROOT / "reports" / "violations_cam11-186.csv"
    per_img.drop(columns=["rel_path"]).to_csv(csv, index=False, encoding="utf-8-sig")

    lines = ["# รายการภาพที่น่าจะมีการทำผิดกฎจราจร — กล้อง 11–186", "",
             f"รวม {per_img.file.nunique():,} ภาพ จาก {per_img.camera_id.nunique()} กล้อง "
             f"(ไฟล์เต็ม: `{csv.relative_to(ROOT)}`)", "",
             "> เป็น **ผู้ต้องสงสัยให้คนตรวจ** ไม่ใช่คำตัดสิน — ภาพห่างกัน 10 นาที จึงเห็นแค่ภาพนิ่ง; "
             "ไม่มีการอ่านป้ายทะเบียน. ภาพอยู่ที่ `data/raw/images/<camera_id>/<ชื่อไฟล์>`", ""]
    for v in ORDER:
        g = per_img[per_img.violation == v]
        if g.empty:
            continue
        lines += [f"## {g.violation_th.iloc[0]} — {len(g):,} ภาพ, {g.camera_id.nunique()} กล้อง", "",
                  f"เกณฑ์: {NOTE[v]}", "",
                  "| กล้อง | ตำแหน่ง | จำนวนภาพ | ตัวอย่างไฟล์ (คะแนนสูงสุด) |", "|---|---|---|---|"]
        for cam, gc in g.groupby("camera_id"):
            ex = gc.sort_values("score", ascending=False).head(3)
            files = "<br>".join(f"`{f}`" for f in ex.file)
            lines.append(f"| {cam} | {gc.location.iloc[0]} | {len(gc)} | {files} |")
        lines.append("")
    (ROOT / "reports" / "violations_cam11-186.md").write_text("\n".join(lines), encoding="utf-8")
    print(per_img.groupby("violation_th").agg(images=("file", "size"), cameras=("camera_id", "nunique")))


if __name__ == "__main__":
    main()
