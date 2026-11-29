"""Probe — Traffy Fondue (citizen complaints, Bangkok) during the CCTV week.

Public API, no key: /share/teamchadchart/search?start=&end=&limit<=1000&offset=
`problem_type_abdul` comes back empty from this endpoint, so categories are tagged from the
description with keyword rules. Output: data/interim/explore/traffy_week.parquet + printed tests.
"""
import json

import numpy as np
import pandas as pd

from src.config import path
from src.explore.common import cfg, get_cached, nearest_camera

CATEGORIES = {  # first match wins, order matters
    "flood": ["น้ำท่วม", "ท่วม", "น้ำขัง", "ระบายน้ำ", "ท่อระบาย", "อุดตัน"],
    "traffic": ["รถติด", "จราจร", "สัญญาณไฟ", "ไฟแดง", "ฝ่าไฟ", "ย้อนศร", "กลับรถ", "แยก"],
    "parking": ["จอดรถ", "จอดขวาง", "จอดซ้อน", "จอดทับ", "รถจอด", "จอด"],
    "footpath": ["ทางเท้า", "ฟุตบาท", "ฟุตปาธ", "บาทวิถี", "หาบเร่", "แผงลอย"],
    "road": ["หลุม", "ผิวถนน", "ถนนชำรุด", "ถนนพัง", "ถนนทรุด", "ฝาท่อ", "ถนน"],
    "streetlight": ["ไฟส่องสว่าง", "ไฟถนน", "ไฟดับ", "เสาไฟ", "ไฟฟ้า"],
    "trash": ["ขยะ"],
    "noise": ["เสียงดัง", "เสียง"],
    "tree": ["ต้นไม้", "กิ่งไม้"],
}


def tag(text: str) -> str:
    t = text or ""
    for cat, kws in CATEGORIES.items():
        if any(k in t for k in kws):
            return cat
    return "other"


def fetch_day(day: str) -> list[dict]:
    nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    rows, offset = [], 0
    while True:
        body = get_cached("traffy", cfg()["traffy_url"],
                          {"start": day, "end": nxt, "limit": 1000, "offset": offset},
                          name=f"{day}_{offset:05d}.json")
        res = json.loads(body)["results"]
        rows += res
        if len(res) < 1000:
            return rows
        offset += 1000


def build(start: str, end: str) -> pd.DataFrame:
    rows = []
    for day in pd.date_range(start, end).strftime("%Y-%m-%d"):
        rows += fetch_day(day)
    df = pd.DataFrame(rows).drop_duplicates("ticket_id")
    df["lon"] = df.coords.str[0].astype(float)
    df["lat"] = df.coords.str[1].astype(float)
    df["ts"] = pd.to_datetime(df.timestamp, format="mixed", utc=True).dt.tz_convert("Asia/Bangkok").dt.tz_localize(None)
    df["date"], df["hour"] = df.ts.dt.date, df.ts.dt.hour
    df["district"] = df.address.str.extract(r"เขต\s*([^\s]+)")[0]
    df["category"] = df.description.map(tag)
    df = df[df.ts.between(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1))]
    nc = nearest_camera(df.lat.values, df.lon.values)
    df["camera_id"], df["cam_dist_m"] = nc.camera_id.values, nc.dist_m.values
    keep = ["ticket_id", "ts", "date", "hour", "lat", "lon", "district", "org", "state", "category",
            "description", "camera_id", "cam_dist_m"]
    out = df[keep].reset_index(drop=True)
    (path("interim") / "explore").mkdir(exist_ok=True)
    out.to_parquet(path("interim") / "explore" / "traffy_week.parquet", index=False)
    return out


def test_link(t: pd.DataFrame) -> dict:
    """Does complaint activity near a camera line up with the camera's traffic?"""
    from scipy.stats import spearmanr
    ch = pd.read_parquet(path("processed") / "camera_hourly.parquet")
    near = t[t.cam_dist_m <= cfg()["buffer_m"]]
    per_cam = near.groupby("camera_id").size().rename("n_tickets")
    cam = ch.groupby("camera_id").agg(pcu=("pcu", "mean"), ci=("ci", "mean")).join(per_cam).fillna(0)
    r_all = spearmanr(cam.n_tickets, cam.pcu)
    tr = near[near.category.isin(["traffic", "parking"])].groupby("camera_id").size()
    cam["n_traffic"] = tr.reindex(cam.index).fillna(0)
    r_tr = spearmanr(cam.n_traffic, cam.pcu)
    # rain-hour flood reports vs CI drop
    fl = t[t.category == "flood"].groupby(["date", "hour"]).size().rename("flood_tickets")
    city = ch.groupby(["date", "hour"]).agg(ci=("ci", "mean"), rain=("precipitation", "mean")).join(fl).fillna(0)
    r_fl = spearmanr(city.rain, city.flood_tickets)
    return {
        "tickets_week": len(t), "tickets_within_buffer": len(near),
        "cams_with_ticket": int((cam.n_tickets > 0).sum()),
        "category_share": t.category.value_counts(normalize=True).round(3).to_dict(),
        "spearman_tickets_vs_pcu": [round(r_all.statistic, 3), round(r_all.pvalue, 4)],
        "spearman_traffic_parking_vs_pcu": [round(r_tr.statistic, 3), round(r_tr.pvalue, 4)],
        "spearman_rain_vs_flood_tickets_hourly": [round(r_fl.statistic, 3), round(r_fl.pvalue, 4)],
        "hour_profile": t.groupby("hour").size().to_dict(),
    }


if __name__ == "__main__":
    c = cfg()
    t = build(c["study_start"], c["study_end"])
    print(t.groupby("date").size())
    print(json.dumps(test_link(t), ensure_ascii=False, indent=1, default=str))
