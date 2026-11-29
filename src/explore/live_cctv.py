"""Probe — collect fresh snapshots of our 100 cameras from bmatraffic.com (the dataset's own source).

Why: the course dataset is 25–31 Aug, 06:00–21:00 only. Live frames give (1) night hours 21–06 that
the dataset never had, (2) a different season (Nov, dry) to test whether the fine-tuned YOLO generalises.

Site flow (plain HTTP, session cookie + Referer needed, otherwise the server resets the connection):
  index.aspx  → PlayVideo.aspx?ID=<id>  → show.aspx?image=<id>&&time=<ms>  (352×288 JPEG)
Polite: one request every ~1.5 s, one frame per camera per cycle. Frames identical to the previous
one (stale feed) or tiny (offline placeholder) are not saved. Images stay in data/raw/live/ (gitignored,
never committed — may contain people). No plate reading.

  python -m src.explore.live_cctv --cycles 1            # one sweep
  python -m src.explore.live_cctv --every 15 --until "2026-11-30 09:00"
"""
import argparse
import hashlib
import time
from datetime import datetime

import requests

from src.config import resolve
from src.explore.common import cameras

BASE = "http://www.bmatraffic.com"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/120 Safari/537.36"}
OUT = resolve("data/raw/live")
GAP_S = 1.5
MIN_BYTES = 5_000


def new_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    s.get(f"{BASE}/index.aspx", timeout=30)
    return s


def grab(s: requests.Session, cam: int) -> bytes | None:
    s.get(f"{BASE}/PlayVideo.aspx?ID={cam}", headers={"Referer": f"{BASE}/index.aspx"}, timeout=30)
    time.sleep(GAP_S)
    r = s.get(f"{BASE}/show.aspx?image={cam}&&time={int(time.time() * 1000)}",
              headers={"Referer": f"{BASE}/PlayVideo.aspx?ID={cam}"}, timeout=30)
    if r.ok and r.headers.get("content-type", "").startswith("image/jpeg") and len(r.content) >= MIN_BYTES:
        return r.content
    return None


def sweep(s: requests.Session, last: dict) -> dict:
    stats = {"ok": 0, "stale": 0, "fail": 0}
    for cam in cameras().camera_id.astype(int):
        try:
            img = grab(s, cam)
        except requests.RequestException:
            img = None
        time.sleep(GAP_S)
        if img is None:
            stats["fail"] += 1
            continue
        h = hashlib.md5(img).hexdigest()
        if last.get(cam) == h:
            stats["stale"] += 1
            continue
        last[cam] = h
        d = OUT / str(cam)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{cam}_{datetime.now():%Y%m%d_%H%M%S}.jpg").write_bytes(img)
        stats["ok"] += 1
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=0, help="number of sweeps (0 = until --until)")
    ap.add_argument("--every", type=float, default=15, help="minutes between sweep starts")
    ap.add_argument("--until", default=None, help="stop time, 'YYYY-MM-DD HH:MM'")
    a = ap.parse_args()
    stop = datetime.strptime(a.until, "%Y-%m-%d %H:%M") if a.until else None
    last, n = {}, 0
    while True:
        t0 = time.time()
        try:
            s = new_session()
            st = sweep(s, last)
        except requests.RequestException as e:
            st = {"error": str(e)[:80]}
        n += 1
        print(f"{datetime.now():%Y-%m-%d %H:%M:%S} sweep {n}: {st} ({time.time() - t0:.0f}s)", flush=True)
        if (a.cycles and n >= a.cycles) or (stop and datetime.now() >= stop):
            break
        time.sleep(max(0, a.every * 60 - (time.time() - t0)))


if __name__ == "__main__":
    main()
