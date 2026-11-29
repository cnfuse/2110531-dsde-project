"""Probe — log Longdo Traffic's city-wide traffic index (0–10, probe-vehicle based) while live CCTV is collected.

The public endpoint only returns the current value (no history), so it must be logged over time:
  python -m src.explore.longdo_index --every 5 --until "2026-11-30 09:00"
Appends to api_cache/explore/longdo/index_log.jsonl; later compared with city-mean live CCTV PCU.
"""
import argparse
import json
import time
from datetime import datetime

import requests

from src.explore.common import UA, cache_dir

URL = "https://traffic.longdo.com/api/json/traffic/index"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=float, default=5, help="minutes")
    ap.add_argument("--until", required=True, help="'YYYY-MM-DD HH:MM'")
    a = ap.parse_args()
    stop = datetime.strptime(a.until, "%Y-%m-%d %H:%M")
    log = cache_dir("longdo") / "index_log.jsonl"
    while datetime.now() < stop:
        try:
            d = requests.get(URL, headers=UA, timeout=30).json()
            d["fetched"] = datetime.now().isoformat(timespec="seconds")
            with log.open("a") as f:
                f.write(json.dumps(d) + "\n")
        except (requests.RequestException, ValueError):
            pass
        time.sleep(a.every * 60)


if __name__ == "__main__":
    main()
