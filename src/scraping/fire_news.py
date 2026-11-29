"""Source 4 — real fire incidents in Bangkok scraped from Google News RSS.

Queries are split into weekly windows (RSS returns <=100 items per query); each window's raw XML
is cached. Headlines are filtered to fire events, and the district (เขต) is extracted and
geocoded to the district centroid. Output: data/processed/fire_events.parquet
"""
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import pandas as pd
import requests

from src.config import load_config, path, resolve
from src.scraping.osm import fetch_districts

FIRE_WORDS = ("ไฟไหม้", "เพลิงไหม้", "ไฟลุก", "เพลิงลุก")
HEADERS = {"User-Agent": "Mozilla/5.0 (2110531 student project; research use)"}


def _windows():
    cfg = load_config()["fire_news"]
    start = pd.Timestamp(cfg["start_month"] + "-01")
    end = pd.Timestamp(cfg["end_month"] + "-01") + pd.offsets.MonthEnd(1)
    for s in pd.date_range(start, end, freq="7D"):
        yield s.date(), min(s + pd.Timedelta(days=7), end + pd.Timedelta(days=1)).date()


def fetch_window(after, before) -> str:
    cfg = load_config()["fire_news"]
    cache_dir = resolve(cfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"rss_{after}_{before}.xml"
    if out.exists():
        return out.read_text(encoding="utf-8")
    params = {"q": f"{cfg['query']} after:{after} before:{before}", "hl": "th", "gl": "TH", "ceid": "TH:th"}
    for attempt in range(6):
        r = requests.get(cfg["rss_url"], params=params, headers=HEADERS, timeout=60)
        if r.status_code != 429:
            break
        time.sleep(int(r.headers.get("Retry-After", 0)) or 30 * 2 ** attempt)  # rate limited: back off
    r.raise_for_status()
    out.write_text(r.text, encoding="utf-8")
    time.sleep(4.0)  # be polite
    return r.text


def parse_items(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    items = []
    for it in root.iter("item"):
        src = it.find("source")
        items.append({"title": it.findtext("title", ""), "link": it.findtext("link", ""),
                      "published": parsedate_to_datetime(it.findtext("pubDate")),
                      "source": src.text if src is not None else None})
    return items


def build_fire_events() -> pd.DataFrame:
    rows = []
    for after, before in _windows():
        rows += parse_items(fetch_window(after, before))
    news = pd.DataFrame(rows).drop_duplicates("link")
    news = news[news["title"].str.contains("|".join(FIRE_WORDS))]

    districts = fetch_districts()
    names = sorted(districts["district"].dropna().unique(), key=len, reverse=True)  # longest first

    def find_district(title: str):
        for n in names:
            if f"เขต{n}" in title or f"เขต {n}" in title:
                return n
        for n in names:  # bare name, only if reasonably long to avoid false matches
            if len(n) >= 5 and n in title:
                return n
        return None

    news["district"] = news["title"].map(find_district)
    news["published"] = pd.to_datetime(news["published"], utc=True).dt.tz_convert("Asia/Bangkok")
    news["date"] = news["published"].dt.date

    cent = districts.to_crs(32647)
    cent["geometry"] = cent.geometry.centroid
    cent = cent.to_crs(4326)
    cent["lat"], cent["lon"] = cent.geometry.y, cent.geometry.x
    news = news.merge(cent[["district", "lat", "lon"]], on="district", how="left")

    # one event per (district, date): several outlets report the same fire
    events = (news.dropna(subset=["district"]).sort_values("published")
              .groupby(["district", "date"], as_index=False)
              .agg(published=("published", "first"), title=("title", "first"), n_articles=("link", "size"),
                   lat=("lat", "first"), lon=("lon", "first")))
    news.to_parquet(path("interim") / "fire_news_all.parquet", index=False)
    events.to_parquet(path("processed") / "fire_events.parquet", index=False)
    return events


if __name__ == "__main__":
    ev = build_fire_events()
    print("events:", len(ev))
    print(ev.district.value_counts().head(10))
