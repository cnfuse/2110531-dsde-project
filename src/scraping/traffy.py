"""Traffy Fondue complaints (public API, no key) for the 12 months before the CCTV week.

One cached JSON per day x page under `traffy.cache_dir`; re-runs only fetch missing pages.
Output: `traffy.out_file` (ticket_id, ts, closed_ts, lat, lon, state, description, ...).
"""
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src.config import load_config, resolve
from src.explore.common import get_cached

PAGE = 1000


def cfg() -> dict:
    return load_config()["traffy"]


def fetch_day(day: str) -> list[dict]:
    nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    rows, offset = [], 0
    while True:
        body = get_cached("../traffy", cfg()["url"],
                          {"start": day, "end": nxt, "limit": PAGE, "offset": offset},
                          name=f"{day}_{offset:05d}.json", sleep=0.2)
        res = json.loads(body)["results"]
        rows += res
        if len(res) < PAGE:
            return rows
        offset += PAGE


def to_ts(s: pd.Series) -> pd.Series:
    return (pd.to_datetime(s, format="mixed", utc=True, errors="coerce")
            .dt.tz_convert("Asia/Bangkok").dt.tz_localize(None))


def build() -> pd.DataFrame:
    c = cfg()
    days = pd.date_range(c["start"], c["end"]).strftime("%Y-%m-%d")
    with ThreadPoolExecutor(3) as ex:
        rows = [r for day_rows in ex.map(fetch_day, days) for r in day_rows]
    df = pd.DataFrame(rows).drop_duplicates("ticket_id")
    xy = df.coords.map(lambda v: v if isinstance(v, list) else json.loads(v.replace("'", '"')))
    df["lon"], df["lat"] = xy.str[0].astype(float), xy.str[1].astype(float)
    df["ts"] = to_ts(df.timestamp)
    # Finished tickets: last activity is the closing time (approximation)
    df["closed_ts"] = to_ts(df.last_activity).where(df.state == "เสร็จสิ้น")
    df = df[df.ts.between(pd.Timestamp(c["start"]), pd.Timestamp(c["end"]) + pd.Timedelta(days=1))]
    out = df[["ticket_id", "ts", "closed_ts", "lat", "lon", "state", "org", "address", "description"]]
    out = out.reset_index(drop=True)
    out.to_parquet(resolve(c["out_file"]), index=False)
    return out


if __name__ == "__main__":
    t = build()
    print(len(t), t.ts.min(), t.ts.max())
    print(t.state.value_counts().head())
