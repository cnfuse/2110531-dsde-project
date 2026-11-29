"""Source 2 — BMA open data (data.bangkok.go.th CKAN): official fire stations + monthly fire statistics."""
from pathlib import Path

import pandas as pd
import requests

from src.config import load_config, resolve


def fetch_files(force: bool = False) -> dict[str, Path]:
    cfg = load_config()["bma_opendata"]
    out_dir = resolve(cfg["cache_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, url in cfg["files"].items():
        out = out_dir / name
        if force or not out.exists():
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            out.write_bytes(r.content)
        paths[name] = out
    return paths


def load_fire_stations() -> pd.DataFrame:
    df = pd.read_csv(fetch_files()["fire_station.csv"], encoding="utf-8-sig", dtype={"Id_station": str})
    return df.rename(columns={"Id_station": "station_id", "dname": "district", "lng": "lon"})[
        ["station_id", "name", "address", "district", "division", "lat", "lon"]]


def load_fire_monthly() -> pd.DataFrame:
    """Long format: month (1-12), year (CE), fires, deaths, injuries."""
    df = pd.read_csv(fetch_files()["fire_monthly.csv"], encoding="utf-8-sig")
    long = []
    for be in ("55", "56", "57"):
        long.append(pd.DataFrame({
            "month": df["id"].astype(int), "month_th": df["month"], "year": 2500 + int(be) - 543,  # B.E. 25xx -> C.E.
            "fires": df[f"fire{be}"], "deaths": df[f"dead{be}"], "injuries": df[f"injury{be}"]}))
    out = pd.concat(long, ignore_index=True)
    return out


if __name__ == "__main__":
    print(load_fire_stations().head())
    print(load_fire_monthly().groupby("year").fires.sum())
