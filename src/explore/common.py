"""Shared helpers for exploration probes: cached HTTP + camera-proximity joins."""
import hashlib
import json
import time

import numpy as np
import pandas as pd
import requests

from src.config import load_config, path, resolve

UA = {"User-Agent": "Mozilla/5.0 (2110531 student project; research use)"}


def cfg() -> dict:
    return load_config()["explore"]


def cache_dir(source: str):
    d = resolve(cfg()["cache_dir"]) / source
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_cached(source: str, url: str, params: dict | None = None, name: str | None = None,
               sleep: float = 0.5, retries: int = 3, verify: bool = True) -> str:
    """GET url once and cache the body as text; later calls read the cache."""
    key = name or hashlib.md5((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()
    f = cache_dir(source) / key
    if f.exists():
        return f.read_text()
    for i in range(retries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=60, verify=verify)
            if r.status_code == 429:
                time.sleep(10 * (i + 1))
                continue
            r.raise_for_status()
            f.write_text(r.text)
            time.sleep(sleep)
            return r.text
        except requests.RequestException:
            if i == retries - 1:
                raise
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed: {url}")


def cameras() -> pd.DataFrame:
    return pd.read_parquet(path("processed") / "cameras.parquet")


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def nearest_camera(lat: np.ndarray, lon: np.ndarray) -> pd.DataFrame:
    """For each point: nearest camera id and distance in metres."""
    cams = cameras()
    d = haversine_m(np.asarray(lat)[:, None], np.asarray(lon)[:, None],
                    cams.latitude.values[None, :], cams.longitude.values[None, :])
    i = d.argmin(axis=1)
    return pd.DataFrame({"camera_id": cams.camera_id.values[i], "dist_m": d[np.arange(len(i)), i]})
