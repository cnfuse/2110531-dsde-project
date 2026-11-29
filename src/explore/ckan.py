"""Probe — BMA / data.go.th open-data (CKAN) packages that might connect to the CCTV week.

Downloads every resource of the listed packages once (cache: api_cache/explore/ckan/<package>/)
and prints a quick shape/columns summary so each can be judged by hand.
"""
import json
import sys

import pandas as pd

from src.explore.common import cache_dir, get_cached

PACKAGES = {  # package name -> CKAN host
    "traffic_volume2569": "data.bangkok.go.th",
    "traffic_volume2568": "data.bangkok.go.th",
    "redlight": "data.bangkok.go.th",
    "friction": "data.bangkok.go.th",
    "bkk_accident_risk": "data.bangkok.go.th",
    "flood_risk26": "data.bangkok.go.th",
    "frd_dds": "data.bangkok.go.th",
    "bma-cctv": "data.bangkok.go.th",
    "adaptive-signal": "data.bangkok.go.th",
    "bts_bma_green": "data.bangkok.go.th",
    "brt_bma_pass": "data.bangkok.go.th",
    "ced0065": "data.bangkok.go.th",
    "igd-23": "data.bangkok.go.th",
    "otp_66_05": "data.go.th",
    "frd_604efab538e0e": "data.bangkok.go.th",   # fire response-time statistics
    "frd_6278898a9f6c9": "data.bangkok.go.th",   # fires in slum communities
    "firestat": "data.bangkok.go.th",
    "bkkpopulationdistric": "data.bangkok.go.th",
    "bma": "data.bangkok.go.th",                 # population density
    "community_household": "data.bangkok.go.th",
    "frd_5ecf477117ab9": "data.bangkok.go.th",   # vehicles per fire station
    "hospitalgov": "data.bangkok.go.th",
    "hospitalprivate": "data.bangkok.go.th",
    "bmahospital": "data.bangkok.go.th",
    "drt2566_02": "data.go.th",                  # rail ridership (DRT)
}


def package(name: str, host: str) -> dict:
    body = get_cached("ckan", f"https://{host}/api/3/action/package_show", {"id": name}, name=f"{name}.meta.json")
    return json.loads(body)["result"]


def download(name: str, host: str) -> list:
    import requests
    from src.explore.common import UA
    meta = package(name, host)
    d = cache_dir("ckan") / name
    d.mkdir(exist_ok=True)
    files = []
    for r in meta["resources"]:
        url = r.get("url") or ""
        fn = url.rsplit("/", 1)[-1].split("?")[0] or r["id"]
        f = d / fn
        if not f.exists():
            try:
                resp = requests.get(url, headers=UA, timeout=120)
                resp.raise_for_status()
                f.write_bytes(resp.content)
            except Exception as e:  # keep going; note failure
                print(f"   ! {name}/{fn}: {e}")
                continue
        files.append((r.get("name", ""), f))
    return files


def peek(f) -> str:
    try:
        if f.suffix.lower() == ".csv":
            for enc in ("utf-8-sig", "cp874", "utf-16"):
                try:
                    df = pd.read_csv(f, encoding=enc, low_memory=False)
                    break
                except Exception:
                    continue
        elif f.suffix.lower() in (".xlsx", ".xls"):
            df = pd.read_excel(f)
        else:
            return f"{f.suffix} {f.stat().st_size // 1024} KB"
        return f"{df.shape} cols={list(df.columns)[:12]}"
    except Exception as e:
        return f"unreadable: {e}"


if __name__ == "__main__":
    names = sys.argv[1:] or list(PACKAGES)
    for n in names:
        meta = package(n, PACKAGES[n])
        print(f"\n## {n} — {meta['title']} (modified {meta.get('metadata_modified', '')[:10]})")
        for label, f in download(n, PACKAGES[n]):
            print(f"  - {label[:60]} :: {f.name} :: {peek(f)}")
