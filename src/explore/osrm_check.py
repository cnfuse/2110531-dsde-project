"""Probe — sanity-check our free-flow router against OSRM (public demo server, OSM-based).

For each real fire event (fire_events.parquet), take our best station + free-flow route, then ask
OSRM for the same station → event drive. Compare distance and duration. OSRM has no live traffic,
so this only validates the graph + speed assumptions, not the congestion part.
"""
import json

import numpy as np
import pandas as pd

from src.config import path
from src.explore.common import get_cached
from src.routing.router import Router

OSRM = "https://router.project-osrm.org/route/v1/driving/{a};{b}"

if __name__ == "__main__":
    ev = pd.read_parquet(path("processed") / "fire_events.parquet")
    r = Router()
    rows = []
    for e in ev.itertuples():
        res = r.route(e.lat, e.lon, None, False)
        st = r.stations.set_index("station_id").loc[res.station_id]
        body = get_cached("osrm", OSRM.format(a=f"{st.lon},{st.lat}", b=f"{e.lon},{e.lat}"), {"overview": "false"},
                          name=f"{res.station_id}_{e.lat:.5f}_{e.lon:.5f}.json", sleep=1.0)
        o = json.loads(body)["routes"][0]
        rows.append({"district": e.district, "station": res.station_name, "ours_km": res.length_m / 1000,
                     "ours_min": res.eta_freeflow_s / 60, "osrm_km": o["distance"] / 1000, "osrm_min": o["duration"] / 60})
    df = pd.DataFrame(rows)
    df["km_ratio"], df["min_ratio"] = df.ours_km / df.osrm_km, df.ours_min / df.osrm_min
    out = {"n": len(df), "median_km_ratio": round(df.km_ratio.median(), 3), "median_min_ratio": round(df.min_ratio.median(), 3),
           "pearson_min": round(np.corrcoef(df.ours_min, df.osrm_min)[0, 1], 3),
           "median_ours_min": round(df.ours_min.median(), 2), "median_osrm_min": round(df.osrm_min.median(), 2),
           "worst": df.assign(diff=(df.ours_min - df.osrm_min).abs()).nlargest(3, "diff").round(2).to_dict("records")}
    (path("interim") / "explore").mkdir(exist_ok=True)
    df.to_parquet(path("interim") / "explore" / "osrm_check.parquet", index=False)
    print(json.dumps(out, ensure_ascii=False, indent=1))
