"""Probe — unusual traffic at a camera, and can nearby Traffy complaints explain it?

Anomaly = robust z-score of camera-hour PCU vs the same camera's median at that hour/day-type
(MAD scale). Then look for Traffy tickets within 500 m and ±2 h, and compare against a random
camera-hour baseline to see whether anomalies attract more complaints than chance.
"""
import json

import numpy as np
import pandas as pd

from src.config import path
from src.explore.common import cfg

Z = 3.0
WIN_H = 2


def anomalies() -> pd.DataFrame:
    ch = pd.read_parquet(path("processed") / "camera_hourly.parquet")
    g = ch.groupby(["camera_id", "hour", "is_weekend"]).pcu
    med = g.transform("median")
    mad = g.transform(lambda s: (s - s.median()).abs().median()).clip(lower=0.5)
    ch["z"] = (ch.pcu - med) / (1.4826 * mad)
    return ch


def tickets_near(t: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    near = t[t.cam_dist_m <= cfg()["buffer_m"]]
    out = []
    for r in rows.itertuples():
        m = (near.camera_id == r.camera_id) & (abs((near.ts - r.timestamp).dt.total_seconds()) <= WIN_H * 3600)
        out.append(int(m.sum()))
    return np.array(out)


if __name__ == "__main__":
    ch = anomalies()
    t = pd.read_parquet(path("interim") / "explore" / "traffy_week.parquet")
    hi, lo = ch[ch.z >= Z], ch[ch.z <= -Z]
    rng = np.random.default_rng(0)
    base = ch.sample(1000, random_state=0)
    hi_t, lo_t, base_t = tickets_near(t, hi), tickets_near(t, lo), tickets_near(t, base)
    res = {"camera_hours": len(ch), "high_anoms": len(hi), "low_anoms": len(lo),
           "share_with_ticket": {"high": round((hi_t > 0).mean(), 3), "low": round((lo_t > 0).mean(), 3),
                                 "random": round((base_t > 0).mean(), 3)},
           "low_anoms_by_hour": lo.hour.value_counts().sort_index().to_dict(),
           "low_anoms_raining_share": round(lo.is_raining.mean(), 3),
           "all_raining_share": round(ch.is_raining.mean(), 3)}
    hi = hi.assign(n_tickets=hi_t)
    ex = hi[hi.n_tickets > 0].nlargest(5, "z")
    res["examples_high_with_ticket"] = []
    for r in ex.itertuples():
        m = t[(t.camera_id == r.camera_id) & (t.cam_dist_m <= cfg()["buffer_m"]) &
              (abs((t.ts - r.timestamp).dt.total_seconds()) <= WIN_H * 3600)]
        res["examples_high_with_ticket"].append({"camera": r.camera_id, "time": str(r.timestamp), "z": round(r.z, 1),
                                                  "pcu": r.pcu, "tickets": [(c, d[:80]) for c, d in zip(m.category, m.description)]})
    (path("interim") / "explore").mkdir(exist_ok=True)
    ch[ch.z.abs() >= Z].to_parquet(path("interim") / "explore" / "anomalies.parquet", index=False)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
