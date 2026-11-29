"""Probe — reuse the congestion-aware router for ambulances: hospital → patient coverage.

BMA open data: hospitalgov (35), bmahospital (11), hospitalprivate (129, overnight beds), all with lat/lng.
Same CI-weighted graph as the fire trucks; multi-source Dijkstra from hospitals. Report the share of
road length (and of population, as in fire_calibration) within 8 minutes, public vs public+private.
"""
import json

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra

from src.config import path
from src.explore.common import cache_dir
from src.explore.fire_calibration import population, read_csv_any
from src.routing.router import Router

K_OSRM = 1.322
LIMIT_MIN = 8


def hospitals() -> pd.DataFrame:
    c = cache_dir("ckan")
    parts = [("public", c / "hospitalgov" / "gov_hos.csv"), ("public", c / "bmahospital" / "bma_hos.csv"),
             ("private", c / "hospitalprivate" / "priv_hos.csv")]
    df = pd.concat([read_csv_any(f)[["name", "lat", "lng"]].assign(kind=k) for k, f in parts], ignore_index=True)
    df["lat"], df["lng"] = pd.to_numeric(df.lat, errors="coerce"), pd.to_numeric(df.lng, errors="coerce")
    return df[df.lat.between(13.4, 14.1) & df.lng.between(100.2, 101.0)].drop_duplicates(["lat", "lng"])


if __name__ == "__main__":
    h = hospitals()
    r = Router()
    h["node"] = r.nearest_nodes(h.lat, h.lng)
    e = r.edges
    node_len = np.bincount(e["ui"], e["length"] / 2, r.n) + np.bincount(e["vi"], e["length"] / 2, r.n)
    # population per node: district population spread over district road length
    pop = population()
    e = e.merge(pd.read_parquet(path("processed") / "edges.parquet", columns=["u", "v", "key", "district"]),
                on=["u", "v", "key"], how="left")
    edist = e.district.str.replace("^เขต", "", regex=True).str.strip()
    nd = pd.Series(np.r_[edist.values, edist.values], index=np.r_[e.ui.values, e.vi.values])
    node_d = nd[~nd.index.duplicated()].reindex(range(r.n))
    dlen = pd.Series(node_len).groupby(node_d.values).sum()
    node_pop = node_len * node_d.map(pop / dlen).fillna(0).values
    thr = LIMIT_MIN * 60 / K_OSRM          # calibrated: model seconds that equal 8 real minutes
    res = {"hospitals": h.kind.value_counts().to_dict(), "limit_min": LIMIT_MIN}
    for sc, (hour, wk) in {"free": (None, False), "wd_08": (8, False), "wd_17": (17, False)}.items():
        m = r.matrix(hour, wk)
        for kind, sub in [("public", h[h.kind == "public"]), ("all", h)]:
            dist = dijkstra(m, indices=sub.node.unique(), min_only=True)
            ok = dist <= thr
            res[f"{sc}_{kind}"] = {"len_share": round(node_len[ok].sum() / node_len.sum(), 3),
                                   "pop_share": round(node_pop[ok].sum() / node_pop.sum(), 3)}
    print(json.dumps(res, ensure_ascii=False, indent=1))
