"""Where would new fire stations help most? Greedy maximal-coverage on the worst weekday hour.

Candidates = nodes on primary/secondary/tertiary roads inside Bangkok (sampled).
Each round adds the candidate that brings the most currently-uncovered road length within
`isochrone_minutes`. Output: reports/new_stations.json, data/processed/new_stations.parquet
"""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra

from src.config import load_config, path, resolve
from src.routing.router import Router
from src.scraping.osm import fetch_districts


def main(n_new: int = 3, n_candidates: int = 1500, hour: int = 17, weekend: bool = False):
    cfg = load_config()
    limit = cfg["routing"]["isochrone_minutes"] * 60
    r = Router()
    e = r.edges
    node_len = np.bincount(e["ui"], e["length"] / 2, r.n) + np.bincount(e["vi"], e["length"] / 2, r.n)

    districts = fetch_districts()[["district", "geometry"]]
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(r.nodes.x, r.nodes.y), crs=4326)
    district = gpd.sjoin(pts, districts, how="left", predicate="within") \
        .groupby(level=0)["district"].first().reindex(range(r.n))
    in_bkk = district.notna().to_numpy()
    node_len = np.where(in_bkk, node_len, 0)

    hw = pd.read_parquet(resolve(cfg["graph"]["edges_file"]), columns=["u", "highway"])
    main_nodes = set(r.idx.loc[hw.loc[hw.highway.isin(["primary", "secondary", "tertiary"]), "u"]].to_numpy())
    cand = np.array(sorted(n for n in main_nodes if in_bkk[n]))
    cand = np.random.default_rng(42).choice(cand, min(n_candidates, len(cand)), replace=False)

    M = r.matrix(hour, weekend)
    dist, _ = r.coverage(hour, weekend)
    covered = dist <= limit
    reach = dijkstra(M, indices=cand, limit=limit) <= limit  # candidates x nodes (bool)
    base_share = node_len[covered].sum() / node_len.sum()

    picks = []
    for k in range(n_new):
        gain = (reach & ~covered) @ node_len
        best = int(gain.argmax())
        covered |= reach[best]
        node = cand[best]
        picks.append({"rank": k + 1, "lat": float(r.nodes.y[node]), "lon": float(r.nodes.x[node]),
                      "district": district[node], "added_road_km": round(float(gain[best]) / 1000, 1),
                      "coverage_after": round(float(node_len[covered].sum() / node_len.sum()), 4)})
        print(picks[-1])
    out = {"scenario": f"{'we' if weekend else 'wd'}_{hour:02d}", "coverage_before": round(float(base_share), 4),
           "new_stations": picks}
    pd.DataFrame(picks).to_parquet(path("processed") / "new_stations.parquet", index=False)
    (resolve("reports") / "new_stations.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    main()
