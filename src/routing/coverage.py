"""City-wide fire-station coverage per scenario (hour x weekday/weekend) + free flow.

For every graph node: ETA from the nearest station under congestion (multi-source Dijkstra).
Outputs:
  coverage_nodes.parquet    node x scenario: eta_s, station_id  (only nodes, compact dtypes)
  coverage_summary.parquet  scenario: share of road length reachable within 5/8/10/15 min, per district too
"""
import numpy as np
import pandas as pd

from src.config import load_config, resolve
from src.routing.router import Router

THRESHOLDS_MIN = [5, 8, 10, 15]


def main():
    cfg = load_config()
    r = Router()
    h0, h1 = cfg["routing"]["hours"]
    scenarios = [("free", None, False)] + [(f"{'we' if we else 'wd'}_{h:02d}", h, we)
                                           for we in (False, True) for h in range(h0, h1 + 1)]

    # road length attributed to each node (half of every incident edge) for length-weighted shares
    e = r.edges
    node_len = np.bincount(e["ui"], e["length"] / 2, r.n) + np.bincount(e["vi"], e["length"] / 2, r.n)
    import geopandas as gpd
    from src.scraping.osm import fetch_districts
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(r.nodes.x, r.nodes.y), crs=4326)
    node_district = gpd.sjoin(pts, fetch_districts()[["district", "geometry"]], how="left",
                              predicate="within").groupby(level=0)["district"].first().reindex(range(r.n)).values

    cols, summary = {}, []
    st_ids = r.stations["station_id"].to_numpy()
    node_to_station = dict(zip(r.stations["node"], st_ids))
    district_frames = []
    for name, hour, weekend in scenarios:
        dist, src = r.coverage(hour, weekend)  # src = graph node of the nearest station, -1 if unreachable
        cols[f"eta_{name}"] = np.where(np.isfinite(dist), dist, np.nan).astype("float32")
        cols[f"station_{name}"] = pd.Categorical(pd.Series(src).map(node_to_station), categories=st_ids)
        d = pd.DataFrame({"eta": dist, "len": node_len, "district": node_district})
        d = d[np.isfinite(d.eta) & d.district.notna()]
        row = {"scenario": name, "hour": hour, "is_weekend": weekend,
               "median_eta_s": float(np.median(d.eta)), "p90_eta_s": float(np.quantile(d.eta, 0.9))}
        for t in THRESHOLDS_MIN:
            row[f"share_len_{t}min"] = float(d.len[d.eta <= t * 60].sum() / d.len.sum())
        summary.append(row)
        dist_rows = d.assign(ok10=d.eta <= 600).groupby("district").apply(
            lambda g: pd.Series({"share_len_10min": g.len[g.ok10].sum() / g.len.sum(),
                                 "median_eta_s": g.eta.median()}), include_groups=False).reset_index()
        dist_rows["scenario"] = name
        district_frames.append(dist_rows)
        print(f"{name:6s} median {row['median_eta_s']/60:5.1f} min  10-min coverage {row['share_len_10min']:.1%}")

    nodes = pd.concat([r.nodes[["osmid"]].reset_index(drop=True), pd.DataFrame(cols)], axis=1)
    nodes.to_parquet(resolve(cfg["routing"]["coverage_file"]), index=False)
    pd.DataFrame(summary).to_parquet(resolve(cfg["routing"]["coverage_summary_file"]), index=False)
    pd.concat(district_frames).to_parquet(resolve(cfg["routing"]["coverage_summary_file"]).with_name("coverage_district.parquet"),
                         index=False)


if __name__ == "__main__":
    main()
