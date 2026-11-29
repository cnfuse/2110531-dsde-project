"""Road graph features + camera-to-edge snapping (idempotent).

Outputs:
  data/processed/edges.parquet         directed edges (u, v, key) with road features and betweenness
  data/processed/camera_edges.parquet  each camera -> nearest main-road edge
"""
import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

from src.config import load_config, path, resolve
from src.scraping.osm import fetch_districts, fetch_graph

HIGHWAY_RANK = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
                "living_street", "service"]


def _first(x):
    return x[0] if isinstance(x, list) else x


def _to_float(x):
    x = _first(x)
    try:
        return float(str(x).split()[0])
    except (TypeError, ValueError):
        return np.nan


def edge_betweenness(G, k: int) -> pd.Series:
    """Approximate edge betweenness on travel time, computed on the simple DiGraph (fastest parallel edge)."""
    D = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        if not D.has_edge(u, v) or d["travel_time"] < D[u][v]["travel_time"]:
            D.add_edge(u, v, travel_time=d["travel_time"])
    bc = nx.edge_betweenness_centrality(D, k=k, weight="travel_time", normalized=True, seed=42)
    return pd.Series(bc)


def build_edges(force: bool = False) -> gpd.GeoDataFrame:
    cfg = load_config()["graph"]
    out = resolve(cfg["edges_file"])
    if out.exists() and not force:
        return gpd.read_parquet(out)

    G = fetch_graph()
    edges = ox.graph_to_gdfs(G, nodes=False).reset_index()
    edges["highway"] = edges["highway"].map(_first).str.replace("_link", "", regex=False)
    edges["is_link"] = ox.graph_to_gdfs(G, nodes=False)["highway"].map(_first).str.endswith("_link").values
    edges["highway_rank"] = edges["highway"].map({h: i for i, h in enumerate(HIGHWAY_RANK)}).fillna(len(HIGHWAY_RANK))
    edges["lanes"] = edges.get("lanes", pd.Series(np.nan, index=edges.index)).map(_to_float)
    edges["lanes_missing"] = edges["lanes"].isna()
    edges["lanes"] = edges["lanes"].fillna(edges.groupby("highway")["lanes"].transform("median")).fillna(1.0)
    edges["oneway"] = edges["oneway"].astype(bool)
    edges["bridge"] = edges.get("bridge", pd.Series(None, index=edges.index)).notna()

    bc = edge_betweenness(G, cfg["betweenness_k"])
    edges["betweenness"] = [bc.get((u, v), 0.0) for u, v in zip(edges["u"], edges["v"])]

    # location features
    c = edges.to_crs(32647).geometry.centroid.to_crs(4326)
    edges["lat"], edges["lon"] = c.y, c.x
    center = load_config()["study_area"]
    edges["dist_center_km"] = ox.distance.great_circle(edges["lat"], edges["lon"],
                                                       center["center_lat"], center["center_lon"]) / 1000
    districts = fetch_districts()[["district", "geometry"]]
    pts = gpd.GeoDataFrame(edges[["u", "v", "key"]], geometry=c, crs=4326)
    edges["district"] = gpd.sjoin(pts, districts, how="left", predicate="within") \
        .drop_duplicates(["u", "v", "key"])["district"].values

    keep = ["u", "v", "key", "osmid", "name", "highway", "is_link", "highway_rank", "lanes", "lanes_missing",
            "oneway", "bridge", "length", "speed_kph", "travel_time", "betweenness", "lat", "lon",
            "dist_center_km", "district", "geometry"]
    edges = edges[keep].copy()
    edges["osmid"] = edges["osmid"].map(lambda x: str(x))
    edges["name"] = edges["name"].map(lambda x: x if not isinstance(x, list) else "/".join(map(str, x)))
    edges.to_parquet(out, index=False)
    return edges


def build_nodes(force: bool = False) -> pd.DataFrame:
    out = resolve(load_config()["routing"]["nodes_file"])
    if out.exists() and not force:
        return pd.read_parquet(out)
    nodes = ox.graph_to_gdfs(fetch_graph(), edges=False).reset_index()[["osmid", "x", "y"]]
    nodes.to_parquet(out, index=False)
    return nodes


def snap_cameras(edges: gpd.GeoDataFrame) -> pd.DataFrame:
    cfg = load_config()["graph"]
    cams = pd.read_parquet(path("processed") / "cameras.parquet")
    main = edges[edges["highway"].isin({h.replace("_link", "") for h in cfg["camera_highways"]})].to_crs(32647)
    pts = gpd.GeoDataFrame(cams, geometry=gpd.points_from_xy(cams.longitude, cams.latitude), crs=4326).to_crs(32647)
    snapped = gpd.sjoin_nearest(pts, main[["u", "v", "key", "name", "highway", "lanes", "geometry"]],
                                how="left", distance_col="snap_dist_m")
    # two directions of the same road tie on distance: keep the first, the direction is unknown from the image
    snapped = snapped.sort_values("snap_dist_m").drop_duplicates("camera_id")
    snapped["snap_ok"] = snapped["snap_dist_m"] <= cfg["camera_max_snap_m"]
    out = snapped[["camera_id", "u", "v", "key", "name", "highway", "lanes", "snap_dist_m", "snap_ok"]] \
        .rename(columns={"name": "road_name"}).sort_values("camera_id")
    out.to_parquet(resolve(cfg["camera_edges_file"]), index=False)
    return out


if __name__ == "__main__":
    e = build_edges()
    print("edges:", len(e), "nodes:", len(build_nodes()))
    print(e.highway.value_counts().head(10))
    ce = snap_cameras(e)
    print(ce.snap_dist_m.describe().round(1))
    print("cameras snapped within limit:", ce.snap_ok.sum(), "/", len(ce))
    print(ce.highway.value_counts())
