"""Congestion-aware fire-truck routing on the OSM drive graph (scipy Dijkstra).

Edge time for a scenario (hour, weekday/weekend):
    t = t0 * (1 + alpha * (ci * vc_at_ci1) ** beta)          (BPR)
where t0 = free-flow travel_time from OSMnx and ci = LightGBM-predicted congestion index.

Router.best_stations(lat, lon, hour, weekend) -> ETA from every station (one reverse Dijkstra)
Router.route(...)                              -> path of the fastest station
Router.isochrone(station, ...)                 -> nodes reachable within N minutes
"""
from dataclasses import dataclass
from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from src.config import load_config, resolve
from src.scraping.bma_opendata import load_fire_stations


def bpr_factor(ci: np.ndarray) -> np.ndarray:
    r = load_config()["routing"]
    return 1 + r["bpr_alpha"] * (np.asarray(ci, dtype=float) * r["vc_at_ci1"]) ** r["bpr_beta"]


def scenario_col(hour: int, weekend: bool) -> str:
    return f"ci_{'we' if weekend else 'wd'}_{hour:02d}"


@dataclass
class RouteResult:
    station_id: str
    station_name: str
    eta_s: float
    eta_freeflow_s: float
    length_m: float
    coords: list  # [(lat, lon), ...]


class Router:
    def __init__(self):
        cfg = load_config()
        self.nodes = pd.read_parquet(resolve(cfg["routing"]["nodes_file"]))
        self.idx = pd.Series(np.arange(len(self.nodes)), index=self.nodes["osmid"])
        edges = gpd.read_parquet(resolve(cfg["graph"]["edges_file"]),
                                 columns=["u", "v", "key", "length", "travel_time", "geometry"])
        ci_path = resolve(cfg["model"]["lightgbm"]["edge_ci_file"])
        if ci_path.exists():
            edges = edges.merge(pd.read_parquet(ci_path), on=["u", "v", "key"], how="left")
        edges["ui"] = self.idx.loc[edges["u"]].values
        edges["vi"] = self.idx.loc[edges["v"]].values
        self.edges = edges
        self.n = len(self.nodes)
        self.stations = load_fire_stations()
        self.stations["node"] = self.nearest_nodes(self.stations["lat"], self.stations["lon"])

    # ---------- graph helpers ----------
    def nearest_nodes(self, lats, lons) -> np.ndarray:
        from scipy.spatial import cKDTree
        if not hasattr(self, "_tree"):
            lat0 = np.deg2rad(13.75)
            self._kx = np.cos(lat0)
            self._tree = cKDTree(np.c_[self.nodes["x"] * self._kx, self.nodes["y"]])
        _, i = self._tree.query(np.c_[np.asarray(lons, float) * self._kx, np.asarray(lats, float)])
        return np.atleast_1d(i)

    def edge_times(self, hour: int | None, weekend: bool) -> np.ndarray:
        t0 = self.edges["travel_time"].to_numpy(float)
        if hour is None:
            return t0
        col = scenario_col(hour, weekend)
        if col not in self.edges:
            return t0
        return t0 * bpr_factor(self.edges[col].fillna(0).to_numpy())

    @lru_cache(maxsize=64)
    def matrix(self, hour: int | None, weekend: bool, reverse: bool = False) -> csr_matrix:
        t = self.edge_times(hour, weekend)
        df = pd.DataFrame({"a": self.edges["vi" if reverse else "ui"], "b": self.edges["ui" if reverse else "vi"],
                           "t": t, "e": np.arange(len(t))})
        df = df.sort_values("t").drop_duplicates(["a", "b"])  # parallel edges: keep fastest (csr would sum them)
        self._edge_of = getattr(self, "_edge_of", {})
        self._edge_of[(hour, weekend, reverse)] = df.set_index(["a", "b"])["e"]
        return csr_matrix((df["t"].to_numpy() + 1e-6, (df["a"], df["b"])), shape=(self.n, self.n))

    # ---------- queries ----------
    def best_stations(self, lat: float, lon: float, hour: int | None, weekend: bool) -> pd.DataFrame:
        target = int(self.nearest_nodes([lat], [lon])[0])
        dist, pred = dijkstra(self.matrix(hour, weekend, reverse=True), indices=target, return_predecessors=True)
        st = self.stations.copy()
        st["eta_s"] = dist[st["node"]]
        self._last = (target, pred, hour, weekend)
        return st.sort_values("eta_s").reset_index(drop=True)

    def route(self, lat: float, lon: float, hour: int | None, weekend: bool, rank: int = 0) -> RouteResult:
        ranked = self.best_stations(lat, lon, hour, weekend)
        s = ranked.iloc[rank]
        target, pred, *_ = self._last
        path = [int(s["node"])]
        while path[-1] != target and pred[path[-1]] >= 0:  # reverse-graph predecessor = next hop forward
            path.append(int(pred[path[-1]]))
        lookup = self._edge_of[(hour, weekend, True)]
        e_ids = [lookup[(b, a)] for a, b in zip(path, path[1:])]
        seg = self.edges.iloc[e_ids]
        coords = []
        for g in seg.geometry:
            coords += [(y, x) for x, y in g.coords]
        return RouteResult(s["station_id"], s["name"], float(s["eta_s"]),
                           float(seg["travel_time"].sum()), float(seg["length"].sum()), coords)

    def isochrone(self, station_id: str, hour: int | None, weekend: bool, minutes: float | None = None) -> pd.DataFrame:
        minutes = minutes or load_config()["routing"]["isochrone_minutes"]
        node = int(self.stations.set_index("station_id").loc[station_id, "node"])
        dist = dijkstra(self.matrix(hour, weekend), indices=node, limit=minutes * 60)
        ok = np.isfinite(dist)
        return self.nodes.loc[ok, ["osmid", "x", "y"]].assign(eta_s=dist[ok])

    def coverage(self, hour: int | None, weekend: bool) -> tuple[np.ndarray, np.ndarray]:
        """Per node: ETA from the nearest station and which station (multi-source Dijkstra)."""
        dist, _, src = dijkstra(self.matrix(hour, weekend), indices=self.stations["node"].to_numpy(),
                                min_only=True, return_predecessors=True)
        return dist, src
