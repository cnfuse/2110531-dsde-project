"""Source 1 — OpenStreetMap via OSMnx/Overpass: Bangkok drive network + fire stations.

Cached under data/raw/api_cache/osm/; nothing is downloaded if the files already exist.
"""
import geopandas as gpd
import osmnx as ox

from src.config import load_config, resolve


def fetch_graph(force: bool = False):
    cfg = load_config()
    out = resolve(cfg["osm"]["graph_file"])
    if out.exists() and not force:
        return ox.load_graphml(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    G = ox.graph_from_place(cfg["study_area"]["place"], network_type=cfg["osm"]["network_type"])
    G = ox.add_edge_speeds(G)          # km/h, imputed per highway type when maxspeed missing
    G = ox.add_edge_travel_times(G)    # seconds, free-flow
    ox.save_graphml(G, out)
    return G


def fetch_fire_stations(force: bool = False) -> gpd.GeoDataFrame:
    cfg = load_config()
    out = resolve(cfg["osm"]["fire_stations_file"])
    if out.exists() and not force:
        return gpd.read_file(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    gdf = ox.features_from_place(cfg["study_area"]["place"], tags={"amenity": "fire_station"})
    gdf = gdf.reset_index()
    # polygons (station compounds) -> representative point
    gdf["geometry"] = gdf.geometry.representative_point()
    keep = [c for c in ["element", "id", "name", "name:en", "name:th", "operator", "addr:district", "geometry"]
            if c in gdf.columns]
    gdf = gdf[keep].set_crs(4326, allow_override=True)
    gdf.to_file(out, driver="GeoJSON")
    return gdf


def fetch_districts(force: bool = False) -> gpd.GeoDataFrame:
    """The 50 Bangkok districts (เขต), OSM admin_level=6."""
    cfg = load_config()
    out = resolve(cfg["osm"]["districts_file"])
    if out.exists() and not force:
        return gpd.read_file(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    gdf = ox.features_from_place(cfg["study_area"]["place"], tags={"boundary": "administrative", "admin_level": "6"})
    gdf = gdf.reset_index()
    # the query also returns neighbouring provinces' amphoe and Bangkok itself; Bangkok districts are "เขต..."
    gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"]) & gdf["name"].str.startswith("เขต", na=False)]
    gdf = gdf[["id", "name", "name:en", "geometry"]].rename(columns={"name:en": "name_en"})
    gdf["district"] = gdf["name"].str.replace(r"^เขต\s*", "", regex=True)
    gdf.to_file(out, driver="GeoJSON")
    return gdf


if __name__ == "__main__":
    print("districts:", len(fetch_districts()))
    st = fetch_fire_stations()
    print("fire stations:", len(st))
    G = fetch_graph()
    print("graph:", G.number_of_nodes(), "nodes", G.number_of_edges(), "edges")
