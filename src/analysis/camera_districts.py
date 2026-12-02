"""Camera → Bangkok district (เขต) by point-in-polygon on the OSM district boundaries.

Cameras that fall just outside every polygon (on a boundary road / river) get the nearest district.
Cross-checks the hand-made annotations/camera_districts.csv and writes:
  data/processed/camera_districts.parquet   camera_id, district, district_en, method, dist_to_boundary_m
  reports/camera_districts.md               cameras per district + disagreements with the annotation
  reports/camera_districts_map.html         Folium map (district polygons + cameras)
"""
import folium
import geopandas as gpd
import pandas as pd

from src.config import ROOT, load_config, path, resolve

UTM = 32647
NEAR_EDGE_M = 100     # closer than this to a district boundary → flag as ambiguous


def camera_districts() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    cfg = load_config()
    dist = gpd.read_file(resolve(cfg["osm"]["districts_file"])).to_crs(UTM)[["district", "name_en", "geometry"]]
    info = pd.read_csv(ROOT / "data" / "raw" / "download" / "cctv_info.csv")
    cams = gpd.GeoDataFrame(info[["camera_id", "location", "latitude", "longitude"]],
                            geometry=gpd.points_from_xy(info.longitude, info.latitude), crs=4326).to_crs(UTM)
    j = gpd.sjoin(cams, dist, how="left", predicate="within").drop(columns="index_right")
    j["method"] = "within"
    miss = j.district.isna()
    if miss.any():
        near = gpd.sjoin_nearest(cams[miss.values], dist, how="left").drop(columns="index_right")
        j.loc[miss, ["district", "name_en"]] = near[["district", "name_en"]].values
        j.loc[miss, "method"] = "nearest"
    j = j[~j.camera_id.duplicated()]
    edges = dist.boundary.union_all()
    j["dist_to_boundary_m"] = j.geometry.distance(edges).round(0)
    return j.rename(columns={"name_en": "district_en"}), dist


if __name__ == "__main__":
    cams, dist = camera_districts()
    out = cams[["camera_id", "district", "district_en", "method", "dist_to_boundary_m", "latitude", "longitude"]]
    out.to_parquet(path("processed") / "camera_districts.parquet", index=False)

    ann = pd.read_csv(ROOT / "annotations" / "camera_districts.csv", encoding="utf-8-sig")[["camera_id", "district"]]
    cmp = out.merge(ann.rename(columns={"district": "annotated"}), on="camera_id", how="left")
    diff = cmp[cmp.annotated.notna() & (cmp.district != cmp.annotated)]
    counts = out.groupby(["district", "district_en"]).size().sort_values(ascending=False).rename("cameras")

    lines = ["# กล้อง CCTV → เขต", "",
             f"กล้อง {len(out)} ตัว อยู่ใน **{out.district.nunique()} / {len(dist)} เขต** "
             f"(point-in-polygon บนขอบเขต OSM; นอก polygon → เขตใกล้สุด {int((out.method == 'nearest').sum())} ตัว; "
             f"ห่างเส้นแบ่งเขต < {NEAR_EDGE_M} ม. {int((out.dist_to_boundary_m < NEAR_EDGE_M).sum())} ตัว)", "",
             f"ตรงกับ `annotations/camera_districts.csv`: {len(cmp) - len(diff)} / {cmp.annotated.notna().sum()} ตัว", "",
             "## จำนวนกล้องต่อเขต", "", "| เขต | district | กล้อง |", "|---|---|---|"]
    lines += [f"| {d} | {e} | {n} |" for (d, e), n in counts.items()]
    no_cam = sorted(set(dist.district) - set(out.district))
    lines += ["", f"**เขตที่ไม่มีกล้องเลย ({len(no_cam)}):** " + ", ".join(no_cam)]
    if len(diff):
        lines += ["", "## ไม่ตรงกับ annotation (ตรวจด้วยตา)", "",
                  "| camera_id | polygon | annotation | ห่างเส้นแบ่งเขต (ม.) |", "|---|---|---|---|"]
        lines += [f"| {r.camera_id} | {r.district} | {r.annotated} | {r.dist_to_boundary_m:.0f} |" for r in diff.itertuples()]
    (ROOT / "reports" / "camera_districts.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    m = folium.Map(location=[13.75, 100.55], zoom_start=11)
    dw = dist.to_crs(4326).merge(counts.reset_index()[["district", "cameras"]], on="district", how="left").fillna({"cameras": 0})
    folium.Choropleth(dw, data=dw, columns=["district", "cameras"], key_on="feature.properties.district",
                      fill_color="YlOrRd", fill_opacity=0.5, line_weight=1, legend_name="cameras per district").add_to(m)
    folium.GeoJson(dw, style_function=lambda f: {"fillOpacity": 0, "weight": 0},
                   tooltip=folium.GeoJsonTooltip(["district", "name_en", "cameras"])).add_to(m)
    for r in out.itertuples():
        bad = r.camera_id in set(diff.camera_id)
        folium.CircleMarker([r.latitude, r.longitude], radius=4, color="red" if bad else "#1f4e79", fill=True,
                            tooltip=f"#{r.camera_id} · {r.district}").add_to(m)
    m.save(ROOT / "reports" / "camera_districts_map.html")
    print(f"{len(out)} cameras, {out.district.nunique()} districts, nearest={int((out.method == 'nearest').sum())}, "
          f"mismatch vs annotation={len(diff)}")
    print(counts.head(10).to_string())
