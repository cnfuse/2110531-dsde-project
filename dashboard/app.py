"""BI dashboard — Bangkok fire-truck routing from CCTV traffic.

    streamlit run dashboard/app.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.config import load_config, path, resolve

st.set_page_config(page_title="BKK Fire Routing", page_icon="🚒", layout="wide")
CFG = load_config()
H0, H1 = CFG["routing"]["hours"]
BLUE, ORANGE, RED, GREEN = "#2a78d6", "#eb6834", "#d03b3b", "#0ca30c"
CENTER = [CFG["study_area"]["center_lat"], CFG["study_area"]["center_lon"]]


# ---------------- data ----------------
@st.cache_data
def load_tables():
    P = path("processed")
    t = {
        "cameras": pd.read_parquet(P / "cameras.parquet"),
        "hourly": pd.read_parquet(resolve(CFG["analysis"]["camera_hourly_file"])),
        "events": pd.read_parquet(P / "fire_events.parquet"),
        "cov": pd.read_parquet(resolve(CFG["routing"]["coverage_summary_file"])),
        "cov_d": pd.read_parquet(resolve(CFG["routing"]["coverage_summary_file"]).with_name("coverage_district.parquet")),
        "clusters": pd.read_parquet(P / "camera_clusters.parquet"),
    }
    t["cv"] = pd.read_csv(resolve(CFG["model"]["lightgbm"]["cv_file"]))
    t["imp"] = pd.read_csv(resolve(CFG["model"]["lightgbm"]["cv_file"]).with_name("lgbm_importance.csv"), index_col=0)
    t["summary"] = json.loads((ROOT / "reports" / "analysis_summary.json").read_text())
    return t


@st.cache_data
def load_districts():
    from src.scraping.osm import fetch_districts
    d = fetch_districts()[["district", "name_en", "geometry"]]
    d["geometry"] = d.geometry.simplify(0.0005)
    return d


@st.cache_resource(show_spinner="กำลังโหลดกราฟถนน (ครั้งแรก ~30 วินาที)…")
def load_router():
    from src.routing.router import Router
    return Router()


T = load_tables()
model_name = T["hourly"]["model"].iloc[0]


def ci_color(ci: float) -> str:
    stops = [(0.0, "#cde2fb"), (0.4, "#86b6ef"), (0.7, "#2a78d6"), (0.9, "#eda100"), (1.05, "#d03b3b")]
    col = stops[0][1]
    for s, c in stops:
        if ci >= s:
            col = c
    return col


def fmt_min(s: float) -> str:
    return "—" if not np.isfinite(s) else f"{s / 60:.1f} นาที"


# ---------------- sidebar ----------------
st.sidebar.title("🚒 BKK Fire Routing")
hour = st.sidebar.slider("ชั่วโมง", H0, H1, 18)
weekend = st.sidebar.radio("วัน", ["วันธรรมดา", "เสาร์–อาทิตย์"], horizontal=True) == "เสาร์–อาทิตย์"
st.sidebar.caption(f"ข้อมูล CCTV 25–31 ส.ค. 2026 · 06:00–21:00 · โมเดลตรวจจับ: `{model_name}`")
if "coco" in model_name:
    st.sidebar.warning("ใช้ผลตรวจจับ baseline (YOLO COCO) — จะแทนที่ด้วยโมเดล fine-tune เมื่อรัน Colab เสร็จ")

tab_over, tab_route, tab_cov, tab_fire, tab_model = st.tabs(
    ["📊 ภาพรวมการจราจร", "🧭 แนะนำเส้นทาง", "🗺️ ความครอบคลุม 10 นาที", "🔥 เหตุไฟไหม้จริง", "🧪 โมเดล"])

# ---------------- overview ----------------
with tab_over:
    h = T["hourly"]
    sel = h[(h.hour == hour) & (h.is_weekend == weekend)]
    cam_now = sel.groupby(["camera_id", "location", "latitude", "longitude"], as_index=False)[["ci", "pcu", "n_total"]].mean()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("กล้อง", f"{h.camera_id.nunique()}")
    c2.metric("Congestion index เฉลี่ย", f"{cam_now.ci.mean():.2f}")
    c3.metric("รถ/ภาพ เฉลี่ย", f"{cam_now.n_total.mean():.1f}")
    prof = T["summary"]["hourly"]["weekend" if weekend else "weekday"]
    c4.metric("ชั่วโมงติดสุด", f"{prof['peak_hour']:02d}:00")

    left, right = st.columns([3, 2])
    with left:
        m = folium.Map(CENTER, zoom_start=12, tiles="cartodbpositron")
        for r in cam_now.itertuples():
            folium.CircleMarker([r.latitude, r.longitude], radius=5 + 6 * min(r.ci, 1.2), color="#ffffff", weight=1,
                                fill=True, fill_color=ci_color(r.ci), fill_opacity=0.9,
                                tooltip=f"#{r.camera_id} {r.location}<br>CI {r.ci:.2f} · PCU {r.pcu:.1f}").add_to(m)
        st_folium(m, height=520, use_container_width=True, returned_objects=[], key="over_map")
        st.caption("ขนาด/สี = congestion index (1 = ระดับชั่วโมงเร่งด่วนปกติของกล้องนั้น)")
    with right:
        prof_df = h.groupby(["hour", "is_weekend"])["ci"].mean().unstack()
        prof_df.columns = ["วันธรรมดา", "เสาร์–อาทิตย์"]
        st.markdown("**Congestion index รายชั่วโมง**")
        st.line_chart(prof_df, color=[BLUE, ORANGE], height=230)
        st.markdown("**กล้องที่ติดที่สุดตอนนี้**")
        st.dataframe(cam_now.nlargest(8, "ci")[["camera_id", "location", "ci", "n_total"]].round(2),
                     hide_index=True, width="stretch")

    st.subheader("รูปแบบตามเวลา / พื้นที่")
    f = ROOT / "reports" / "figures"
    a, b = st.columns(2)
    a.image(str(f / "03_profile_clusters.png"))
    b.image(str(f / "04_rain_effect.png"))

# ---------------- routing ----------------
with tab_route:
    st.markdown("คลิกบนแผนที่เพื่อกำหนดจุดเกิดเหตุ หรือเลือกจากเหตุไฟไหม้จริงในข่าว")
    ev = T["events"].sort_values("published", ascending=False)
    pick = st.selectbox("เหตุไฟไหม้จากข่าว (ตำแหน่ง = กลางเขต)", ["— คลิกเลือกบนแผนที่ —"] +
                        [f"{r.date} · เขต{r.district} · {r.title[:60]}" for r in ev.itertuples()])
    if "incident" not in st.session_state:
        st.session_state.incident = (13.7466, 100.5393)  # Ratchaprasong
    if pick != "— คลิกเลือกบนแผนที่ —":
        r0 = ev.iloc[[f"{r.date} · เขต{r.district} · {r.title[:60]}" for r in ev.itertuples()].index(pick)]
        st.session_state.incident = (r0.lat, r0.lon)

    router = load_router()
    lat, lon = st.session_state.incident
    ranked = router.best_stations(lat, lon, hour, weekend)
    free = router.best_stations(lat, lon, None, False).set_index("station_id")["eta_s"]
    best = router.route(lat, lon, hour, weekend)
    fb = router.route(lat, lon, None, False)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("สถานีที่เร็วที่สุด", best.station_name.replace("สถานีดับเพลิงและกู้ภัย", ""))
    k2.metric("ETA (รถติด)", fmt_min(best.eta_s), f"+{(best.eta_s - best.eta_freeflow_s) / 60:.1f} นาที จากถนนโล่ง",
              delta_color="inverse")
    k3.metric("ระยะทาง", f"{best.length_m / 1000:.1f} กม.")
    same = fb.station_id == best.station_id
    k4.metric("สถานีเดียวกับตอนถนนโล่ง?", "ใช่" if same else "ไม่ — เปลี่ยนสถานี",
              None if same else fb.station_name.replace("สถานีดับเพลิงและกู้ภัย", ""))

    left, right = st.columns([3, 2])
    with left:
        m = folium.Map([lat, lon], zoom_start=13, tiles="cartodbpositron")
        if not same:
            folium.PolyLine(fb.coords, color="#8a8984", weight=4, dash_array="6 6",
                            tooltip=f"เส้นทางตอนถนนโล่ง: {fb.station_name}").add_to(m)
        folium.PolyLine(best.coords, color=RED, weight=5, tooltip=f"{best.station_name} · {fmt_min(best.eta_s)}").add_to(m)
        for r in ranked.head(5).itertuples():
            folium.Marker([r.lat, r.lon], tooltip=f"{r.name} · {fmt_min(r.eta_s)}",
                          icon=folium.Icon(color="red" if r.station_id == best.station_id else "gray", icon="fire",
                                           prefix="fa")).add_to(m)
        folium.Marker([lat, lon], tooltip="จุดเกิดเหตุ", icon=folium.Icon(color="orange", icon="exclamation",
                                                                        prefix="fa")).add_to(m)
        out = st_folium(m, height=540, use_container_width=True, returned_objects=["last_clicked"], key="route_map")
        if out and out.get("last_clicked"):
            c = out["last_clicked"]
            if (round(c["lat"], 5), round(c["lng"], 5)) != (round(lat, 5), round(lon, 5)):
                st.session_state.incident = (c["lat"], c["lng"])
                st.rerun()
    with right:
        tbl = ranked.head(8).assign(
            สถานี=lambda d: d.name.str.replace("สถานีดับเพลิงและกู้ภัย", ""),
            ETA_รถติด=lambda d: (d.eta_s / 60).round(1),
            ETA_ถนนโล่ง=lambda d: (d.station_id.map(free) / 60).round(1))
        st.markdown(f"**สถานีที่ใกล้ที่สุด (เวลา) — {hour:02d}:00 {'เสาร์–อาทิตย์' if weekend else 'วันธรรมดา'}**")
        st.dataframe(tbl[["สถานี", "ETA_รถติด", "ETA_ถนนโล่ง"]], hide_index=True, width="stretch")
        etas = pd.DataFrame({f"{hh:02d}": [router.best_stations(lat, lon, hh, weekend).eta_s.iloc[0] / 60]
                             for hh in range(H0, H1 + 1)}).T.rename(columns={0: "ETA (นาที)"})
        st.markdown("**ETA ของสถานีที่ดีที่สุด ตลอดวัน**")
        st.bar_chart(etas, color=BLUE, height=220)

# ---------------- coverage ----------------
with tab_cov:
    cov = T["cov"]
    sc = f"{'we' if weekend else 'wd'}_{hour:02d}"
    now, freeflow = cov.set_index("scenario").loc[sc], cov.set_index("scenario").loc["free"]
    k1, k2, k3 = st.columns(3)
    k1.metric("ถนนที่รถดับเพลิงถึงใน 10 นาที", f"{now.share_len_10min:.0%}",
              f"{(now.share_len_10min - freeflow.share_len_10min) * 100:.0f} pt จากถนนโล่ง")
    k2.metric("ETA มัธยฐาน", fmt_min(now.median_eta_s))
    k3.metric("ETA P90", fmt_min(now.p90_eta_s))

    ns = json.loads((ROOT / "reports" / "new_stations.json").read_text())
    new_st = pd.DataFrame(ns["new_stations"])
    show_new = st.toggle(f"แสดงสถานีใหม่ที่เสนอ (greedy, {ns['scenario']}): ครอบคลุม "
                         f"{ns['coverage_before']:.0%} → {new_st.coverage_after.iloc[-1]:.0%} ด้วย {len(new_st)} สถานี",
                         value=True)

    left, right = st.columns([3, 2])
    with left:
        cd = T["cov_d"][T["cov_d"].scenario == sc]
        gdf = load_districts().merge(cd, on="district")
        m = folium.Map(CENTER, zoom_start=11, tiles="cartodbpositron")
        folium.Choropleth(gdf.__geo_interface__, data=gdf, columns=["district", "share_len_10min"],
                          key_on="feature.properties.district", fill_color="RdYlGn", fill_opacity=0.65,
                          line_opacity=0.3, bins=[0, 0.4, 0.6, 0.8, 0.9, 1.0001],
                          legend_name="สัดส่วนถนนที่ถึงใน 10 นาที").add_to(m)
        folium.GeoJson(gdf, style_function=lambda f: {"fillOpacity": 0, "weight": 0},
                       tooltip=folium.GeoJsonTooltip(["district", "share_len_10min", "median_eta_s"],
                                                     aliases=["เขต", "ถึงใน 10 นาที", "ETA มัธยฐาน (วิ)"],
                                                     localize=True)).add_to(m)
        for r in load_router().stations.itertuples():
            folium.CircleMarker([r.lat, r.lon], radius=3, color=RED, fill=True, tooltip=r.name).add_to(m)
        if show_new:
            for r in new_st.itertuples():
                folium.Marker([r.lat, r.lon], tooltip=f"สถานีใหม่ที่เสนอ #{r.rank} · เขต{r.district} · "
                              f"+{r.added_road_km:.0f} กม. ถนนที่ถึงใน 10 นาที",
                              icon=folium.Icon(color="green", icon="plus", prefix="fa")).add_to(m)
        st_folium(m, height=540, use_container_width=True, returned_objects=[], key="cov_map")
    with right:
        c = cov[cov.hour.notna()].copy()
        c["hour"] = c.hour.astype(int)
        ch = c.pivot(index="hour", columns="is_weekend", values="share_len_10min") * 100
        ch.columns = ["วันธรรมดา", "เสาร์–อาทิตย์"]
        st.markdown(f"**% ถนนที่ถึงใน 10 นาที (ถนนโล่ง = {freeflow.share_len_10min:.0%})**")
        st.line_chart(ch, color=[BLUE, ORANGE], height=250)
        worst = cd.nsmallest(8, "share_len_10min").assign(
            ถึงใน10นาที=lambda d: (d.share_len_10min * 100).round(0).astype(int).astype(str) + "%",
            ETA_มัธยฐาน=lambda d: (d.median_eta_s / 60).round(1))
        st.markdown("**เขตที่เสี่ยงที่สุด (ครอบคลุมน้อย)**")
        st.dataframe(worst[["district", "ถึงใน10นาที", "ETA_มัธยฐาน"]], hide_index=True, width="stretch")

# ---------------- fire events ----------------
with tab_fire:
    ev = T["events"].copy()
    ev["month"] = pd.to_datetime(ev["date"]).dt.to_period("M").astype(str)
    left, right = st.columns([3, 2])
    with left:
        m = folium.Map(CENTER, zoom_start=11, tiles="cartodbpositron")
        for r in ev.dropna(subset=["lat"]).itertuples():
            folium.CircleMarker([r.lat + np.random.uniform(-.004, .004), r.lon + np.random.uniform(-.004, .004)],
                                radius=5, color=ORANGE, fill=True, fill_opacity=0.7,
                                tooltip=f"{r.date} · เขต{r.district}<br>{r.title[:90]}").add_to(m)
        st_folium(m, height=520, use_container_width=True, returned_objects=[], key="fire_map")
        st.caption("ตำแหน่ง = จุดกลางเขต (ข่าวระบุแค่เขต) + jitter เล็กน้อยกันทับกัน")
    with right:
        st.metric("เหตุไฟไหม้จากข่าว (ม.ค.–พ.ย. 2569)", len(ev))
        st.bar_chart(ev.groupby("month").size().rename("เหตุ"), color=ORANGE, height=220)
        st.dataframe(ev.district.value_counts().head(10).rename("เหตุ"), width="stretch")

# ---------------- model ----------------
with tab_model:
    st.markdown("**LightGBM: ทำนาย congestion index ของถนนที่ไม่มีกล้อง** — ประเมินแบบ GroupKFold ตามกล้อง "
                "(ทุกคะแนนมาจากกล้องที่โมเดลไม่เคยเห็น)")
    cvs = T["cv"].groupby("model")[["MAE", "R2"]].agg(["mean", "std"]).round(3)
    cvs.columns = [f"{a} {b}" for a, b in cvs.columns]
    a, b = st.columns(2)
    a.dataframe(cvs.sort_values("MAE mean"), width="stretch")
    b.bar_chart(T["imp"]["gain"].sort_values(), horizontal=True, color=BLUE, height=320)
    f = ROOT / "reports" / "figures"
    a, b = st.columns(2)
    a.image(str(f / "01_hourly_profile.png"))
    b.image(str(f / "05_vehicle_mix.png"))
    st.image(str(f / "02_heatmap_camera_hour.png"), width=600)
