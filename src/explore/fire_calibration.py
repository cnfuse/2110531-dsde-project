"""Probe — calibrate the router against official BMA response times + weight coverage by population.

Inputs (all from BMA open data, cached by src.explore.ckan):
  frd_604efab538e0e   monthly average time-to-scene of BMA fire trucks, FY2563–2566
  bkkpopulationdistric  registered population per district
  osrm_check.parquet    our free-flow ETA vs OSRM for 88 real fire events (src.explore.osrm_check)
Question: after calibrating our travel times, what does 10-minute coverage look like — by road length
and by *people*?
"""
import glob
import json

import numpy as np
import pandas as pd

from src.config import path
from src.explore.common import cache_dir

TURNOUT_MIN = 1.5     # assumed alarm → wheels-rolling time (not in any dataset; stated assumption)


def read_csv_any(f):
    for enc in ("utf-8-sig", "cp874"):
        try:
            return pd.read_csv(f, encoding=enc)
        except UnicodeDecodeError:
            continue


def official_response() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(cache_dir("ckan") / "frd_604efab538e0e" / "*.csv"))):
        d = read_csv_any(f)
        fy = f.rsplit(".", 2)[-2]
        tot = d[d.vehicle_month.astype(str).str.contains("รวม")]
        rows.append({"fiscal_year": int(fy), "fires": tot.vehicle_bvildingfivetime.iloc[0],
                     "avg_time_min": tot.vehicle_time.iloc[0], "avg_time2_min": tot.vehicle_averagetime.iloc[0],
                     "month_min": d.vehicle_time.iloc[:-1].min(), "month_max": d.vehicle_time.iloc[:-1].max()})
    return pd.DataFrame(rows)


def population() -> pd.Series:
    p = read_csv_any(cache_dir("ckan") / "bkkpopulationdistric" / "bangkok_population_separate_by_distric.csv")
    p = p.dropna(subset=["DISTRICT"])
    return p.set_index(p.DISTRICT.str.strip()).TOTAL.astype(float)


if __name__ == "__main__":
    off = official_response()
    osrm = pd.read_parquet(path("interim") / "explore" / "osrm_check.parquet")
    k = float(np.median(osrm.osrm_min / osrm.ours_min))
    res = {"official": off.to_dict("records"), "osrm_factor": round(k, 3), "turnout_min": TURNOUT_MIN}
    res["replay_median_eta_free_min"] = round(osrm.ours_min.median(), 2)
    res["replay_median_eta_calibrated_min"] = round(osrm.ours_min.median() * k + TURNOUT_MIN, 2)

    nodes = pd.read_parquet(path("processed") / "coverage_nodes.parquet")
    nd = pd.read_parquet(path("processed") / "nodes.parquet")
    edges = pd.read_parquet(path("processed") / "edges.parquet", columns=["u", "v", "length", "district"])
    # node → district via its edges (majority), road length per node = half of incident edges
    half = pd.concat([edges[["u", "length", "district"]].rename(columns={"u": "osmid"}),
                      edges[["v", "length", "district"]].rename(columns={"v": "osmid"})])
    half["length"] /= 2
    node_len = half.groupby("osmid").length.sum()
    node_d = half.groupby("osmid").district.agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
    df = nodes.set_index("osmid").join(node_len.rename("len")).join(node_d.rename("district"))
    pop = population()
    df["district"] = df.district.str.replace("^เขต", "", regex=True).str.strip()
    # people per metre of road within each district → each node carries pop share proportional to its road length
    dlen = df.groupby("district").len.sum()
    df["pop"] = df.len * df.district.map(pop / dlen)
    thr_raw = 10 * 60
    thr_cal = (10 - TURNOUT_MIN) / k * 60
    out = []
    for sc in ["free", "wd_08", "wd_17", "we_12"]:
        eta = df[f"eta_{sc}"]
        out.append({"scenario": sc,
                    "len_raw": round(df.len[eta <= thr_raw].sum() / df.len.sum(), 3),
                    "len_calibrated": round(df.len[eta <= thr_cal].sum() / df.len.sum(), 3),
                    "pop_raw": round(df["pop"][eta <= thr_raw].sum() / df["pop"].sum(), 3),
                    "pop_calibrated": round(df["pop"][eta <= thr_cal].sum() / df["pop"].sum(), 3)})
    res["coverage_10min"] = out
    res["districts_matched_population"] = int(df.district.isin(pop.index).groupby(df.district).first().sum())
    worst = df[df.district.isin(pop.index)].assign(ok=df.eta_wd_17 <= thr_cal).groupby("district").apply(
        lambda g: pd.Series({"people": pop[g.name], "share_ok": g["pop"][g.ok].sum() / g["pop"].sum()}))
    worst["people_not_covered"] = (worst.people * (1 - worst.share_ok)).round(-3)
    res["most_people_not_covered_wd17"] = worst.nlargest(6, "people_not_covered").round(3).reset_index().to_dict("records")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
