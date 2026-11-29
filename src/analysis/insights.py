"""Replay the real fire events (news) through the router at every hour -> reports/insights.json.

Per event x scenario: best station, ETA under congestion vs free flow, whether traffic changes the station.
"""
import json

import pandas as pd

from src.config import load_config, path, resolve
from src.routing.router import Router


def main():
    h0, h1 = load_config()["routing"]["hours"]
    r = Router()
    ev = pd.read_parquet(path("processed") / "fire_events.parquet").dropna(subset=["lat"])
    rows = []
    for e in ev.itertuples():
        free = r.best_stations(e.lat, e.lon, None, False).iloc[0]
        for weekend in (False, True):
            for h in range(h0, h1 + 1):
                b = r.best_stations(e.lat, e.lon, h, weekend).iloc[0]
                rows.append({"district": e.district, "date": e.date, "hour": h, "is_weekend": weekend,
                             "station": b["station_id"], "eta_s": b["eta_s"],
                             "free_station": free["station_id"], "free_eta_s": free["eta_s"]})
    df = pd.DataFrame(rows)
    df["delay_s"] = df["eta_s"] - df["free_eta_s"]
    df["station_changed"] = df["station"] != df["free_station"]
    df.to_parquet(path("processed") / "event_replay.parquet", index=False)

    wd = df[~df.is_weekend]
    by_h = wd.groupby("hour").agg(median_eta_min=("eta_s", lambda s: s.median() / 60),
                                  over_10min=("eta_s", lambda s: (s > 600).mean()),
                                  station_changed=("station_changed", "mean"))
    cov = pd.read_parquet(resolve(load_config()["routing"]["coverage_summary_file"])).set_index("scenario")
    covd = pd.read_parquet(resolve(load_config()["routing"]["coverage_summary_file"]).with_name("coverage_district.parquet"))
    worst = covd[covd.scenario == "wd_17"].nsmallest(5, "share_len_10min")
    out = {
        "events": int(len(ev)),
        "free_flow_median_eta_min": round(df.drop_duplicates(["district", "date"])["free_eta_s"].median() / 60, 2),
        "weekday_by_hour": by_h.round(3).reset_index().to_dict("records"),
        "worst_hour_weekday": int(by_h["median_eta_min"].idxmax()),
        "max_delay_min_weekday": round(wd["delay_s"].max() / 60, 2),
        "share_event_hours_station_changed_weekday": round(float(wd["station_changed"].mean()), 3),
        "coverage_10min": {"free": round(cov.loc["free", "share_len_10min"], 3),
                           "weekday_worst": round(cov.filter(like="wd_", axis=0)["share_len_10min"].min(), 3),
                           "weekday_worst_hour": cov.filter(like="wd_", axis=0)["share_len_10min"].idxmin()},
        "worst_districts_wd17": worst[["district", "share_len_10min", "median_eta_s"]].round(3).to_dict("records"),
    }
    (resolve("reports") / "insights.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
