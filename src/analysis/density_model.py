"""LightGBM: predict the congestion index (CI) of road edges that have no camera.

Train rows = camera-hours (camera features come from the edge it is snapped to).
Validation = GroupKFold by camera, so every score is on cameras the model never saw.
Baselines: global mean, mean by hour, mean by (hour, weekend, highway).
Prediction: every edge x hour (06-20) x {weekday, weekend}, dry weather -> edge_ci.parquet (wide).
"""
import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

from src.config import load_config, path, resolve

EDGE_FEATURES = ["highway_rank", "is_link", "lanes", "lanes_missing", "oneway", "bridge", "speed_kph",
                 "betweenness", "dist_center_km", "length"]
TIME_FEATURES = ["hour", "is_weekend", "precipitation"]
FEATURES = EDGE_FEATURES + TIME_FEATURES


def training_table() -> pd.DataFrame:
    cfg = load_config()
    ch = pd.read_parquet(resolve(cfg["analysis"]["camera_hourly_file"]))
    ce = pd.read_parquet(resolve(cfg["graph"]["camera_edges_file"]))
    edges = gpd.read_parquet(resolve(cfg["graph"]["edges_file"])).drop(columns="geometry")
    ce = ce[ce["snap_ok"]].merge(edges, on=["u", "v", "key"], suffixes=("_cam", ""))
    df = ch.merge(ce[["camera_id", "highway"] + EDGE_FEATURES], on="camera_id")
    df["precipitation"] = df["precipitation"].fillna(0)
    return df


def _cast(X: pd.DataFrame) -> pd.DataFrame:
    return X.astype({c: float for c in ["is_link", "lanes_missing", "oneway", "bridge", "is_weekend"] if c in X})


def cross_validate(df: pd.DataFrame) -> pd.DataFrame:
    cfg = load_config()["model"]["lightgbm"]
    rows = []
    for fold, (tr, te) in enumerate(GroupKFold(cfg["n_folds"]).split(df, groups=df["camera_id"])):
        a, b = df.iloc[tr], df.iloc[te]
        m = lgb.LGBMRegressor(random_state=cfg["random_state"], **cfg["params"])
        m.fit(_cast(a[FEATURES]), a["ci"])
        preds = {
            "lightgbm": m.predict(_cast(b[FEATURES])),
            "mean": np.full(len(b), a["ci"].mean()),
            "mean_by_hour": b["hour"].map(a.groupby("hour")["ci"].mean()).fillna(a["ci"].mean()).values,
            "mean_by_hour_weekend_highway": b.set_index(["hour", "is_weekend", "highway"]).index.map(
                a.groupby(["hour", "is_weekend", "highway"])["ci"].mean()).to_series().fillna(a["ci"].mean()).values,
        }
        for name, p in preds.items():
            rows.append({"fold": fold, "model": name, "n_test_cameras": b["camera_id"].nunique(),
                         "MAE": mean_absolute_error(b["ci"], p), "R2": r2_score(b["ci"], p)})
    cv = pd.DataFrame(rows)
    return cv


def fit_and_predict(df: pd.DataFrame) -> pd.DataFrame:
    cfg = load_config()
    lcfg = cfg["model"]["lightgbm"]
    m = lgb.LGBMRegressor(random_state=lcfg["random_state"], **lcfg["params"])
    m.fit(_cast(df[FEATURES]), df["ci"])
    resolve(lcfg["model_file"]).parent.mkdir(parents=True, exist_ok=True)
    m.booster_.save_model(str(resolve(lcfg["model_file"])))

    edges = gpd.read_parquet(resolve(cfg["graph"]["edges_file"])).drop(columns="geometry")
    out = edges[["u", "v", "key"]].copy()
    out["ci_extrapolated"] = ~edges["highway"].isin(df["highway"].unique())
    scale = np.where(out["ci_extrapolated"], lcfg["unobserved_ci_scale"], 1.0)
    clip = load_config()["analysis"]["ci_clip"]
    hours = sorted(df["hour"].unique())
    for weekend in (False, True):
        for h in hours:
            X = edges[EDGE_FEATURES].assign(hour=h, is_weekend=weekend, precipitation=0.0)
            col = f"ci_{'we' if weekend else 'wd'}_{h:02d}"
            out[col] = (np.clip(m.predict(_cast(X[FEATURES])), 0, clip) * scale).astype("float32")
    out.to_parquet(resolve(lcfg["edge_ci_file"]), index=False)

    imp = pd.Series(m.booster_.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    imp.to_csv(resolve(lcfg["cv_file"]).with_name("lgbm_importance.csv"), header=["gain"])
    return out


def main():
    cfg = load_config()["model"]["lightgbm"]
    df = training_table()
    print(f"training rows: {len(df)}  cameras: {df.camera_id.nunique()}")
    cv = cross_validate(df)
    resolve(cfg["cv_file"]).parent.mkdir(parents=True, exist_ok=True)
    cv.to_csv(resolve(cfg["cv_file"]), index=False)
    print(cv.groupby("model")[["MAE", "R2"]].agg(["mean", "std"]).round(3))
    fit_and_predict(df)


if __name__ == "__main__":
    main()
