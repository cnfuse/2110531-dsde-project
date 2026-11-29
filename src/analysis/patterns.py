"""Temporal/spatial traffic patterns from camera_hourly -> figures + summary JSON.

1. Hourly congestion profile, weekday vs weekend (mean across cameras, IQR band)
2. Camera x hour heatmap (cameras ordered by profile cluster)
3. Profile clusters (KMeans on each camera's normalised weekday profile) -> morning/evening/flat
4. Rain effect: paired within camera x hour (rain vs dry)
5. Vehicle mix by hour
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.cluster import KMeans

from src.config import load_config, path, resolve

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#86b6ef", "#2a78d6", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "lines.linewidth": 2, "savefig.dpi": 160,
    "savefig.bbox": "tight"})


def _fig_dir():
    d = resolve(load_config()["analysis"]["figures_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def hourly_profile(df: pd.DataFrame, out) -> dict:
    cam = df.groupby(["camera_id", "is_weekend", "hour"])["ci"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    res = {}
    for weekend, color, label in [(False, BLUE, "Weekday"), (True, ORANGE, "Weekend")]:
        g = cam[cam.is_weekend == weekend].groupby("hour")["ci"]
        m, q1, q3 = g.mean(), g.quantile(0.25), g.quantile(0.75)
        ax.fill_between(m.index, q1, q3, color=color, alpha=0.12, linewidth=0)
        ax.plot(m.index, m.values, color=color, marker="o", markersize=4)
        peak = m.idxmax()
        ax.annotate(label, (peak, m[peak]), xytext=(0, 10), textcoords="offset points",
                    color=INK, ha="center", va="bottom")
        res[label.lower()] = {"peak_hour": int(m.idxmax()), "peak_ci": round(float(m.max()), 3),
                              "min_hour": int(m.idxmin()), "min_ci": round(float(m.min()), 3),
                              "profile": {int(k): round(float(v), 3) for k, v in m.items()}}
    ax.set(xlabel="Hour of day", ylabel="Congestion index (1 = camera's usual peak)", xticks=range(6, 21))
    ax.set_title("Congestion by hour — mean of 100 cameras (band = IQR)")
    fig.savefig(out / "01_hourly_profile.png"); plt.close(fig)
    return res


def clusters_and_heatmap(df: pd.DataFrame, out, k: int = 3) -> tuple[pd.DataFrame, dict]:
    wd = df[~df.is_weekend].groupby(["camera_id", "hour"])["ci"].mean().unstack().interpolate(axis=1).fillna(0)
    norm = wd.div(wd.max(axis=1).replace(0, 1), axis=0)
    km = KMeans(k, n_init=20, random_state=42).fit(norm)
    centers = pd.DataFrame(km.cluster_centers_, columns=norm.columns)
    # name clusters by rush-hour shape; 18-20h is left out because night detection is weak
    names = {}
    for c, row in centers.iterrows():
        am, pm = row.loc[7:9].mean(), row.loc[15:17].mean()
        names[c] = "morning-peak" if am > pm * 1.15 else "evening-peak" if pm > am * 1.15 else "flat all-day"
    # disambiguate duplicates by midday level
    base = dict(names)
    for n in set(base.values()):
        same = [c for c in base if base[c] == n]
        if len(same) > 1:
            busiest = max(same, key=lambda s: centers.loc[s, 10:14].mean())
            for c in same:
                names[c] = f"{n}, {'busy' if c == busiest else 'quiet'} midday"
    labels = pd.Series(km.labels_, index=norm.index).map(names).rename("profile_cluster")

    order = norm.assign(c=labels, pk=norm.idxmax(axis=1)).sort_values(["c", "pk"]).index
    fig, ax = plt.subplots(figsize=(8, 10))
    im = ax.imshow(wd.loc[order].values, aspect="auto", cmap=SEQ, vmin=0, vmax=1.2, interpolation="nearest")
    ax.set_xticks(range(len(wd.columns)), wd.columns)
    ax.set_yticks(range(len(order)), [f"{c}" for c in order], fontsize=5)
    ax.grid(False)
    bounds = labels.loc[order].reset_index(drop=True)
    for i in np.where(bounds.ne(bounds.shift()))[0]:
        ax.axhline(i - 0.5, color=SURFACE, linewidth=2)
        ax.text(len(wd.columns) - 0.3, i + 0.5, bounds[i], color=INK, fontsize=8, va="top", ha="left",
                clip_on=False)
    ax.set(xlabel="Hour of day", ylabel="Camera id")
    ax.set_title("Weekday congestion index — camera × hour")
    fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.5, pad=0.06, label="Congestion index")
    fig.savefig(out / "02_heatmap_camera_hour.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for (c, row), color in zip(centers.iterrows(), [BLUE, ORANGE, AQUA, YELLOW]):
        n = int((km.labels_ == c).sum())
        ax.plot(row.index, row.values, color=color)
        ax.annotate(f"{names[c]} (n={n})", (row.index[-1], row.values[-1]), xytext=(6, 0),
                    textcoords="offset points", color=INK, va="center")
    ax.set(xlabel="Hour of day", ylabel="Normalised CI (camera max = 1)", xticks=range(6, 21))
    ax.set_title("Weekday profile clusters (KMeans, k=3)")
    fig.savefig(out / "03_profile_clusters.png"); plt.close(fig)
    return labels.reset_index(), {names[c]: int((km.labels_ == c).sum()) for c in names}


def rain_effect(df: pd.DataFrame, out) -> dict:
    d = df.dropna(subset=["precipitation"])
    # compare the same camera at the same hour, weekdays only, rain vs dry
    g = d[~d.is_weekend].groupby(["camera_id", "hour", "is_raining"])["ci"].mean().unstack()
    g = g.dropna()
    if g.empty:
        return {"pairs": 0}
    diff = g[True] - g[False]
    fig, ax = plt.subplots(figsize=(8, 4))
    by_h = diff.groupby(level="hour")
    m = by_h.mean()
    ax.axhline(0, color=INK2, linewidth=1)
    ax.bar(m.index, m.values, color=[BLUE if v >= 0 else ORANGE for v in m.values], width=0.7)
    ax.set(xlabel="Hour of day", ylabel="Δ CI (rain − dry)", xticks=range(6, 21))
    ax.set_title(f"Rain effect: same camera & hour, weekdays (n={len(diff)} pairs)")
    fig.savefig(out / "04_rain_effect.png"); plt.close(fig)
    from scipy.stats import wilcoxon
    p = float(wilcoxon(diff).pvalue) if len(diff) > 10 else None
    return {"pairs": int(len(diff)), "mean_delta_ci": round(float(diff.mean()), 3),
            "median_delta_ci": round(float(diff.median()), 3), "share_pairs_higher_in_rain": round(float((diff > 0).mean()), 3),
            "wilcoxon_p": p, "rain_hours_share": round(float(d.is_raining.mean()), 3)}


def vehicle_mix(df: pd.DataFrame, out) -> dict:
    cols = ["n_car", "n_motorcycle", "n_bus", "n_truck"]
    m = df.groupby("hour")[cols].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(len(m))
    for c, color in zip(cols, [BLUE, ORANGE, AQUA, YELLOW]):
        ax.bar(m.index, m[c], bottom=bottom, color=color, width=0.7, label=c[2:], edgecolor=SURFACE, linewidth=1)
        bottom += m[c].values
    ax.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.12))
    ax.set(xlabel="Hour of day", ylabel="Vehicles per image (mean)", xticks=range(6, 21))
    ax.set_title("Vehicle mix by hour", pad=24)
    fig.savefig(out / "05_vehicle_mix.png"); plt.close(fig)
    share = (m.sum() / m.sum().sum()).round(3)
    return {c[2:]: float(v) for c, v in share.items()}


def main():
    cfg = load_config()
    df = pd.read_parquet(resolve(cfg["analysis"]["camera_hourly_file"]))
    out = _fig_dir()
    summary = {"model": list(df["model"].unique()), "camera_hours": int(len(df))}
    summary["hourly"] = hourly_profile(df, out)
    labels, summary["clusters"] = clusters_and_heatmap(df, out)
    labels.to_parquet(path("processed") / "camera_clusters.parquet", index=False)
    summary["rain"] = rain_effect(df, out)
    summary["vehicle_share"] = vehicle_mix(df, out)
    top = df[~df.is_weekend].groupby(["camera_id", "location"])["pcu"].mean().nlargest(10)
    summary["busiest_cameras_pcu"] = [{"camera_id": int(c), "location": l, "pcu": round(float(v), 2)}
                                      for (c, l), v in top.items()]
    (resolve("reports") / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "hourly"}, ensure_ascii=False, indent=1))
    print({k: {kk: vv for kk, vv in v.items() if kk != "profile"} for k, v in summary["hourly"].items()})


if __name__ == "__main__":
    main()
