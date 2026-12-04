"""Staged hyper-parameter search for YOLO on the DSDE Kaggle set (car / motorcycle / bus).

    python -m src.vision.tune_dsde            # runs every stage; resumable (skips finished runs)
    python -m src.vision.tune_dsde --report   # just print the leaderboard

Stages (each decides from the results of the one before, so it can run unattended overnight):
  S1  architecture x input size: yolo11s@640, s@960, m@640 (+ m@960 only if both m and 960 win)
  S2  one change at a time (optimizer/lr, augmentation) on a cheap proxy = yolo11s at the S1-best size
  S3  stack every S2 change that beat the proxy baseline
  S4  long schedule: S1-best architecture + S3 settings (time-capped)
After every run models/dsde_best.pt(+.json) is refreshed with the best run so far, so a usable model
exists even if the search is stopped early. Budget is sized for one night on an RTX 3060 6 GB.

Selection metric = val mAP50-95 (cameras never seen in training). For counting we also report
per-image count MAE per class at the confidence threshold that minimises it.
"""
import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd

from src.config import load_config, resolve

CFG = load_config()["dsde"]
ROOT = resolve(CFG["tune_dir"])
DATA = resolve(CFG["yolo_dir"]) / "data.yaml"
RESULTS = ROOT / "results.csv"
CONFS = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]

# workers=2 / no RAM cache: on the Windows laptop 4 workers + cache="ram" deadlocked (2 GB free RAM)
COMMON = dict(seed=42, deterministic=False, workers=2, cache=False, plots=False, patience=15,
              flipud=0.0, fliplr=0.5, close_mosaic=5, amp=True, verbose=False)
BATCH = {("yolo11s.pt", 640): 16, ("yolo11s.pt", 960): 8, ("yolo11m.pt", 640): 8, ("yolo11m.pt", 960): 4,
         ("yolo11l.pt", 640): 6, ("yolo11l.pt", 960): 4}

S1 = {f"s1_{m[:-3]}_{sz}": dict(model=m, imgsz=sz)
      for m, sz in (("yolo11s.pt", 640), ("yolo11s.pt", 960), ("yolo11m.pt", 640))}
S2 = {  # each applied alone on top of the S1 winner
    "sgd_lr01": dict(optimizer="SGD", lr0=0.01, cos_lr=True),
    "adamw_lr1e3": dict(optimizer="AdamW", lr0=0.001, cos_lr=True),
    "light_aug": dict(hsv_v=0.6, hsv_s=0.7),                 # dusk / night / glare / rain
    "scale_09": dict(scale=0.9),                             # stronger zoom for small far objects
    "mixup": dict(mixup=0.15),
    "copy_paste": dict(copy_paste=0.3),
}
S1_EPOCHS, S2_EPOCHS, FINAL_EPOCHS, FINAL_HOURS = 30, 30, 100, 4.0


def load() -> pd.DataFrame:
    return pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame(columns=["name"])


def count_mae(weights: str, imgsz: int) -> dict:
    """Per-image absolute count error per class on val, for each conf threshold."""
    from ultralytics import YOLO

    names = load_config()["dsde"]["classes"]
    img_dir = resolve(CFG["yolo_dir"]) / "images" / "val"
    lbl_dir = resolve(CFG["yolo_dir"]) / "labels" / "val"
    model = YOLO(weights)
    errs = {c: {n: [] for n in names} for c in CONFS}
    imgs = sorted(img_dir.glob("*.jpg"))
    for i in range(0, len(imgs), 32):
        for img, res in zip(imgs[i:i + 32], model.predict([str(p) for p in imgs[i:i + 32]], imgsz=imgsz,
                                                           conf=min(CONFS), verbose=False)):
            txt = (lbl_dir / f"{img.stem}.txt").read_text().split()
            gt = np.bincount(np.array(txt[0::5], dtype=int), minlength=len(names)) if txt else np.zeros(len(names))
            cls, conf = res.boxes.cls.cpu().numpy().astype(int), res.boxes.conf.cpu().numpy()
            for c in CONFS:
                pr = np.bincount(cls[conf >= c], minlength=len(names))
                for k, n in enumerate(names):
                    errs[c][n].append(abs(pr[k] - gt[k]))
    out = {}
    for c in CONFS:
        out[c] = {n: float(np.mean(v)) for n, v in errs[c].items()}
        out[c]["all"] = float(np.mean(list(out[c].values())))
    best = min(out, key=lambda c: out[c]["all"])
    return {"best_conf": best, **{f"mae_{n}": v for n, v in out[best].items()}}


def refresh_best() -> None:
    df = load()
    if df.empty or "mAP50_95" not in df:
        return
    b = df.sort_values("mAP50_95", ascending=False).iloc[0]
    shutil.copy2(ROOT / "runs" / b["name"] / "weights" / "best.pt", resolve("models") / "dsde_best.pt")
    p = json.loads(b["params"])
    meta = {"run": b["name"], "params": p, "imgsz": p["imgsz"], "count_conf": float(b["best_conf"]),
            "val_mAP50_95": float(b["mAP50_95"]), "val_mAP50": float(b["mAP50"]), "classes": CFG["classes"],
            "val_cameras": CFG["val_cameras"]}
    (resolve("models") / "dsde_best.json").write_text(json.dumps(meta, indent=2))


def run(name: str, params: dict, epochs: int, hours: float | None = None) -> dict:
    from ultralytics import YOLO

    df = load()
    if name in set(df["name"]):
        return df[df["name"] == name].iloc[0].to_dict()
    p = dict(params)
    model_name, imgsz = p.pop("model"), p.pop("imgsz")
    t0 = time.time()
    YOLO(model_name).train(data=str(DATA), epochs=epochs, imgsz=imgsz, batch=BATCH[(model_name, imgsz)],
                           project=str(ROOT / "runs"), name=name, exist_ok=True, time=hours, **{**COMMON, **p})
    best = ROOT / "runs" / name / "weights" / "best.pt"
    v = YOLO(str(best)).val(data=str(DATA), imgsz=imgsz, batch=8, plots=False, verbose=False)
    row = {"name": name, "params": json.dumps(params), "epochs": epochs, "minutes": round((time.time() - t0) / 60, 1),
           "mAP50": float(v.box.map50), "mAP50_95": float(v.box.map),
           **{f"AP50_{n}": float(a) for n, a in zip(CFG["classes"], v.box.ap50)},
           **{f"AP_{n}": float(a) for n, a in zip(CFG["classes"], v.box.maps)},
           **count_mae(str(best), imgsz)}
    pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(RESULTS, index=False)
    print(f"[done] {name}: mAP50-95={row['mAP50_95']:.4f} mAP50={row['mAP50']:.4f} "
          f"countMAE={row['mae_all']:.3f}@{row['best_conf']} ({row['minutes']} min)", flush=True)
    refresh_best()
    return row


def best_of(names) -> dict:
    df = load()
    return df[df["name"].isin(names)].sort_values("mAP50_95", ascending=False).iloc[0].to_dict()


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for n, p in S1.items():
        run(n, p, S1_EPOCHS)
    df = load().set_index("name")
    m_wins = df.loc["s1_yolo11m_640", "mAP50_95"] > df.loc["s1_yolo11s_640", "mAP50_95"]
    hi_wins = df.loc["s1_yolo11s_960", "mAP50_95"] > df.loc["s1_yolo11s_640", "mAP50_95"]
    if m_wins and hi_wins:
        S1["s1_yolo11m_960"] = dict(model="yolo11m.pt", imgsz=960)
        run("s1_yolo11m_960", S1["s1_yolo11m_960"], S1_EPOCHS)
    w1 = best_of(S1)
    arch = json.loads(w1["params"])
    size = arch["imgsz"]
    print(f"[S1 winner] {w1['name']} {arch}", flush=True)

    proxy = f"s1_yolo11s_{size}"
    base = load().set_index("name").loc[proxy, "mAP50_95"]
    s2 = {f"s2_s{size}_{k}": (k, {"model": "yolo11s.pt", "imgsz": size, **v}) for k, v in S2.items()}
    for n, (_, p) in s2.items():
        run(n, p, S2_EPOCHS)
    df = load().set_index("name")
    wins = [k for n, (k, _) in s2.items() if df.loc[n, "mAP50_95"] > base]
    print(f"[S2] beat proxy {proxy} ({base:.4f}): {wins}", flush=True)

    opt = [k for k in wins if k in ("sgd_lr01", "adamw_lr1e3")]
    if len(opt) > 1:  # optimizer variants are mutually exclusive -> keep the better
        opt = [max(opt, key=lambda k: df.loc[f"s2_s{size}_{k}", "mAP50_95"])]
    keep = [k for k in wins if k not in ("sgd_lr01", "adamw_lr1e3")] + opt
    tweaks = {}
    for k in keep:
        tweaks.update(S2[k])
    if len(keep) > 1:
        run(f"s3_s{size}_combo", {"model": "yolo11s.pt", "imgsz": size, **tweaks}, S2_EPOCHS)
        if load().set_index("name").loc[f"s3_s{size}_combo", "mAP50_95"] < df.loc[f"s2_s{size}_{keep[0]}", "mAP50_95"]:
            best_single = max(keep, key=lambda k: df.loc[f"s2_s{size}_{k}", "mAP50_95"])
            tweaks = dict(S2[best_single])   # stacking hurt -> keep only the best single change
    print(f"[S3] tweaks for final: {tweaks}", flush=True)

    final = {**arch, **tweaks}
    run(f"s4_final_{arch['model'][:-3]}_{size}", final, FINAL_EPOCHS, hours=FINAL_HOURS)
    print(f"[FINAL] {(resolve('models') / 'dsde_best.json').read_text()}", flush=True)
    report()


def report() -> None:
    df = load()
    cols = ["name", "epochs", "minutes", "mAP50", "mAP50_95", "AP50_car", "AP50_motorcycle", "AP50_bus",
            "best_conf", "mae_car", "mae_motorcycle", "mae_bus", "mae_all"]
    print(df[[c for c in cols if c in df]].sort_values("mAP50_95", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    report() if ap.parse_args().report else main()
