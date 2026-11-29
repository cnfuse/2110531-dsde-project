"""Build the YOLO fine-tuning set: stratified sample + pre-annotation (idempotent).

1. Sample `per_camera` images per camera, stratified by light condition and spread over days.
2. Assign each CAMERA to train/val/test so no camera leaks across splits.
3. Pre-annotate with a large COCO model (only car/motorcycle/bus/truck, remapped to 0..3).
   These are draft labels: review/correct them (Label Studio / Roboflow / CVAT) before training.

Layout (ultralytics format):
  data/interim/label_set/images/{train,val,test}/<camera>_<ts>.jpg
  data/interim/label_set/labels/{train,val,test}/<camera>_<ts>.txt
  data/interim/label_set/data.yaml, manifest.csv
"""
import shutil

import numpy as np
import pandas as pd
import yaml

from src.config import ROOT, load_config, path, resolve

QUOTA = {"day": 5, "dawn_dusk": 1, "night": 2}


def sample_images() -> pd.DataFrame:
    cfg = load_config()["vision"]["label_set"]
    rng = np.random.default_rng(cfg["seed"])
    df = pd.read_parquet(path("processed") / "images_clean.parquet")
    df["stratum"] = df["light"].replace({"dawn": "dawn_dusk", "dusk": "dawn_dusk"})

    cams = df["camera_id"].unique()
    rng.shuffle(cams)
    n_val, n_test = round(len(cams) * cfg["val_frac"]), round(len(cams) * cfg["test_frac"])
    split = {c: "val" for c in cams[:n_val]} | {c: "test" for c in cams[n_val:n_val + n_test]} \
        | {c: "train" for c in cams[n_val + n_test:]}

    picks = []
    for (cam, stratum), g in df.groupby(["camera_id", "stratum"]):
        k = min(QUOTA[stratum], len(g))
        # spread picks over different days
        g = g.sample(frac=1, random_state=int(rng.integers(1 << 31))).drop_duplicates("date")
        picks.append(g.head(k))
    s = pd.concat(picks, ignore_index=True)
    s["split"] = s["camera_id"].map(split)
    s["stem"] = s["camera_id"].astype(str) + "_" + s["timestamp"].dt.strftime("%Y%m%d_%H%M%S")
    return s


def build(autolabel: bool = True) -> pd.DataFrame:
    cfg = load_config()["vision"]
    out = resolve(cfg["label_set"]["dir"])
    manifest_path = out / "manifest.csv"
    if manifest_path.exists():
        s = pd.read_csv(manifest_path)
    else:
        s = sample_images()
        for sp in ("train", "val", "test"):
            (out / "images" / sp).mkdir(parents=True, exist_ok=True)
            (out / "labels" / sp).mkdir(parents=True, exist_ok=True)
        for r in s.itertuples():
            shutil.copy2(ROOT / r.rel_path, out / "images" / r.split / f"{r.stem}.jpg")
        s[["stem", "split", "camera_id", "timestamp", "light", "rel_path"]].to_csv(manifest_path, index=False)

    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": ".", "train": "images/train", "val": "images/val", "test": "images/test",
        "names": dict(enumerate(cfg["classes"]))}, sort_keys=False))

    if autolabel:
        _autolabel(out, s)
    return s


def _autolabel(out, s: pd.DataFrame) -> None:
    from ultralytics import YOLO

    cfg = load_config()["vision"]
    todo = [r for r in s.itertuples() if not (out / "labels" / r.split / f"{r.stem}.txt").exists()]
    if not todo:
        return
    model = YOLO(str(path("models") / cfg["autolabel_model"]))
    remap = {coco: i for i, coco in enumerate(cfg["coco_ids"])}
    for r in todo:
        res = model.predict(out / "images" / r.split / f"{r.stem}.jpg", imgsz=cfg["img_size"],
                            conf=cfg["conf_threshold"], classes=cfg["coco_ids"], verbose=False)[0]
        lines = [f"{remap[int(c)]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                 for c, (x, y, w, h) in zip(res.boxes.cls.tolist(), res.boxes.xywhn.tolist())]
        (out / "labels" / r.split / f"{r.stem}.txt").write_text("\n".join(lines))


if __name__ == "__main__":
    s = build()
    print(s.groupby(["split", "light"]).size().unstack(fill_value=0))
    print("cameras per split:", s.groupby("split").camera_id.nunique().to_dict())
