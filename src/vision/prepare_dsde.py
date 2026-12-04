"""Kaggle DSDE train set -> ultralytics YOLO dataset with our reduced class list.

    python -m src.vision.prepare_dsde

Writes data/interim/dsde_yolo/{images,labels}/{train,val}/ + data.yaml.
Classes are collapsed with `dsde.class_map`; Kaggle classes not in the map are dropped and
therefore become background. Validation = whole cameras (`dsde.val_cameras`). Idempotent.
"""
import shutil
import zipfile

import pandas as pd
import yaml
from PIL import Image

from src.config import load_config, resolve


def extract() -> None:
    c = load_config()["dsde"]
    out = resolve(c["extract_dir"])
    if (out / "train.csv").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(resolve(c["zip"])) as z:
        z.extractall(out)


def build() -> dict:
    c = load_config()["dsde"]
    src = resolve(c["extract_dir"])
    dst = resolve(c["yolo_dir"])
    classes = c["classes"]
    cmap = {int(k): classes.index(v) for k, v in c["class_map"].items()}
    val_cams = set(map(str, c["val_cameras"]))

    boxes = pd.read_csv(src / "train.csv")
    boxes = boxes[boxes.class_id.isin(cmap)].assign(cls=lambda d: d.class_id.map(cmap))
    by_img = dict(tuple(boxes.groupby("image_id")))

    stats = {"train": {"images": 0, **{k: 0 for k in classes}}, "val": {"images": 0, **{k: 0 for k in classes}}}
    for img in sorted((src / "train" / "train").glob("*.jpg")):
        split = "val" if img.name.split("_")[0] in val_cams else "train"
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        target = dst / "images" / split / img.name
        if not target.exists():
            shutil.copy2(img, target)
        w, h = Image.open(img).size
        lines = []
        for r in by_img.get(img.name, pd.DataFrame()).itertuples():
            x1, y1, x2, y2 = max(r.x1, 0), max(r.y1, 0), min(r.x2, w), min(r.y2, h)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            lines.append(f"{r.cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            stats[split][classes[r.cls]] += 1
        (dst / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines))
        stats[split]["images"] += 1

    yaml.safe_dump({"path": str(dst), "train": "images/train", "val": "images/val",
                    "names": dict(enumerate(classes))}, open(dst / "data.yaml", "w"))
    return stats


if __name__ == "__main__":
    extract()
    print(build())
