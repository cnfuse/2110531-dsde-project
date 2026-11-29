"""Fine-tune YOLO on the reviewed label set (run on Colab GPU).

Writes runs to models/runs/<name>/ and copies best.pt to models/best.pt.
Evaluates on the held-out TEST cameras (never seen in train/val).
"""
import argparse
import shutil

from src.config import load_config, path, resolve


def train(epochs: int, batch: int, name: str) -> dict:
    from ultralytics import YOLO

    cfg = load_config()["vision"]
    data = resolve(cfg["label_set"]["dir"]) / "data.yaml"
    model = YOLO(str(path("models") / cfg["base_model"]))
    model.train(data=str(data), epochs=epochs, imgsz=cfg["img_size"], batch=batch, patience=20,
                project=str(path("models") / "runs"), name=name, exist_ok=True, seed=42,
                # CCTV-specific augmentation: lighting changes, no vertical flips
                hsv_v=0.5, hsv_s=0.6, fliplr=0.5, flipud=0.0, mosaic=1.0, close_mosaic=10)
    best = path("models") / "runs" / name / "weights" / "best.pt"
    shutil.copy2(best, path("models") / "best.pt")

    test = YOLO(str(best)).val(data=str(data), split="test", imgsz=cfg["img_size"])
    metrics = {"mAP50": float(test.box.map50), "mAP50-95": float(test.box.map),
               **{f"AP50_{c}": float(v) for c, v in zip(cfg["classes"], test.box.ap50)}}
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--name", default="cctv_yolo11s")
    a = ap.parse_args()
    print(train(a.epochs, a.batch, a.name))
