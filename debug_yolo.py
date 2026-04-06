# debug_yolo.py  — drop at repo root and run it
from ultralytics import YOLO
from pathlib import Path
import yaml, torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

with open("data.yaml") as f:
    data = yaml.safe_load(f)

root    = Path(data.get("path", "."))
val_dir = root / data["val"]
lbl_dir = Path(str(val_dir).replace("images", "labels"))
imgs    = sorted([p for p in val_dir.rglob("*") if p.suffix.lower() in {".jpg",".jpeg",".png"}])

model  = YOLO("runs/detect/models/helmet_detection/weights/best.pt")
metric = MeanAveragePrecision(iou_type="bbox")

for img_path in imgs[:5]:   # just first 5
    res    = model.predict(str(img_path), verbose=False, imgsz=640)[0]
    orig_w = res.orig_shape[1]
    orig_h = res.orig_shape[0]
    print(f"{img_path.name}  orig={orig_w}x{orig_h}  boxes={res.boxes.xyxy.shape[0]}")
    print(f"  box sample: {res.boxes.xyxy[:2]}")