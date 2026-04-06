"""
compare_models.py  —  Head-to-head: YOLOv8 vs Faster R-CNN
Usage: python compare_models.py
"""

import os
import time
import io
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr

import torch
import yaml
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm
from ultralytics.utils import LOGGER

# ── paths ─────────────────────────────────────────────────
YOLO_WEIGHTS  = "runs/detect/models/helmet_detection/weights/best.pt"
RCNN_WEIGHTS  = "runs/detect/rcnn_helmet/best_rcnn.pt"
DATA_YAML     = "data.yaml"
RCNN_IMG_SIZE = 320   # must match --img-size used in train_rcnn.py
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
# ──────────────────────────────────────────────────────────


def load_val_data(data_yaml):
    with open(data_yaml) as f:
        data = yaml.safe_load(f)
    root         = Path(data.get("path", "."))
    val_imgs_dir = root / data["val"]
    class_names  = list(data["names"].values()) if isinstance(data["names"], dict) else data["names"]
    lbl_dir      = Path(str(val_imgs_dir).replace("images", "labels"))
    exts         = {".jpg", ".jpeg", ".png", ".bmp"}
    imgs         = sorted([p for p in val_imgs_dir.rglob("*") if p.suffix.lower() in exts])
    return imgs, lbl_dir, class_names


def parse_labels(lbl_path, img_w, img_h):
    """YOLO-format .txt → boxes [x1,y1,x2,y2] in pixel coords, labels 1-indexed."""
    boxes, labels = [], []
    if not Path(lbl_path).exists():
        return boxes, labels
    with open(lbl_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls, cx, cy, bw, bh = map(float, parts[:5])
            x1 = (cx - bw / 2) * img_w;  y1 = (cy - bh / 2) * img_h
            x2 = (cx + bw / 2) * img_w;  y2 = (cy + bh / 2) * img_h
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(img_w, x2), min(img_h, y2)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                labels.append(int(cls) + 1)   # 0-idx → 1-idx (bg=0)
    return boxes, labels


def make_gt(boxes, labels):
    if boxes:
        return {"boxes":  torch.tensor(boxes,  dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.int64)}
    return {"boxes":  torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,),   dtype=torch.int64)}


# ─────────────────────────────────────────────
#  YOLO evaluation
# ─────────────────────────────────────────────
def evaluate_yolo(yolo_model, imgs, lbl_dir):
    old_disabled = LOGGER.disabled
    LOGGER.disabled = True
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            metrics = yolo_model.val(
                data=DATA_YAML,
                device=DEVICE,
                imgsz=640,
                plots=False,
                workers=0,
                verbose=False,
            )
    finally:
        LOGGER.disabled = old_disabled

    # Measure inference speed separately so the comparison table can still show FPS.
    total_time = 0.0
    for img_path in tqdm(imgs, desc="YOLO FPS", leave=False):
        t0 = time.time()
        yolo_model.predict(str(img_path), verbose=False, device=DEVICE, imgsz=640)
        total_time += time.time() - t0

    result = {
        "map_50": torch.tensor(metrics.box.map50),
        "map": torch.tensor(metrics.box.map),
        "mar_100": torch.tensor(metrics.box.mr),
    }
    return result, len(imgs) / total_time


# ─────────────────────────────────────────────
#  R-CNN evaluation
# ─────────────────────────────────────────────
def build_rcnn(num_classes):
    model = fasterrcnn_resnet50_fpn_v2(weights=None)
    in_f  = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
    model.load_state_dict(torch.load(RCNN_WEIGHTS, map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()


def evaluate_rcnn(model, imgs, lbl_dir):
    metric     = MeanAveragePrecision(iou_type="bbox")
    total_time = 0.0
    S          = RCNN_IMG_SIZE

    for img_path in tqdm(imgs, desc="RCNN", leave=False):
        img    = Image.open(img_path).convert("RGB").resize((S, S))
        tensor = TF.to_tensor(img).unsqueeze(0).to(DEVICE)

        t0 = time.time()
        with torch.no_grad():
            preds = model(tensor)
        total_time += time.time() - t0

        p    = preds[0]
        keep = p["scores"] >= 0.5
        pred = {"boxes":  p["boxes"][keep].cpu(),
                "scores": p["scores"][keep].cpu(),
                "labels": p["labels"][keep].cpu()}

        lbl_path = lbl_dir / img_path.with_suffix(".txt").name
        b, l     = parse_labels(lbl_path, S, S)
        metric.update([pred], [make_gt(b, l)])

    return metric.compute(), len(imgs) / total_time


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
def main():
    imgs, lbl_dir, class_names = load_val_data(DATA_YAML)
    num_classes = len(class_names) + 1
    print(f"Val images : {len(imgs)}")
    print(f"Classes    : {class_names}")
    print(f"Device     : {DEVICE}\n")

    results = {}

    if os.path.exists(YOLO_WEIGHTS):
        print("Evaluating YOLOv8 …")
        try:
            from ultralytics import YOLO
            yolo_result, yolo_fps = evaluate_yolo(YOLO(YOLO_WEIGHTS), imgs, lbl_dir)
            results["YOLOv8-nano"] = (yolo_result, yolo_fps)
        except Exception as e:
            print(f"  ⚠ YOLO eval failed: {e}")
    else:
        print(f"  ⚠ YOLO weights not found: {YOLO_WEIGHTS}")

    if os.path.exists(RCNN_WEIGHTS):
        print("Evaluating Faster R-CNN …")
        try:
            rcnn_result, rcnn_fps = evaluate_rcnn(build_rcnn(num_classes), imgs, lbl_dir)
            results["Faster-RCNN"] = (rcnn_result, rcnn_fps)
        except Exception as e:
            print(f"  ⚠ R-CNN eval failed: {e}")
    else:
        print(f"  ⚠ R-CNN weights not found: {RCNN_WEIGHTS}")

    if not results:
        print("No results.")
        return

    col_w  = 16
    sep    = "─" * (20 + col_w * len(results))
    header = f"{'Metric':<20}" + "".join(f"{k:>{col_w}}" for k in results)

    def row(name, key, default=float("nan")):
        vals = "".join(
            f"{r.get(key, torch.tensor(default)).item():{col_w}.3f}"
            for r, _ in results.values()
        )
        return f"{name:<20}{vals}"

    print("\n" + sep)
    print("  MODEL COMPARISON  (validation set)")
    print(sep)
    print(header)
    print(sep)
    print(row("mAP@50",    "map_50"))
    print(row("mAP@50-95", "map"))
    print(row("mAR@100",   "mar_100"))
    print(sep)
    print(f"{'FPS (val)':<20}" + "".join(f"{fps:{col_w}.1f}" for _, fps in results.values()))
    print(sep + "\n")

    best = max(results, key=lambda k: results[k][0].get("map_50", torch.tensor(0.0)).item())
    print(f"  ➤  Best mAP@50: {best}  ({results[best][0].get('map_50').item():.3f})\n")


if __name__ == "__main__":
    main()
