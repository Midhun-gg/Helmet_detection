"""
detect_rcnn.py  —  Inference with trained Faster R-CNN checkpoint

Drop this at the ROOT of your Helmet_detection repo alongside detect.py.

Usage
-----
    # run on a single image
    python detect_rcnn.py --source path/to/img.jpg

    # run on a folder
    python detect_rcnn.py --source datasets/helmet/images/valid/

    # specify checkpoint (default: runs/detect/rcnn_helmet/best_rcnn.pt)
    python detect_rcnn.py --source img.jpg --weights runs/detect/rcnn_helmet/best_rcnn.pt

    # change confidence threshold
    python detect_rcnn.py --source img.jpg --conf 0.4
"""

import argparse
import os
from pathlib import Path

import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF
from PIL import Image, ImageDraw, ImageFont
import yaml

# ─────────────────────────────────────────────
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_COLORS  = {1: (0, 200, 0), 2: (220, 30, 30)}   # 1=Helmet green, 2=No-Helmet red
DEFAULT_WEIGHTS = "runs/detect/rcnn_helmet/best_rcnn.pt"
DEFAULT_DATA    = "data.yaml"
IMG_SIZE        = 640
# ─────────────────────────────────────────────


def build_model(num_classes):
    model = fasterrcnn_resnet50_fpn_v2(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def load_model(weights_path, num_classes):
    model = build_model(num_classes).to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    model.eval()
    return model


def preprocess(img_path):
    img = Image.open(img_path).convert("RGB")
    orig_size = img.size          # (W, H)
    resized   = img.resize((IMG_SIZE, IMG_SIZE))
    tensor    = TF.to_tensor(resized).unsqueeze(0).to(DEVICE)
    return img, orig_size, tensor


def draw_boxes(img, predictions, orig_size, class_names, conf_thresh):
    """Draw bounding boxes on the original-size PIL image."""
    draw  = ImageDraw.Draw(img)
    W, H  = orig_size
    scale_x = W / IMG_SIZE
    scale_y = H / IMG_SIZE

    boxes  = predictions["boxes"].cpu()
    labels = predictions["labels"].cpu()
    scores = predictions["scores"].cpu()

    count = {"Helmet": 0, "No-Helmet": 0}
    for box, label, score in zip(boxes, labels, scores):
        if score < conf_thresh:
            continue
        x1, y1, x2, y2 = box.tolist()
        # scale back to original image size
        x1 = int(x1 * scale_x); y1 = int(y1 * scale_y)
        x2 = int(x2 * scale_x); y2 = int(y2 * scale_y)

        cls_name = class_names[label.item() - 1] if label.item() <= len(class_names) else "?"
        color    = CLASS_COLORS.get(label.item(), (255, 255, 0))
        label_str = f"{cls_name} {score:.2f}"

        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.rectangle([x1, y1 - 14, x1 + len(label_str) * 7, y1], fill=color)
        draw.text((x1 + 2, y1 - 14), label_str, fill=(255, 255, 255))

        count[cls_name] = count.get(cls_name, 0) + 1

    return img, count


def run_inference(args):
    # ── load class names from data.yaml ──
    with open(args.data_yaml) as f:
        data = yaml.safe_load(f)
    class_names = list(data["names"].values()) if isinstance(data["names"], dict) else data["names"]
    num_classes = len(class_names) + 1

    # ── load model ──
    if not os.path.exists(args.weights):
        raise FileNotFoundError(
            f"Checkpoint not found: {args.weights}\n"
            f"Train first with:  python train_rcnn.py"
        )
    model = load_model(args.weights, num_classes)
    print(f"Loaded  : {args.weights}")
    print(f"Classes : {class_names}")
    print(f"Device  : {DEVICE}\n")

    # ── collect input files ──
    src = Path(args.source)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if src.is_dir():
        img_paths = sorted([p for p in src.rglob("*") if p.suffix.lower() in exts])
    elif src.is_file():
        img_paths = [src]
    else:
        raise FileNotFoundError(f"Source not found: {src}")

    if not img_paths:
        print("No images found at source.")
        return

    # ── output dir ──
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── inference loop ──
    totals = {"Helmet": 0, "No-Helmet": 0}
    for img_path in img_paths:
        img, orig_size, tensor = preprocess(img_path)

        with torch.no_grad():
            preds = model(tensor)[0]

        annotated, count = draw_boxes(img, preds, orig_size, class_names, args.conf)

        out_path = out_dir / img_path.name
        annotated.save(out_path)
        for k, v in count.items():
            totals[k] = totals.get(k, 0) + v

        det_str = "  ".join(f"{k}: {v}" for k, v in count.items() if v > 0) or "no detections"
        print(f"{img_path.name:40s}  {det_str}")

    print(f"\nDone. Annotated images saved to: {out_dir}")
    print(f"Total detections — Helmet: {totals['Helmet']}  |  No-Helmet: {totals['No-Helmet']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Faster R-CNN Helmet Inference")
    parser.add_argument("--source",    required=True,              help="Image file or folder")
    parser.add_argument("--weights",   default=DEFAULT_WEIGHTS,    help="Path to best_rcnn.pt")
    parser.add_argument("--data-yaml", default=DEFAULT_DATA,       help="Path to data.yaml")
    parser.add_argument("--conf",      type=float, default=0.5,    help="Confidence threshold")
    parser.add_argument("--output",    default="runs/detect/rcnn_helmet/predictions", help="Output dir")
    args = parser.parse_args()
    run_inference(args)
