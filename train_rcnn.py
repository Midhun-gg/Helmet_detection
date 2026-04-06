"""
train_rcnn.py  —  Faster R-CNN  (ResNet-50-FPN backbone)
Helmet / No-Helmet  2-class detector

Drop this file at the ROOT of your Midhun-gg/Helmet_detection repo.
Dataset is read from the same YOLO-format folders that data.yaml points to.

Usage
-----
    python train_rcnn.py               # train + validate
    python train_rcnn.py --eval-only   # validate a saved checkpoint
    python train_rcnn.py --epochs 30 --batch 8 --img-size 640

Requirements
------------
    pip install torch torchvision tqdm torchmetrics pyyaml pillow
"""

import argparse
import os
import time
import yaml
from pathlib import Path

import torch
import torchvision
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF
from PIL import Image

from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm


# ─────────────────────────────────────────────
#  Config / Defaults
# ─────────────────────────────────────────────
DEFAULT_DATA_YAML = "data.yaml"        # same file your YOLO model uses
DEFAULT_EPOCHS    = 50
DEFAULT_BATCH     = 4                  # Faster R-CNN is heavier; lower than YOLO default
DEFAULT_IMG_SIZE  = 640
DEFAULT_LR        = 0.005
DEFAULT_OUTPUT    = "runs/detect/rcnn_helmet"
DEVICE            = "cuda" if torch.cuda.is_available() else "cpu"


# ─────────────────────────────────────────────
#  Dataset  (YOLO-format → Faster R-CNN)
# ─────────────────────────────────────────────
class YOLOFormatDataset(Dataset):
    """
    Reads images + YOLO-format .txt label files.

    YOLO label format per line:
        class_id  cx  cy  w  h   (all normalised 0-1)

    Faster R-CNN expects boxes as [x1, y1, x2, y2] in pixel coords.
    class_id 0 → label 1 (background is 0 in torchvision detection).
    """

    def __init__(self, img_dir: str, img_size: int = 640):
        self.img_size = img_size
        self.img_dir  = Path(img_dir)
        # label dir: same parent as images, but "labels" instead of "images"
        self.lbl_dir  = Path(str(self.img_dir).replace("images", "labels"))

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        self.imgs = sorted([p for p in self.img_dir.rglob("*") if p.suffix.lower() in exts])
        if len(self.imgs) == 0:
            raise FileNotFoundError(f"No images found under {img_dir}")

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, idx):
        img_path = self.imgs[idx]
        img = Image.open(img_path).convert("RGB")
        W, H = img.size

        # ── resize to img_size (keep aspect, pad) ──
        img = img.resize((self.img_size, self.img_size))
        tensor = TF.to_tensor(img)          # [3, H, W]  float32  0-1

        # ── load labels ──
        lbl_path = self.lbl_dir / img_path.with_suffix(".txt").name
        boxes, labels = [], []

        if lbl_path.exists():
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls, cx, cy, bw, bh = map(float, parts[:5])
                    # convert normalised YOLO → pixel [x1,y1,x2,y2] on resized img
                    x1 = (cx - bw / 2) * self.img_size
                    y1 = (cy - bh / 2) * self.img_size
                    x2 = (cx + bw / 2) * self.img_size
                    y2 = (cy + bh / 2) * self.img_size
                    # clamp
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(self.img_size, x2), min(self.img_size, y2)
                    if x2 > x1 and y2 > y1:
                        boxes.append([x1, y1, x2, y2])
                        labels.append(int(cls) + 1)   # +1  (0 = background)

        if len(boxes) == 0:
            # empty annotation — return dummy so collate doesn't break
            boxes  = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,),   dtype=torch.int64)
        else:
            boxes  = torch.tensor(boxes,  dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        target = {"boxes": boxes, "labels": labels}
        return tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


# ─────────────────────────────────────────────
#  Model builder
# ─────────────────────────────────────────────
def build_model(num_classes: int):
    """
    Faster R-CNN  ResNet-50-FPN v2  pretrained on COCO.
    Replace the box predictor head for num_classes (incl. background).
    """
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model   = fasterrcnn_resnet50_fpn_v2(weights=weights)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


# ─────────────────────────────────────────────
#  Train one epoch
# ─────────────────────────────────────────────
def train_one_epoch(model, optimizer, loader, device, epoch, total_epochs):
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [train]", leave=False)

    for images, targets in pbar:
        images  = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses    = sum(loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        pbar.set_postfix(loss=f"{losses.item():.4f}")

    return total_loss / len(loader)


# ─────────────────────────────────────────────
#  Validate
# ─────────────────────────────────────────────
@torch.no_grad()
def validate(model, loader, device, class_names):
    model.eval()
    metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)

    for images, targets in tqdm(loader, desc="Validating", leave=False):
        images = [img.to(device) for img in images]

        preds = model(images)

        # torchmetrics expects cpu tensors
        preds_cpu   = [{"boxes": p["boxes"].cpu(),
                        "scores": p["scores"].cpu(),
                        "labels": p["labels"].cpu()} for p in preds]
        targets_cpu = [{"boxes": t["boxes"].cpu(),
                        "labels": t["labels"].cpu()} for t in targets]

        metric.update(preds_cpu, targets_cpu)

    result = metric.compute()
    return result


def print_metrics(result, class_names):
    print("\n" + "="*60)
    print("  Faster R-CNN  —  Validation Results")
    print("="*60)
    map50    = result.get("map_50",    torch.tensor(float("nan"))).item()
    map5095  = result.get("map",       torch.tensor(float("nan"))).item()
    mar      = result.get("mar_100",   torch.tensor(float("nan"))).item()

    print(f"  mAP@50       : {map50:.3f}")
    print(f"  mAP@50-95    : {map5095:.3f}")
    print(f"  mAR@100      : {mar:.3f}")

    # per-class (torchmetrics returns per-class map in map_per_class)
    per_class_map = result.get("map_per_class", None)
    per_class_mar = result.get("mar_100_per_class", None)
    if per_class_map is not None and len(per_class_map) > 0:
        print("\n  Per-class mAP@50-95:")
        for i, name in enumerate(class_names):
            val = per_class_map[i].item() if i < len(per_class_map) else float("nan")
            print(f"    {name:12s}: {val:.3f}")
    print("="*60 + "\n")

    return {"map50": map50, "map5095": map5095, "mar": mar}


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
def main(args):
    # ── parse data.yaml ──
    with open(args.data_yaml) as f:
        data = yaml.safe_load(f)

    root        = Path(data.get("path", "."))
    train_imgs  = root / data["train"]
    val_imgs    = root / data["val"]
    class_names = list(data["names"].values()) if isinstance(data["names"], dict) else data["names"]
    num_classes = len(class_names) + 1   # +1 for background

    print(f"\n[Config]")
    print(f"  Device     : {DEVICE}")
    print(f"  Classes    : {class_names}  →  {num_classes} (incl. background)")
    print(f"  Train imgs : {train_imgs}")
    print(f"  Val imgs   : {val_imgs}")
    print(f"  Epochs     : {args.epochs}   Batch: {args.batch}   ImgSize: {args.img_size}\n")

    # ── datasets ──
    train_ds = YOLOFormatDataset(str(train_imgs), args.img_size)
    val_ds   = YOLOFormatDataset(str(val_imgs),   args.img_size)
    print(f"  Train: {len(train_ds)} images  |  Val: {len(val_ds)} images\n")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=0, collate_fn=collate_fn, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=1,          shuffle=False,
                              num_workers=0, collate_fn=collate_fn)

    # ── model ──
    model = build_model(num_classes).to(DEVICE)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best_rcnn.pt"

    if args.eval_only:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"No checkpoint at {ckpt_path}")
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        print(f"Loaded checkpoint: {ckpt_path}")
        validate(model, val_loader, DEVICE, class_names)
        return

    # ── optimizer + scheduler ──
    params    = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ── training loop ──
    best_map50 = 0.0
    history    = []

    for epoch in range(1, args.epochs + 1):
        t0       = time.time()
        avg_loss = train_one_epoch(model, optimizer, train_loader, DEVICE, epoch, args.epochs)
        scheduler.step()

        # validate every 5 epochs and at the end
        if epoch % 5 == 0 or epoch == args.epochs:
            result  = validate(model, val_loader, DEVICE, class_names)
            metrics = print_metrics(result, class_names)
            history.append({"epoch": epoch, "loss": avg_loss, **metrics})

            if metrics["map50"] > best_map50:
                best_map50 = metrics["map50"]
                torch.save(model.state_dict(), ckpt_path)
                print(f"  ✓ Saved best checkpoint  (mAP@50 = {best_map50:.3f})")
        else:
            dt = time.time() - t0
            print(f"Epoch {epoch:3d}/{args.epochs}  loss={avg_loss:.4f}  ({dt:.1f}s)")

    # ── final summary ──
    print(f"\nTraining complete.")
    print(f"Best mAP@50 : {best_map50:.3f}")
    print(f"Checkpoint  : {ckpt_path}")

    # save history
    import json
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"History     : {out_dir / 'history.json'}")


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Faster R-CNN Helmet Detector")
    parser.add_argument("--data-yaml",  default=DEFAULT_DATA_YAML,  help="Path to data.yaml")
    parser.add_argument("--epochs",     type=int,   default=DEFAULT_EPOCHS)
    parser.add_argument("--batch",      type=int,   default=DEFAULT_BATCH)
    parser.add_argument("--img-size",   type=int,   default=DEFAULT_IMG_SIZE)
    parser.add_argument("--lr",         type=float, default=DEFAULT_LR)
    parser.add_argument("--output",     default=DEFAULT_OUTPUT,      help="Output directory")
    parser.add_argument("--eval-only",  action="store_true",          help="Skip training, just validate")
    args = parser.parse_args()
    main(args)
