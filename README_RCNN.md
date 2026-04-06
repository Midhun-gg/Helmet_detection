# Faster R-CNN  —  Helmet Detection (comparison model)

Drop these 3 files at the **root** of your `Midhun-gg/Helmet_detection` repo:

```
Helmet_detection/
├── data.yaml
├── train.py               ← original YOLO trainer
├── detect.py              ← original YOLO detector
├── train_rcnn.py          ← NEW
├── detect_rcnn.py         ← NEW
└── compare_models.py      ← NEW
```

---

## Install dependencies

```bash
pip install torch torchvision tqdm torchmetrics pyyaml pillow ultralytics
```

---

## Train Faster R-CNN

```bash
python train_rcnn.py
```

Key flags:

| Flag | Default | Note |
|------|---------|------|
| `--epochs` | 50 | Match your YOLO run |
| `--batch` | 4 | R-CNN is heavier than YOLO; lower if OOM |
| `--img-size` | 640 | Same as YOLO |
| `--data-yaml` | data.yaml | Same file YOLO uses |
| `--output` | runs/detect/rcnn_helmet | Where checkpoint is saved |

Checkpoint saved to `runs/detect/rcnn_helmet/best_rcnn.pt`.

---

## Run inference

```bash
# single image
python detect_rcnn.py --source path/to/img.jpg

# whole folder
python detect_rcnn.py --source datasets/helmet/images/valid/

# lower confidence threshold
python detect_rcnn.py --source img.jpg --conf 0.3
```

Annotated images are saved to `runs/detect/rcnn_helmet/predictions/`.

---

## Compare both models

After **both** checkpoints exist (`best.pt` and `best_rcnn.pt`):

```bash
python compare_models.py
```

Output looks like:

```
────────────────────────────────────────────
  MODEL COMPARISON  (validation set)
────────────────────────────────────────────
Metric               YOLOv8-nano   Faster-RCNN
────────────────────────────────────────────
mAP@50                     0.862         0.???
mAP@50-95                  0.595         0.???
mAR@100                    0.???         0.???
────────────────────────────────────────────
FPS (val)                   XX.X          X.X
────────────────────────────────────────────
```

---

## Architecture details

| | YOLOv8-nano | Faster R-CNN |
|---|---|---|
| Backbone | YOLOv8 C2f-nano | ResNet-50 + FPN |
| Proposal method | Anchor-free (single pass) | RPN (two-stage) |
| Params | ~3.01 M | ~41 M |
| GFLOPs | ~8.1 | ~134 |
| Speed | Fast | Slower |
| Pretrained on | COCO | COCO |
| Fine-tuned classes | Helmet, No-Helmet | Helmet, No-Helmet |

**Expected tradeoff**: Faster R-CNN typically has higher precision on small objects and tight localisation; YOLO wins on speed. With only 491 training images the gap may be small — the comparison will tell you.

---

## Known issue in original `detect.py`

`os.path.exists(...)` is called but `import os` is missing.  
Add this to the top of `detect.py`:

```python
import os
```
