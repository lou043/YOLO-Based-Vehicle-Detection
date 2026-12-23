# Vehicle Detection Security Pipeline

This package implements the assignment pipeline:

`data preparation -> YOLOv8 training -> evaluation -> robustness -> Grad-CAM -> report`

Use only data and results produced by your own experiments. Do not copy the example numbers in a report; the scripts create fresh CSV/JSON files from your run.

## 1. Environment

Python 3.10+ is recommended. A CUDA GPU is helpful but not required.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Dataset layout

The recommended layout is standard YOLO format:

```text
data/traffic/
  images/train/*.jpg
  images/val/*.jpg
  labels/train/*.txt
  labels/val/*.txt
```

Each label line is `class_id x_center y_center width height`, normalized to 0--1.

If the dataset uses `valid/` rather than `val/`, either rename that folder or pass `--val-dir valid` to the preparation script.

## 3. Prepare and validate the dataset

```bash
python src/prepare_dataset.py \
  --root data/traffic \
  --names car bus truck motorcycle
```

This writes `data/traffic/data.yaml`, checks missing labels, malformed boxes, and class IDs, and prints the class distribution. Adjust `--names` to match the actual dataset annotation order.

## 4. Train three baseline configurations

```bash
python src/train.py --data data/traffic/data.yaml --model yolov8n.pt --epochs 50 --device 0
```

The script runs three controlled configurations:

| Run | Main change |
|---|---|
| `baseline` | default learning rate and augmentation |
| `low_lr` | lower initial learning rate |
| `strong_aug` | stronger mosaic/mixup augmentation |

For a CPU test, use `--device cpu --epochs 3 --imgsz 320` first. For the final experiment, keep the same seed, image size, epoch count, and hardware across all three runs.

## 5. Evaluate the best model

```bash
python src/evaluate.py \
  --weights runs/detect/traffic_baseline/weights/best.pt \
  --data data/traffic/data.yaml \
  --project runs/evaluation --name baseline
```

Ultralytics saves precision, recall, mAP@0.5, mAP@0.5:0.95, PR curves, and a confusion matrix. The script also writes a compact `metrics.json`.

Compare all three runs:

```bash
python src/compare_runs.py \
  --runs runs/detect/traffic_baseline runs/detect/traffic_low_lr runs/detect/traffic_strong_aug \
  --output runs/evaluation/hyperparameter_comparison.csv
```

## 6. Robustness experiments

The script creates perturbed copies of the validation set using Gaussian noise, fog-like veil, and brightness reduction, then evaluates the same weights on each condition.

```bash
python src/robustness.py \
  --weights runs/detect/traffic_baseline/weights/best.pt \
  --data data/traffic/data.yaml \
  --val-images data/traffic/images/val \
  --val-labels data/traffic/labels/val \
  --output runs/robustness
```

It writes `robustness_metrics.csv` and computes the absolute and relative mAP decline from the clean validation set. Interpret large declines as operational risk, not merely as a lower score.

## 7. Grad-CAM / interpretability

Install the optional interpretability dependency if needed:

```bash
pip install grad-cam
```

Then generate heatmaps for representative images:

```bash
python src/gradcam.py \
  --weights runs/detect/traffic_baseline/weights/best.pt \
  --images data/traffic/images/val/*.jpg \
  --output runs/interpretability
```

Inspect whether activation is concentrated on vehicle pixels or on road markings, sky, shadows, construction barriers, and other background cues. Select at least three correct detections and three failure cases for the report.

## 8. Suggested report tables

Record the generated files rather than manually inventing values:

- `hyperparameter_comparison.csv`: three training configurations.
- `metrics.json`: clean validation metrics.
- `robustness_metrics.csv`: clean versus perturbed performance.
- `runs/detect/*/results.png`: loss and metric curves.
- `runs/detect/*/confusion_matrix.png`: confusion matrix.
- `runs/detect/*/PR_curve.png`: PR curve.
- `runs/interpretability/*.jpg`: Grad-CAM examples.

## 9. Academic interpretation checklist

Discuss: dataset bias and surveillance privacy; false negatives near pedestrians or workers; false positives that could trigger unnecessary braking or alarms; uncertainty under weather and occlusion; human review; data retention and access control; and the fact that mAP alone does not establish safety.

