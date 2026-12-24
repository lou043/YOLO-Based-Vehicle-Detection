# Vehicle Detection Security Pipeline

This package implements the assignment pipeline:

`data preparation -> YOLOv8 training -> evaluation -> robustness -> Grad-CAM -> report`

Use only data and results produced by your own experiments. Do not copy the example numbers in a report; the scripts create fresh CSV/JSON files from your run.

## 1. Environment

Python 3.9+ is supported. CUDA is not required; this project was run on Apple MPS.

```bash
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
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
python3 src/prepare_dataset.py \
  --root src/UA-DETRAC-DATASET-10K-1 \
  --names car heavy
```

The experiment uses two classes, `car` and `heavy`, from the downloaded UA-DETRAC-derived export. Do not replace these with four classes unless you use a different dataset.

## 4. Train three baseline configurations

```bash
python3 src/train.py --data ./src/UA-DETRAC-DATASET-10K-1/data.yaml --model yolov8n.pt --epochs 5 --imgsz 320 --batch 4 --device mps
```

The command above runs the matched five-epoch comparison used in the report. The script runs three controlled configurations:

| Run | Main change |
|---|---|
| `baseline` | default learning rate and augmentation |
| `low_lr` | lower initial learning rate |
| `strong_aug` | mixup 0.15, rotation 8 degrees, scale 0.7 |

Use `--only strong_aug` to run one configuration without repeating the other two. Keep the seed, image size, epoch count, optimizer, and hardware matched when comparing runs.

The final headline model was trained separately with the baseline configuration for 10 epochs. The checked-in evaluation artifacts for that run are named `traffic_baseline_10ep_adamw`.

## 5. Evaluate the best model

```bash
python3 src/evaluate.py \
  --weights runs/detect/runs/detect/traffic_baseline_10ep_adamw/weights/best.pt \
  --data ./src/UA-DETRAC-DATASET-10K-1/data.yaml \
  --project runs/evaluation --name baseline-10ep --device mps
```

Ultralytics saves precision, recall, mAP@0.5, mAP@0.5:0.95, PR curves, and a confusion matrix. The script also writes a compact `metrics.json`.

Compare all three runs:

```bash
python3 src/compare_runs.py \
  --runs runs/archive_old/traffic_baseline_adamw runs/archive_old/traffic_low_lr_adamw runs/detect/runs/detect/traffic_strong_aug_adamw-2 \
  --output runs/evaluation/hyperparameter_comparison_adamw.csv
```

## 6. Robustness experiments

The script creates perturbed copies of the validation set using Gaussian noise, fog-like veil, and brightness reduction, then evaluates the same weights on each condition.

```bash
python3 src/robustness.py \
  --weights runs/detect/runs/detect/traffic_baseline_10ep_adamw/weights/best.pt \
  --data ./src/UA-DETRAC-DATASET-10K-1/data.yaml \
  --val-images ./src/UA-DETRAC-DATASET-10K-1/valid/images \
  --val-labels ./src/UA-DETRAC-DATASET-10K-1/valid/labels \
  --output runs/robustness_10ep --device mps
```

It writes `robustness_metrics.csv` and computes the absolute and relative mAP decline from the clean validation set. Interpret large declines as operational risk, not merely as a lower score.

## 7. Grad-CAM / interpretability

Install the optional interpretability dependency if needed:

```bash
pip install grad-cam
```

Then generate heatmaps for representative images:

```bash
python3 src/gradcam.py \
  --weights runs/detect/runs/detect/traffic_baseline_10ep_adamw/weights/best.pt \
  --images ./src/UA-DETRAC-DATASET-10K-1/valid/images/*.jpg \
  --output runs/interpretability_class_score
```

Generate side-by-side clean/noise/fog/low-light examples:

```bash
python3 src/save_perturbed_examples.py \
  --weights runs/detect/runs/detect/traffic_baseline_10ep_adamw/weights/best.pt \
  --images ./src/UA-DETRAC-DATASET-10K-1/valid/images/*.jpg \
  --output results/perturbation_examples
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
- `runs/interpretability_class_score/*.jpg`: class-score Grad-CAM examples.
- `results/perturbation_examples/*.jpg`: side-by-side perturbation examples.

## 9. Academic interpretation checklist

Discuss: dataset bias and surveillance privacy; false negatives near pedestrians or workers; false positives that could trigger unnecessary braking or alarms; uncertainty under weather and occlusion; human review; data retention and access control; and the fact that mAP alone does not establish safety.

