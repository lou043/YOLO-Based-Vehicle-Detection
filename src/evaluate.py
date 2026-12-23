"""Evaluate one model and save report-friendly metrics."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from ultralytics import YOLO

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--project", default="runs/evaluation")
    ap.add_argument("--name", default="evaluation")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    out = Path(args.project) / args.name
    out.mkdir(parents=True, exist_ok=True)
    result = YOLO(args.weights).val(data=args.data, split="val", device=args.device,
                                   project=args.project, name=args.name, plots=True)
    metrics = {"precision": float(result.box.mp), "recall": float(result.box.mr),
               "map50": float(result.box.map50), "map50_95": float(result.box.map)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
