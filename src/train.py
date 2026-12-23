"""Run reproducible YOLOv8 experiments."""
from __future__ import annotations
import argparse
from ultralytics import YOLO

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", choices=["baseline", "low_lr", "strong_aug"], default=None)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--no-val", action="store_true", help="skip validation during training to reduce MPS runtime")
    args = ap.parse_args()
    experiments = {
        "baseline": dict(lr0=0.01, lrf=0.01, mosaic=1.0, mixup=0.0),
        "low_lr": dict(lr0=0.003, lrf=0.01, mosaic=1.0, mixup=0.0),
        "strong_aug": dict(lr0=0.01, lrf=0.01, mosaic=1.0, mixup=0.15, degrees=8.0, scale=0.7),
    }
    for name, overrides in experiments.items():
        if args.only and name != args.only:
            continue
        print(f"\n=== {name} ===")
        model = YOLO(args.model)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            seed=args.seed,
            project="runs/detect",
            name=f"traffic_{name}_adamw",
            plots=True,
            optimizer="AdamW",
            workers=args.workers,
            val=not args.no_val,
            **overrides
        )

if __name__ == "__main__":
    main()
