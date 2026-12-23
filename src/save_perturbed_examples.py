"""Save clean/noise/fog/low-light comparison panels with detections."""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO
from robustness import perturb

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True); ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--output", type=Path, default=Path("results/perturbation_examples")); ap.add_argument("--imgsz", type=int, default=320); ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True); model = YOLO(args.weights)
    for path in args.images:
        img = cv2.imread(path)
        if img is None: print(f"Could not read {path}"); continue
        panels=[]
        for kind in ("clean", "gaussian_noise", "fog", "brightness_reduction"):
            result=model.predict(perturb(img, kind), imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            panel=result.plot(); cv2.putText(panel, f"{kind}: {len(result.boxes)} detections", (8,24), cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2); panels.append(panel)
        grid=np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
        cv2.imwrite(str(args.output / f"{Path(path).stem}_compare.jpg"), grid)
    print(f"Saved comparisons to {args.output}")

if __name__ == "__main__": main()
