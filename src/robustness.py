"""Evaluate clean validation images and controlled visual perturbations."""
from __future__ import annotations
import argparse, shutil, tempfile
from pathlib import Path
import cv2, numpy as np, pandas as pd, yaml
from ultralytics import YOLO

def perturb(img: np.ndarray, kind: str, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "clean": return img
    if kind == "gaussian_noise":
        noise = rng.normal(0, 25, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if kind == "brightness_reduction": return np.clip(img.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)
    if kind == "fog":
        h, w = img.shape[:2]
        veil = np.full((h, w, 3), 225, dtype=np.float32)
        return np.clip(img.astype(np.float32) * 0.55 + veil * 0.45, 0, 255).astype(np.uint8)
    raise ValueError(kind)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--val-images", type=Path, required=True); ap.add_argument("--val-labels", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("runs/robustness")); ap.add_argument("--device", default="0")
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights); rows = []
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        for kind in ("clean", "gaussian_noise", "fog", "brightness_reduction"):
            img_dir, lab_dir = base / kind / "images" / "val", base / kind / "labels" / "val"
            img_dir.mkdir(parents=True); lab_dir.mkdir(parents=True)
            for image in sorted(args.val_images.iterdir()):
                if image.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}: continue
                arr = cv2.imread(str(image)); cv2.imwrite(str(img_dir / image.name), perturb(arr, kind))
                label = args.val_labels / f"{image.stem}.txt"
                if label.exists(): shutil.copy2(label, lab_dir / label.name)
            cfg = {"path": str(base / kind), "train": "images/val", "val": "images/val", "names": yaml.safe_load(Path(args.data).read_text())["names"]}
            cfg_path = base / f"{kind}.yaml"; cfg_path.write_text(yaml.safe_dump(cfg))
            r = model.val(data=str(cfg_path), split="val", device=args.device, project=str(args.output), name=kind, plots=True)
            rows.append({"condition": kind, "precision": float(r.box.mp), "recall": float(r.box.mr), "map50": float(r.box.map50), "map50_95": float(r.box.map)})
    df = pd.DataFrame(rows); clean = float(df.loc[df.condition == "clean", "map50"].iloc[0])
    df["map50_absolute_decline"] = clean - df["map50"]
    df["map50_relative_decline_percent"] = 100 * (clean - df["map50"]) / max(clean, 1e-9)
    df.to_csv(args.output / "robustness_metrics.csv", index=False); print(df.to_string(index=False))

if __name__ == "__main__": main()
