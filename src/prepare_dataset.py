"""Validate a YOLO dataset and create its data.yaml."""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--val-dir", default="val")
    args = ap.parse_args()
    root = args.root.resolve()
    bad, counts = [], [0] * len(args.names)
    for split in ("train", args.val_dir):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        if not image_dir.exists():
            raise FileNotFoundError(image_dir)
        for image in sorted(image_dir.glob("*")):
            if image.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            label = label_dir / f"{image.stem}.txt"
            if not label.exists():
                bad.append(f"missing label: {label}")
                continue
            for line_no, line in enumerate(label.read_text().splitlines(), 1):
                parts = line.split()
                if len(parts) != 5:
                    bad.append(f"{label}:{line_no}: expected 5 columns")
                    continue
                try:
                    cls, *box = map(float, parts)
                except ValueError:
                    bad.append(f"{label}:{line_no}: non-numeric value")
                    continue
                if cls != int(cls) or not 0 <= int(cls) < len(args.names):
                    bad.append(f"{label}:{line_no}: invalid class {cls}")
                if any(v < 0 or v > 1 for v in box):
                    bad.append(f"{label}:{line_no}: box outside [0,1]")
                if 0 <= int(cls) < len(args.names):
                    counts[int(cls)] += 1
    config = {"path": str(root), "train": "images/train", "val": f"images/{args.val_dir}", "names": dict(enumerate(args.names))}
    (root / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(yaml.safe_dump(config, sort_keys=False))
    print("Object counts:", dict(zip(args.names, counts)))
    if bad:
        print(f"Found {len(bad)} issues; first 20:")
        print("\n".join(bad[:20]))
        raise SystemExit(1)
    print("Dataset validation passed.")

if __name__ == "__main__":
    main()
