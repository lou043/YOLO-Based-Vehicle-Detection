"""Class-score Grad-CAM for YOLOv8 detection, for visual inspection only."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--output", type=Path, default=Path("runs/interpretability_class_score"))
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    detector = YOLO(args.weights)
    net = YOLO(args.weights).model.float().cpu().eval()
    net.requires_grad_(True)
    activations = []

    def hook(_module, _inputs, output):
        output.retain_grad()
        activations.append(output)

    for index in net.model[-1].f:
        net.model[index].register_forward_hook(hook)

    for path in args.images:
        bgr = cv2.imread(path)
        if bgr is None:
            print(f"Could not read {path}")
            continue

        image = LetterBox((args.imgsz, args.imgsz), auto=True, stride=32)(image=bgr)
        x = torch.from_numpy(image[..., ::-1].copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        activations.clear()
        net.zero_grad(set_to_none=True)

        output = net(x)
        raw = output[0] if isinstance(output, (tuple, list)) else output
        class_scores = raw[0, 4:, :]
        selected = class_scores[class_scores > args.conf]
        if selected.numel() == 0:
            print(f"No detections above {args.conf}: {path}")
            continue
        selected.sum().backward()

        height, width = image.shape[:2]
        cam = np.zeros((height, width), np.float32)
        for activation in activations:
            weights = activation.grad.mean(dim=(2, 3), keepdim=True)
            layer = torch.relu((weights * activation).sum(1))[0].detach().numpy()
            layer = cv2.resize(layer / (layer.max() + 1e-8), (width, height))
            cam = np.maximum(cam, layer)

        heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(image, 0.55, heat, 0.45, 0)
        boxes = detector.predict(image, imgsz=args.imgsz, conf=args.conf, device="cpu", verbose=False)[0]
        panel = np.hstack([boxes.plot(), overlay])
        cv2.imwrite(str(args.output / f"{Path(path).stem}_class_score_gradcam.jpg"), panel)

    print(f"Saved heatmaps to {args.output}")


if __name__ == "__main__":
    main()
