"""Class-score Grad-CAM for YOLOv8 detection, for visual inspection only."""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--output", type=Path, default=Path("runs/interpretability_class_score"))
    ap.add_argument("--imgsz", type=int, default=320); ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    detector = YOLO(args.weights)
    net = YOLO(args.weights).model.float().cpu().eval(); net.requires_grad_(True)
    store = []
    def hook(_module, _inputs, output):
        output.retain_grad(); store.append(output)
    for i in net.model[-1].f:
        net.model[i].register_forward_hook(hook)
    for path in args.images:
        bgr = cv2.imread(path)
        if bgr is None: print(f"Could not read {path}"); continue
        img = LetterBox((args.imgsz, args.imgsz), auto=True, stride=32)(image=bgr)
        x = torch.from_numpy(img[..., ::-1].copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        store.clear(); net.zero_grad(set_to_none=True)
        out = net(x); raw = out[0] if isinstance(out, (tuple, list)) else out
        scores = raw[0, 4:, :]
        selected = scores[scores > args.conf]
        if selected.numel() == 0: print(f"No detections above {args.conf}: {path}"); continue
        selected.sum().backward()
        h, w = img.shape[:2]; cam = np.zeros((h, w), np.float32)
        for activation in store:
            weights = activation.grad.mean(dim=(2, 3), keepdim=True)
            layer = torch.relu((weights * activation).sum(1))[0].detach().numpy()
            layer = cv2.resize(layer / (layer.max() + 1e-8), (w, h)); cam = np.maximum(cam, layer)
        heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img, 0.55, heat, 0.45, 0)
        boxes = detector.predict(img, imgsz=args.imgsz, conf=args.conf, device="cpu", verbose=False)[0]
        panel = np.hstack([boxes.plot(), overlay])
        cv2.imwrite(str(args.output / f"{Path(path).stem}_class_score_gradcam.jpg"), panel)
    print(f"Saved heatmaps to {args.output}")

if __name__ == "__main__": main()
