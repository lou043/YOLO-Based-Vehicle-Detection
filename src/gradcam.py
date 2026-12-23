"""Generate approximate feature activation heatmaps for visual inspection.

This is an interpretability aid, not a proof of causal reasoning. It overlays
the last convolutional feature map and should be discussed together with detections.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from xml.parsers.expat import model
import cv2, numpy as np, torch
from ultralytics import YOLO

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True)
    ap.add_argument("--images", nargs="+", required=True); ap.add_argument("--output", type=Path, default=Path("runs/interpretability"))
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    net = model.model

    net.requires_grad_(True)
    net.eval()
    target = net.model[-2]
    if target is None: raise RuntimeError("No convolution layer found")
    activations, gradients = [], []
    target.register_forward_hook(lambda m, i, o: activations.append(o))
    target.register_full_backward_hook(lambda m, gi, go: gradients.append(go[0]))
    for path in args.images:
        activations.clear(); gradients.clear(); net.zero_grad(set_to_none=True)
        bgr = cv2.imread(path); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        x = x.to(next(net.parameters()).device)

        with torch.enable_grad():
            out = net(x)
            raw = out[0] if isinstance(out, (tuple, list)) else out

            if torch.is_tensor(raw):
                score = raw.mean()
            else:
                score = sum(v.mean() for v in raw if torch.is_tensor(v))

            score.backward()
        a, g = activations[0].detach()[0], gradients[0].detach()[0]
        weights = g.mean(dim=(1, 2), keepdim=True); cam = torch.relu((weights * a).sum(0)).cpu().numpy()
        cam = cv2.resize(cam, (bgr.shape[1], bgr.shape[0])); cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(bgr, 0.55, heat, 0.45, 0)
        cv2.imwrite(str(args.output / f"{Path(path).stem}_gradcam.jpg"), overlay)
    print(f"Saved heatmaps to {args.output}")

if __name__ == "__main__": main()
