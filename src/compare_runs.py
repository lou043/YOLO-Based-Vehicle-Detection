"""Extract metrics from Ultralytics results.csv files."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    for run in args.runs:
        csv = run / "results.csv"
        if not csv.exists():
            raise FileNotFoundError(csv)
        df = pd.read_csv(csv)
        row = df.iloc[-1]
        def get(name: str):
            matches = [c for c in df.columns if c.strip() == name]
            return float(row[matches[0]]) if matches else None
        rows.append({"run": run.name, "precision": get("metrics/precision(B)"),
                     "recall": get("metrics/recall(B)"), "map50": get("metrics/mAP50(B)"),
                     "map50_95": get("metrics/mAP50-95(B)"), "final_train_box_loss": get("train/box_loss")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__ == "__main__":
    main()
