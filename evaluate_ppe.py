"""Evaluates the PPE model on a split and saves per-class results."""
import argparse
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from config import DEFAULT_YOLO_MODEL, ROOT, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLO PPE model.")
    parser.add_argument("--model", type=Path, default=DEFAULT_YOLO_MODEL)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "datasets" / "construction-ppe-split" / "data.yaml",
    )
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=ROOT / "ppe_test_results.csv")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model = YOLO(str(args.model))
    m = model.val(data=str(args.data), split=args.split, imgsz=args.imgsz, device=device)

    rows = []
    for i, c in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        rows.append([model.names[int(c)], p, r, ap50, ap])
    rows.append(["ALL", *m.box.mean_results()])

    table = pd.DataFrame(
        rows, columns=["class", "precision", "recall", "mAP50", "mAP50_95"]
    ).round(3)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
