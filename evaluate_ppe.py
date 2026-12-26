"""Evaluates the PPE model on the test split and saves per-class results."""
import pandas as pd
from ultralytics import YOLO

DATA = r"datasets\construction-ppe-split\data.yaml"

model = YOLO("best_new_split.pt")
m = model.val(data=DATA, split="test", device="cpu")

rows = []
for i, c in enumerate(m.box.ap_class_index):
    p, r, ap50, ap = m.box.class_result(i)
    rows.append([model.names[int(c)], p, r, ap50, ap])
rows.append(["ALL", *m.box.mean_results()])
table = pd.DataFrame(rows, columns=["class", "precision", "recall", "mAP50", "mAP50_95"]).round(3)
table.to_csv("ppe_test_results.csv", index=False)
print(table.to_string(index=False))
