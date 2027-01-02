from ultralytics import YOLO

model = YOLO("best.pt")
model.predict("datasets/construction-ppe/images/val", conf=0.4, save=True)