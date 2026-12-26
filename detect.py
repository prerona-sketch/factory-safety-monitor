import cv2
from ultralytics import YOLO

model = YOLO("best.pt")
cap = cv2.VideoCapture("site.mp4")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    result = model(frame, conf=0.4, verbose=False)[0]
    cv2.imshow("Safety monitor", result.plot())
    if cv2.waitKey(1) == ord("q"):   # press q to quit
        break

cap.release()
cv2.destroyAllWindows()