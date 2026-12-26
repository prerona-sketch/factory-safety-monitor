
import cv2
import os

folders = {
    "Fall": "fall_dataset/videos/fall",
    "Normal": "fall_dataset/videos/adl"
}

total = 0
failed = []

for category, folder in folders.items():
    print(f"\nChecking {category} videos...")

    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".mp4"):
            continue

        path = os.path.join(folder, filename)
        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            failed.append(filename)
            print(f"FAILED: {filename}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = 0
        first_frame = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frames += 1
            if first_frame is None:
                first_frame = frame

        cap.release()

        if frames == 0:
            failed.append(filename)
            print(f"FAILED: {filename} - no readable frames")
        else:
            height, width = first_frame.shape[:2]
            print(f"{filename}: {frames} frames, {width}x{height}, {fps:.2f} FPS")

        total += 1

print("\n========== SUMMARY ==========")
print("Videos checked:", total)
print("Failed videos:", len(failed))
print("Failed files:", failed)
