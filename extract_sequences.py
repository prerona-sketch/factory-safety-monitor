import os
import csv
import cv2
import numpy as np

# Paths
csv_path = "fall_dataset/video_splits.csv"
output_path = "fall_dataset/sequences"

# Sequence settings
sequence_length = 16
stride = 8
image_size = 224

# Create output folders
for split in ["train", "val", "test"]:
    for label in ["fall", "normal"]:
        os.makedirs(
            os.path.join(output_path, split, label),
            exist_ok=True
        )

# Read video split information
with open(csv_path, "r") as file:
    reader = csv.DictReader(file)
    videos = list(reader)

total_sequences = 0

for video_index, item in enumerate(videos):

    video_path = item["video_path"]
    label = int(item["label"])
    split = item["split"]

    class_name = "fall" if label == 1 else "normal"

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Could not open:", video_path)
        continue

    frames = []

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.resize(
            frame,
            (image_size, image_size)
        )

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        frames.append(frame)

    cap.release()

    # Extract overlapping sequences
    sequence_count = 0

    for start in range(
        0,
        len(frames) - sequence_length + 1,
        stride
    ):

        sequence = frames[
            start:start + sequence_length
        ]

        sequence = np.array(sequence, dtype=np.uint8)

        filename = (
            f"video{video_index + 1}_"
            f"seq{sequence_count + 1}.npy"
        )

        save_path = os.path.join(
            output_path,
            split,
            class_name,
            filename
        )

        np.save(save_path, sequence)

        sequence_count += 1
        total_sequences += 1

    print(
        f"{os.path.basename(video_path)}: "
        f"{sequence_count} sequences"
    )

print("\nFrame extraction completed!")
print("Total sequences:", total_sequences)
print("Saved inside:", output_path)
