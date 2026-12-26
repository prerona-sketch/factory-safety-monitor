
import os
import csv
import random

random.seed(42)

base_path = "fall_dataset/videos"

fall_folder = os.path.join(base_path, "fall")
adl_folder = os.path.join(base_path, "adl")

# Collect video filenames
fall_videos = [
    os.path.join(fall_folder, f)
    for f in os.listdir(fall_folder)
    if f.endswith(".mp4")
]

adl_videos = [
    os.path.join(adl_folder, f)
    for f in os.listdir(adl_folder)
    if f.endswith(".mp4")
]


def split_videos(videos, label):
    random.shuffle(videos)

    total = len(videos)

    train_end = int(total * 0.70)
    val_end = train_end + int(total * 0.15)

    train = [(v, label, "train") for v in videos[:train_end]]
    val = [(v, label, "val") for v in videos[train_end:val_end]]
    test = [(v, label, "test") for v in videos[val_end:]]

    return train + val + test


# Fall = 1, Normal = 0
fall_data = split_videos(fall_videos, 1)
adl_data = split_videos(adl_videos, 0)

dataset = fall_data + adl_data
random.shuffle(dataset)

# Save split information
output_file = "fall_dataset/video_splits.csv"

with open(output_file, "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow(["video_path", "label", "split"])

    writer.writerows(dataset)

print("Dataset splitting completed!")

for split in ["train", "val", "test"]:
    fall_count = sum(
        1 for v, label, s in dataset
        if label == 1 and s == split
    )

    normal_count = sum(
        1 for v, label, s in dataset
        if label == 0 and s == split
    )

    print(f"\n{split.upper()}")
    print("Fall videos:", fall_count)
    print("Normal videos:", normal_count)
    print("Total videos:", fall_count + normal_count)

print("\nSaved:", output_file)
