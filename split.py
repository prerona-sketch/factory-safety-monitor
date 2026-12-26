
from pathlib import Path
import random
import shutil
import yaml

# 1. Dataset paths
SOURCE = Path(r"E:\Helmet\datasets\construction-ppe")
DEST = Path(r"E:\Helmet\datasets\construction-ppe-split")

# 2. Split configuration
SEED = 42

TRAIN_COUNT = 700
VAL_COUNT = 150
TEST_COUNT = 150

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 3. Read existing YAML
with open(SOURCE / "data.yaml", "r") as f:
    data = yaml.safe_load(f)

names = data["names"]

# 4. Collect all images from train and val
images = []

for split in ["train", "val"]:
    image_dir = SOURCE / "images" / split
    label_dir = SOURCE / "labels" / split

    for img in image_dir.iterdir():
        if img.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label = label_dir / (img.stem + ".txt")

        if not label.exists():
            raise FileNotFoundError(
                f"Missing label for image: {img.name}"
            )

        images.append((img, label))

# 5. Check total image count
expected = TRAIN_COUNT + VAL_COUNT + TEST_COUNT

if len(images) != expected:
    raise ValueError(
        f"Expected {expected} images, found {len(images)}"
    )

# Check duplicate filenames
stems = [img.stem for img, label in images]

if len(stems) != len(set(stems)):
    raise ValueError("Duplicate image filenames found!")

# 6. Shuffle images using fixed seed
random.seed(SEED)
random.shuffle(images)

# 7. Create three splits
train_data = images[:TRAIN_COUNT]

val_data = images[TRAIN_COUNT:TRAIN_COUNT + VAL_COUNT]

test_data = images[TRAIN_COUNT + VAL_COUNT:]

splits = {
    "train": train_data,
    "val": val_data,
    "test": test_data
}

# 8. Create output folders
if DEST.exists():
    raise FileExistsError(
        f"Output folder already exists: {DEST}\n"
        "Rename or remove it before running again."
    )

for split in splits:
    (DEST / "images" / split).mkdir(
        parents=True, exist_ok=True
    )

    (DEST / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )

# 9. Copy images and corresponding labels
for split, files in splits.items():

    for img, label in files:

        shutil.copy2(
            img,
            DEST / "images" / split / img.name
        )

        shutil.copy2(
            label,
            DEST / "labels" / split / label.name
        )

# 10. Create new YAML file
new_data = {
    "path": DEST.as_posix(),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": len(names),
    "names": names
}

with open(DEST / "data.yaml", "w") as f:
    yaml.safe_dump(
        new_data,
        f,
        sort_keys=False
    )

# 11. Print results
print("\nDataset split completed!")

for split, files in splits.items():
    print(f"{split}: {len(files)} images")

print(f"\nOutput location: {DEST}")
print("New YAML file:", DEST / "data.yaml")
