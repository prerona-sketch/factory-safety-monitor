"""Split a YOLO construction-PPE dataset into train/val/test without hardcoded paths.

Warning: If multiple images are frames from the same video or camera scene,
random image-level shuffling can leak near-identical frames across splits and
inflate test metrics. Pass ``--group-sep`` (e.g. ``_frame_``) to group frames
from the same source prefix into the same split.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import random
import shutil
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_dataset(
    source: Path,
    dest: Path,
    train_count: int = 700,
    val_count: int = 150,
    test_count: int = 150,
    seed: int = 42,
    group_sep: str = "",
) -> None:
    with open(source / "data.yaml", "r") as f:
        data = yaml.safe_load(f)
    names = data["names"]

    images = []
    for split in ("train", "val"):
        image_dir = source / "images" / split
        label_dir = source / "labels" / split
        if not image_dir.exists():
            continue
        for img in sorted(image_dir.iterdir()):
            if img.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label = label_dir / f"{img.stem}.txt"
            if not label.exists():
                raise FileNotFoundError(f"Missing label for image: {img.name}")
            images.append((img, label))

    expected = train_count + val_count + test_count
    if len(images) != expected:
        raise ValueError(f"Expected {expected} images, found {len(images)}")

    stems = [img.stem for img, _ in images]
    if len(stems) != len(set(stems)):
        raise ValueError("Duplicate image filenames found!")

    rng = random.Random(seed)
    if group_sep:
        groups = defaultdict(list)
        for item in images:
            key = item[0].stem.split(group_sep, 1)[0]
            groups[key].append(item)
        group_keys = list(groups.keys())
        rng.shuffle(group_keys)
        ordered = []
        for k in group_keys:
            ordered.extend(groups[k])
        print(f"Grouped {len(images)} images into {len(groups)} groups using '{group_sep}'.")
    else:
        print(
            "Warning: splitting by individual image (no --group-sep). "
            "Verify frames from the same video are not split across train/val/test."
        )
        ordered = list(images)
        rng.shuffle(ordered)

    splits = {
        "train": ordered[:train_count],
        "val": ordered[train_count : train_count + val_count],
        "test": ordered[train_count + val_count :],
    }

    if dest.exists():
        raise FileExistsError(
            f"Output folder already exists: {dest}\nRename or remove it first."
        )

    for split, files in splits.items():
        (dest / "images" / split).mkdir(parents=True, exist_ok=True)
        (dest / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img, label in files:
            shutil.copy2(img, dest / "images" / split / img.name)
            shutil.copy2(label, dest / "labels" / split / label.name)

    new_data = {
        "path": dest.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(names),
        "names": names,
    }
    with open(dest / "data.yaml", "w") as f:
        yaml.safe_dump(new_data, f, sort_keys=False)

    print("Dataset split completed!")
    for split, files in splits.items():
        print(f"{split}: {len(files)} images")
    print(f"Output location: {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split a YOLO PPE dataset.")
    parser.add_argument("--source", type=Path, default=Path("datasets/construction-ppe"))
    parser.add_argument("--dest", type=Path, default=Path("datasets/construction-ppe-split"))
    parser.add_argument("--train", type=int, default=700)
    parser.add_argument("--val", type=int, default=150)
    parser.add_argument("--test", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group-sep",
        default="",
        help="Optional filename separator to keep frames from the same source together.",
    )
    args = parser.parse_args()
    split_dataset(
        args.source, args.dest, args.train, args.val, args.test, args.seed, args.group_sep
    )


if __name__ == "__main__":
    main()
