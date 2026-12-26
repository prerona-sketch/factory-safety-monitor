
import os
import numpy as np

base_path = "fall_dataset/sequences"

total = 0

for split in ["train", "val", "test"]:
    print(f"\n{split.upper()}")

    for label in ["fall", "normal"]:
        folder = os.path.join(base_path, split, label)

        files = [
            f for f in os.listdir(folder)
            if f.endswith(".npy")
        ]

        print(f"{label}: {len(files)} sequences")
        total += len(files)

        if files:
            sample = np.load(os.path.join(folder, files[0]))

            print(
                "  Sample shape:", sample.shape,
                "| dtype:", sample.dtype
            )

print("\nTotal sequences:", total)
