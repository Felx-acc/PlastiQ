
import os
import random
import shutil

DATASET_DIR = "dataset"
OUTPUT_DIR = "dataset_split"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
SEED = 42

VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

random.seed(SEED)


def main():
    if os.path.exists(OUTPUT_DIR):
        print("Folder dataset_split sudah ada.")
        print("Hentikan proses agar data yang sudah ada tidak tertimpa.")
        return

    class_names = sorted([
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    ])

    total_train = 0
    total_val = 0
    total_test = 0

    for cname in class_names:
        class_dir = os.path.join(DATASET_DIR, cname)

        files = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith(VALID_EXTS)
            and not f.startswith(".")
        ]

        random.shuffle(files)

        n = len(files)
        train_count = int(n * TRAIN_RATIO)
        val_count = int(n * VAL_RATIO)

        train_files = files[:train_count]
        val_files = files[train_count:train_count + val_count]
        test_files = files[train_count + val_count:]

        splits = {
            "train": train_files,
            "validation": val_files,
            "test": test_files
        }

        for split_name, split_files in splits.items():
            target_dir = os.path.join(
                OUTPUT_DIR, split_name, cname
            )
            os.makedirs(target_dir, exist_ok=True)

            for filename in split_files:
                source = os.path.join(class_dir, filename)
                destination = os.path.join(target_dir, filename)
                shutil.copy2(source, destination)

        total_train += len(train_files)
        total_val += len(val_files)
        total_test += len(test_files)

        print(
            f"{cname}: "
            f"Train={len(train_files)}, "
            f"Validation={len(val_files)}, "
            f"Test={len(test_files)}"
        )

    print("\n=== TOTAL PEMBAGIAN DATASET ===")
    print(f"Training   : {total_train} gambar")
    print(f"Validation : {total_val} gambar")
    print(f"Testing    : {total_test} gambar")
    print(f"Total      : {total_train + total_val + total_test} gambar")

    print("\nDataset berhasil disalin ke:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
