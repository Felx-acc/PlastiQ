import json
import os
import numpy as np
import tensorflow as tf
from PIL import Image

DATASET_DIR = "dataset"
MODEL_PATH = os.path.join("model", "plastiq_cnn_model.keras")
CLASS_NAMES_PATH = os.path.join("model", "class_names.json")

IMG_SIZE = (224, 224)
VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Model tidak ditemukan di: {MODEL_PATH}")
        return

    if os.path.exists(CLASS_NAMES_PATH):
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            class_names = json.load(f)
    else:
        class_names = sorted([
            d for d in os.listdir(DATASET_DIR)
            if os.path.isdir(os.path.join(DATASET_DIR, d))
        ])

    model = tf.keras.models.load_model(MODEL_PATH)

    y_true = []
    y_pred = []
    y_conf = []
    class_counts = {}

    rng = np.random.default_rng(42)

    for class_idx, cname in enumerate(class_names):
        cdir = os.path.join(DATASET_DIR, cname)
        if not os.path.isdir(cdir):
            class_counts[cname] = 0
            continue

        files = sorted([
            f for f in os.listdir(cdir)
            if f.lower().endswith(VALID_EXTS) and not f.startswith(".")
        ])
        class_counts[cname] = len(files)

        if len(files) == 0:
            continue

        val_count = max(1, int(round(len(files) * 0.2)))
        val_indices = set(rng.choice(len(files), size=val_count, replace=False).tolist())

        batch_imgs = []
        for i, fname in enumerate(files):
            if i not in val_indices:
                continue
            fpath = os.path.join(cdir, fname)
            try:
                img = Image.open(fpath).convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
                batch_imgs.append(np.asarray(img, dtype=np.float32))
            except Exception:
                continue

        if not batch_imgs:
            continue

        batch_arr = np.stack(batch_imgs, axis=0)
        preds = model.predict(batch_arr, verbose=0)
        pred_indices = np.argmax(preds, axis=1)
        confs = np.max(preds, axis=1)

        y_true.extend([class_idx] * len(batch_imgs))
        y_pred.extend(pred_indices.tolist())
        y_conf.extend(confs.tolist())

    print("=== Jumlah File Per Kelas di Dataset ===")
    for cname, cnt in class_counts.items():
        print(f"- {cname}: {cnt} file")

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_conf = np.array(y_conf)

    overall_acc = np.mean(y_true == y_pred) * 100
    print(f"\nAkurasi Validasi Stratified: {overall_acc:.2f}% ({np.sum(y_true == y_pred)}/{len(y_true)})")
    print(f"Rata-rata Confidence: {np.mean(y_conf) * 100:.2f}%\n")

    print("=== Akurasi & Rata-rata Confidence Per Kelas ===")
    for idx, name in enumerate(class_names):
        mask = y_true == idx
        total = np.sum(mask)
        if total == 0:
            print(f"- {name}: tidak ada sampel validasi")
            continue
        correct = np.sum(y_pred[mask] == idx)
        acc = (correct / total) * 100
        avg_c = np.mean(y_conf[mask]) * 100
        print(f"- {name}: {acc:.2f}% ({correct}/{total}) | avg conf: {avg_c:.2f}%")

    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    print("\n=== Confusion Matrix (Baris = Asli, Kolom = Prediksi) ===")
    header = "Asli \\ Pred | " + " | ".join([f"C{i+1}" for i in range(num_classes)])
    print(header)
    print("-" * len(header))
    for i, name in enumerate(class_names):
        row_str = " | ".join([f"{cm[i, j]:2d}" for j in range(num_classes)])
        print(f"{name[:11]:11s} | {row_str}")


if __name__ == "__main__":
    main()