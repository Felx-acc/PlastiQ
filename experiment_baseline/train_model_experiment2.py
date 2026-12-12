
import json
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

TRAIN_DIR = "dataset_split/train"
VAL_DIR = "dataset_split/validation"

MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "plastiq_experiment2_model.keras")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "experiment2_class_names.json")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30
SEED = 42

VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def compute_balanced_class_weights(dataset_dir, class_names):
    counts = []

    for cname in class_names:
        cdir = os.path.join(dataset_dir, cname)

        files = [
            f for f in os.listdir(cdir)
            if f.lower().endswith(VALID_EXTS)
            and not f.startswith(".")
        ]

        counts.append(len(files))

    total_files = sum(counts)
    num_classes = len(class_names)
    class_weight = {}

    for idx, cnt in enumerate(counts):
        if cnt > 0:
            raw_weight = total_files / (num_classes * cnt)
            class_weight[idx] = float(min(raw_weight, 3.0))
        else:
            class_weight[idx] = 1.0

    print("Jumlah data & class_weight per kelas:")

    for idx, cname in enumerate(class_names):
        print(
            f"{cname}: {counts[idx]} file "
            f"-> weight {class_weight[idx]:.2f}"
        )

    return class_weight


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        seed=SEED
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)

    print("Kelas terdeteksi:", class_names)

    if val_ds.class_names != class_names:
        raise ValueError("Urutan kelas training dan validation berbeda.")

    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    class_weight = compute_balanced_class_weights(
        TRAIN_DIR, class_names
    )

    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.cache().shuffle(
        500, seed=SEED
    ).prefetch(buffer_size=AUTOTUNE)

    val_ds = val_ds.cache().prefetch(
        buffer_size=AUTOTUNE
    )

    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ])

    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    base_model.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))

    x = data_augmentation(inputs)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax"
    )(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=1e-3
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weight,
        callbacks=callbacks
    )

    loss, val_acc = model.evaluate(val_ds, verbose=0)

    print(f"Akurasi Validasi Terbaik: {val_acc * 100:.2f}%")
    print(f"Loss Validasi: {loss:.4f}")
    print(f"Model eksperimen 2 tersimpan di: {MODEL_PATH}")
    print(f"Daftar kelas tersimpan di: {CLASS_NAMES_PATH}")


if __name__ == "__main__":
    main()
