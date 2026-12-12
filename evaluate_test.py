import json
import numpy as np
import tensorflow as tf


TEST_DIR = "dataset_split/test"

MODEL_PATH = "model/plastiq_experiment2_model.keras"
CLASS_NAMES_PATH = "model/experiment2_class_names.json"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16


print("Memuat model Experiment 2...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r") as file:
    class_names = json.load(file)

print("Model berhasil dimuat.")
print("Daftar kelas:", class_names)


print("\nMemuat test dataset...")

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# Pastikan urutan kelas sama dengan model
if test_ds.class_names != class_names:
    raise ValueError(
        "Urutan kelas pada dataset dan model tidak sama!"
    )

print("Jumlah gambar test:", test_ds.cardinality().numpy() * BATCH_SIZE)


print("\nMelakukan evaluasi model...")

test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)

print("\n===== HASIL EVALUASI TEST =====")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")
print(f"Test Loss     : {test_loss:.4f}")


print("\nMelakukan prediksi...")

predictions = model.predict(test_ds, verbose=1)

y_pred = np.argmax(predictions, axis=1)

# Mengambil label sebenarnya
y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
])



num_classes = len(class_names)

conf_matrix = np.zeros(
    (num_classes, num_classes),
    dtype=int
)

for actual, predicted in zip(y_true, y_pred):
    conf_matrix[actual][predicted] += 1

print("\n===== CONFUSION MATRIX =====")
print("Baris = Kelas sebenarnya")
print("Kolom = Hasil prediksi model")

print(" " * 12, end="")

for i in range(num_classes):
    print(f"{i + 1:5}", end="")

print()

for i, row in enumerate(conf_matrix):
    print(f"Kelas {i + 1:<5}", end="")
    for value in row:
        print(f"{value:5}", end="")
    print()



print("\n===== CLASSIFICATION REPORT =====")

all_precision = []
all_recall = []
all_f1 = []

for i, class_name in enumerate(class_names):

    true_positive = conf_matrix[i][i]

    false_positive = np.sum(conf_matrix[:, i]) - true_positive

    false_negative = np.sum(conf_matrix[i, :]) - true_positive

    support = np.sum(conf_matrix[i, :])

    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive) > 0 else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative) > 0 else 0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0
    )

    all_precision.append(precision)
    all_recall.append(recall)
    all_f1.append(f1_score)

    print(f"\n{class_name}")
    print(f"  Precision : {precision * 100:.2f}%")
    print(f"  Recall    : {recall * 100:.2f}%")
    print(f"  F1-Score  : {f1_score * 100:.2f}%")
    print(f"  Support   : {support}")


macro_precision = np.mean(all_precision)
macro_recall = np.mean(all_recall)
macro_f1 = np.mean(all_f1)

print("\n===== MACRO AVERAGE =====")
print(f"Macro Precision : {macro_precision * 100:.2f}%")
print(f"Macro Recall    : {macro_recall * 100:.2f}%")
print(f"Macro F1-Score  : {macro_f1 * 100:.2f}%")

print("\nEvaluasi test dataset selesai!")
