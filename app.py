import io
import json
import os
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image
import tensorflow as tf

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "plastiq_experiment2_model.keras")
CLASS_NAMES_PATH = os.path.join("model", "experiment2_class_names.json")
DATABASE_PATH = os.path.join("database", "plastic.json")

IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.20

model = tf.keras.models.load_model(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

if os.path.exists(CLASS_NAMES_PATH):
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)
else:
    class_names = [
        "1_polyethylene_PET",
        "2_high_density_polyethylene_PE-HD",
        "3_polyvinylchloride_PVC",
        "4_low_density_polyethylene_PE-LD",
        "5_polypropylene_PP",
        "6_polystyrene_PS",
        "7_other_resins",
        "8_no_plastic",
    ]

with open(DATABASE_PATH, "r", encoding="utf-8") as f:
    plastic_db = json.load(f)


def resolve_ric_key(label: str):
    lower_label = label.lower()
    if "no_plastic" in lower_label or "no plastic" in lower_label:
        return "NO_PLASTIC"
    for code in ["1", "2", "3", "4", "5", "6", "7"]:
        if lower_label.startswith(f"{code}_") or f"ric_{code}" in lower_label or f"ric {code}" in lower_label:
            return code
    return None


def prepare_image(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({
            "success": False,
            "message": "Model belum ditemukan. Jalankan train_model.py terlebih dahulu."
        }), 500

    if "image" not in request.files:
        return jsonify({
            "success": False,
            "message": "Tidak ada file gambar yang dikirim."
        }), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({
            "success": False,
            "message": "Nama file gambar kosong."
        }), 400

    try:
        input_tensor = prepare_image(file.read())
        preds = model.predict(input_tensor, verbose=0)[0]
        pred_idx = int(np.argmax(preds))
        confidence = float(preds[pred_idx])
        predicted_label = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
        ric_key = resolve_ric_key(predicted_label)

        print(f"Pred: {predicted_label} | Conf: {confidence:.4f} | Key: {ric_key}")

        if confidence < CONFIDENCE_THRESHOLD or ric_key is None or ric_key not in plastic_db:
            return jsonify({
                "success": False,
                "confidence": round(confidence * 100, 2),
                "message": "Kode RIC tidak dapat dikenali dengan jelas. Pastikan simbol segitiga dan angka 1–7 terlihat fokus dan cukup cahaya."
            }), 200

        return jsonify({
            "success": True,
            "label": predicted_label,
            "confidence": round(confidence * 100, 2),
            "data": plastic_db[ric_key]
        }), 200

    except Exception as exc:
        return jsonify({
            "success": False,
            "message": f"Terjadi kesalahan saat memproses gambar: {str(exc)}"
        }), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)