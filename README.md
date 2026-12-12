# PlastiQ — Klasifikasi Kode RIC Plastik Berbasis CNN

PlastiQ merupakan aplikasi web berbasis **Python (Flask)** dan **TensorFlow/Keras** yang digunakan untuk mengidentifikasi jenis kemasan plastik berdasarkan simbol **Resin Identification Code (RIC)** melalui gambar.

Aplikasi ini menggunakan model **MobileNetV2 dengan Transfer Learning** untuk mengklasifikasikan gambar ke dalam delapan kategori, yaitu RIC 1–7 dan satu kategori tambahan untuk gambar yang tidak termasuk plastik.

Setelah proses klasifikasi, aplikasi menampilkan informasi mengenai jenis material, karakteristik, panduan penggunaan ulang, dan informasi keberlanjutan.

Project ini mendukung **Sustainable Development Goal (SDG) 11: Sustainable Cities and Communities**, khususnya Target 11.6, melalui penyediaan informasi yang membantu masyarakat memahami dan mengelola sampah plastik.

## Fitur Utama

- Mengunggah gambar kemasan plastik.
- Mengidentifikasi kategori RIC menggunakan model AI.
- Menampilkan informasi jenis dan karakteristik material.
- Menampilkan panduan penggunaan ulang.
- Menampilkan informasi keberlanjutan berdasarkan kategori material.
- Memberikan respons ketika gambar tidak dapat diklasifikasikan dengan tingkat keyakinan yang memadai.

## Teknologi yang Digunakan

- **Programming Language:** Python
- **Web Framework:** Flask
- **AI Framework:** TensorFlow / Keras
- **Model Architecture:** MobileNetV2 (Transfer Learning)
- **Image Processing:** Pillow (PIL), NumPy
- **Frontend:** HTML, CSS, JavaScript
- **Database:** JSON

## Struktur Proyek

```text
PlastiQ/
├── app.py
├── train_model.py
├── evaluate_test.py
├── evaluate_model.py
├── split_dataset.py
├── experiment_results.md
├── requirements.txt
│
├── database/
│   └── plastic.json
│
├── dataset/
│   ├── 1_polyethylene_PET/
│   ├── 2_high_density_polyethylene_PE-HD/
│   ├── 3_polyvinylchloride_PVC/
│   ├── 4_low_density_polyethylene_PE-LD/
│   ├── 5_polypropylene_PP/
│   ├── 6_polystyrene_PS/
│   ├── 7_other_resins/
│   └── 8_no_plastic/
│
├── model/
│   ├── plastiq_experiment2_model.keras
│   ├── experiment2_class_names.json
│   ├── plastiq_experiment_model.keras
│   ├── experiment_class_names.json
│   ├── plastiq_cnn_model.keras
│   ├── class_names.json
│   └── plastiq_cnn_model.h5
│
├── experiment_baseline/
│   └── ...
│
└── templates/
    └── index.html
```

## Dataset

Dataset yang digunakan berasal dari **piaoya/plastic-recycling-codes**.

Dataset terdiri dari 685 gambar yang dikelompokkan menjadi delapan kategori:

- RIC 1 – PET
- RIC 2 – HDPE
- RIC 3 – PVC
- RIC 4 – LDPE
- RIC 5 – PP
- RIC 6 – PS
- RIC 7 – Other Resins
- No Plastic

Pembagian dataset yang digunakan:

| Dataset | Jumlah Gambar |
|---|---:|
| Training | 475 |
| Validation | 98 |
| Testing | 112 |
| **Total** | **685** |

## Model AI

PlastiQ menggunakan MobileNetV2 dengan pendekatan Transfer Learning dan pretrained weights dari ImageNet.

Konfigurasi model utama:

- Input Image Size: 224 × 224 × 3
- Batch Size: 16
- Optimizer: Adam
- Learning Rate: 0.001
- Loss Function: Sparse Categorical Crossentropy
- Dropout: 0.3
- Maximum Epochs: 30
- Early Stopping: Patience 5

Model utama yang digunakan aplikasi adalah `plastiq_experiment2_model.keras`.

Hasil evaluasi pada dataset testing:

| Metric | Result |
|---|---:|
| Test Accuracy | 60.71% |
| Test Precision (Macro) | 55.96% |
| Test Recall (Macro) | 57.10% |
| Test F1-Score (Macro) | 55.81% |

Hasil tersebut menunjukkan bahwa model masih memiliki keterbatasan dalam membedakan beberapa kategori plastik. Prediksi yang kurang tepat merupakan bagian dari hasil evaluasi dan menjadi informasi mengenai keterbatasan model.

## Cara Menjalankan Secara Lokal

### 1. Clone Repository

```bash
git clone https://github.com/Felx-acc/PlastiQ.git
cd PlastiQ
```

### 2. Buat dan Aktifkan Virtual Environment

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Instal Dependensi

```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi

```bash
python app.py
```

### 5. Buka Aplikasi di Browser

Akses alamat berikut:

http://127.0.0.1:5000

Unggah gambar kemasan plastik untuk memulai proses identifikasi.

## File Eksperimen

Beberapa file disediakan untuk dokumentasi dan evaluasi pengembangan model:

- `train_model.py` — Script pelatihan model.
- `evaluate_test.py` — Script evaluasi menggunakan testing dataset.
- `split_dataset.py` — Script pembagian dataset menjadi training, validation, dan testing.
- `experiment_results.md` — Dokumentasi konfigurasi dan hasil eksperimen.
- `experiment_baseline/` — Salinan model dan script baseline sebelum eksperimen.
