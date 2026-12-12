# PlastiQ — Klasifikasi Kode RIC Plastik Berbasis CNN

Aplikasi web berbasis **Python (Flask)** dan **TensorFlow/Keras** untuk mengenali simbol **Resin Identification Code (RIC 1–7)** pada kemasan plastik melalui gambar, serta menampilkan informasi jenis material, karakteristik, panduan penggunaan ulang, dan dampak keberlanjutannya (SDG).

## Struktur Proyek
- `app.py` — Server Flask dan endpoint API `/api/predict` untuk pemrosesan gambar & inferensi model.
- `templates/index.html` — Antarmuka web untuk unggah gambar, pratinjau, dan tampilan hasil prediksi.
- `database/plastic.json` — Basis data informasi material dan panduan penggunaan ulang untuk tiap kode RIC (1–7).
- `model/` — Model CNN terlatih (`plastiq_cnn_model.keras`) dan daftar label kelas (`class_names.json`).
- `dataset/` — Dataset gambar kemasan plastik per kategori kode RIC.
- `requirements.txt` — Daftar pustaka Python yang dibutuhkan.

## Cara Menjalankan Secara Lokal

1. **Clone repository ini:**
   ```bash
   git clone [https://github.com/Felx-acc/PlastiQ.git](https://github.com/Felx-acc/PlastiQ.git)
   cd PlastiQ
python3 -m venv .venv <br>
source .venv/bin/activate   # macOS/Linux <br>
.venv\Scripts\activate    # Windows
pip install -r requirements.txt <br>
python app.py
