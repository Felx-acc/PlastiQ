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
2. **Buat dan aktifkan virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # macOS/Linux
   # .venv\Scripts\activate    # Windows
3. **Instal seluruh dependensi:**
   ```bash
   pip install -r requirements.txt
4. **Jalankan server Flask:**
   ```bash
   python app.py
5. **Buka di browser:**
<br>Akses http://127.0.0.1:5000, unggah foto kemasan plastik, lalu klik tombol identifikasi.

