# Prediksi Tingkat Keparahan Dampak Kecelakaan Lalu Lintas dengan MLP dan TabNet (SHAP)

Aplikasi web untuk memprediksi **Severity (1–4) dampak kecelakaan terhadap lalu lintas** memakai dua model deep learning (MLP dan TabNet), perbandingan metrik, ensemble, dan penjelasan SHAP.

**Live Demo:** (tautan aplikasi yang sudah dideploy — menyusul)

---

## Project Description

**Latar belakang:**  
Estimasi keparahan dampak kecelakaan lalu lintas sangat penting bagi manajemen lalu lintas, penugasan pengendara darurat, dan perencanaan respons kecelakaan. Saat ini, petugas lapangan masih bergantung pada pengamatan langsung yang bisa subjektif dan memakan waktu. Dengan model machine learning, dampak kecelakaan dapat diperkirakan lebih cepat dan objektif berdasarkan kondisi saat kejadian: lokasi, waktu, cuaca, dan fasilitas jalan di sekitar lokasi.

Dataset yang digunakan adalah **US Accidents** (Moosavi et al.) yang berisi lebih dari 7,7 juta catatan kecelakaan di seluruh Amerika Serikat. Dari data ini, dibangun model klasifikasi untuk memprediksi tingkat Severity 1–4, di mana Severity mengukur **dampak pada lalu lintas** (panjang gangguan dan antrean), bukan tingkat cedera korban.

**Distribusi Severity — dataset asli (sangat timpang):**

![Distribusi Severity — dataset asli](artifacts/figures/01_distribusi_severity.png)

**Distribusi Severity — sampel seimbang yang digunakan pelatihan (50.000 per kelas):**

![Distribusi Severity — sampel seimbang](artifacts/figures/01_distribusi_severity.png)

**Tujuan pengembangan:**
1. Membangun dua model deep learning — **MLP** (Keras) dan **TabNet** (PyTorch) — untuk klasifikasi Severity 1–4.
2. Membandingkan performa keduanya dengan metrik yang relevan (Accuracy, Macro-F1, ROC-AUC, Ordinal ±1, latensi, dan jumlah parameter).
3. Membangun dashboard web interaktif dengan Streamlit yang menyediakan input data, prediksi, dan penjelasan model menggunakan **SHAP** (Explainable AI).
4. Menerapkan teknik peningkatan akurasi (tuning hyperparameter MLP dan ensemble soft voting MLP + TabNet).
5. Mencegah data leakage dengan membuang fitur pasca-kejadian (Distance, End_Time, End_Lat/Lng, Description).

---

## Installation Steps

**1. Clone repositori dan masuk ke foldernya**
```bash
git clone https://github.com/USERNAME/uap-accident-severity.git
cd uap-accident-severity
```

**2. Buat dan aktifkan virtual environment**
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

**3. Instal dependensi**
```bash
pip install -r requirements.txt
```

**4. Jalankan aplikasi**
```bash
streamlit run app.py
```

**5. Buka di browser**  
Akses `http://localhost:8501`

---

## Model Description

| Model | Framework | Deskripsi |
|-------|-----------|-----------|
| **MLP** | Keras / TensorFlow | Multilayer Perceptron dengan arsitektur Dense–BatchNormalization–Dropout, output softmax 4 kelas, dan EarlyStopping. Konfigurasi terpilih: baseline (256-128-64, dropout=0.3, lr=1e-3). |
| **TabNet** | PyTorch | Deep learning khusus data tabular berbasis attention yang memilih fitur secara berurutan di setiap langkah decision step. Konfigurasi: n_d=24, n_a=24, n_steps=3, gamma=2.0, lambda_sparse=1e-3, mask entmax. |
| **Ensemble** | MLP + TabNet | Soft voting ensemble (rata-rata peluang dari MLP dan TabNet) untuk menggabungkan kekuatan keduanya. |

**Peningkatan akurasi yang dilakukan:**
- Tuning MLP dengan 3 konfigurasi (baseline, lebar, ringkas) dievaluasi pada data validasi.
- Ensemble soft voting MLP + TabNet.
- Preprocessing: pengelompokan cuaca, fitur waktu (jam, hari, bulan), imputasi median, standard scaling, one-hot encoding.

**XAI (Explainable AI):**  
SHAP KernelExplainer digunakan untuk menjelaskan kontribusi tiap fitur terhadap prediksi satu input (SHAP lokal), tersedia di halaman "Prediksi & SHAP" pada dashboard.

---

## Results and Analysis

Hasil evaluasi pada data uji seimbang (30.000 baris, 7.500 per kelas):

| Model | Accuracy | Macro-F1 | Weighted-F1 | ROC-AUC (OvR) | Ordinal ±1 | Latensi | Parameter | Waktu Latih |
|-------|----------|----------|-------------|---------------|------------|---------|-----------|-------------|
| MLP | 0.5944 | 0.5859 | 0.5859 | 0.8276 | 80.0% | 0.12 ms | 204,228 | ~5 menit |
| TabNet | 0.5693 | 0.5585 | 0.5585 | 0.8131 | 77.6% | 0.05 ms | 54,074 | ~7 menit |
| MLP (tuned) | 0.5944 | 0.5859 | 0.5859 | 0.8276 | 80.0% | 0.14 ms | 204,228 | ~5 menit |
| Ensemble (MLP+TabNet) | 0.5928 | 0.5827 | 0.5827 | 0.8288 | 79.8% | 0.13 ms | 258,302 | ~12 menit |

**Analisis hasil:**
- Model terbaik berdasarkan Macro-F1: **MLP** (0.5859).
- Kelas paling mudah diprediksi: Severity 1 (recall 0.883).
- Kelas paling sulit diprediksi: Severity 2 (recall 0.439).
- Sekitar 62.6% kesalahan prediksi hanya meleset satu tingkat severity, sehingga akurasi ordinal ±1 mencapai sekitar 80%.
- TabNet lebih cepat dalam inferensi (0.05 ms) dan memiliki parameter jauh lebih sedikit (54.074 vs 204.228), cocok untuk deployment dengan sumber daya terbatas.
- Grafik perbandingan model, confusion matrix, dan SHAP global tersedia di folder `artifacts/figures/`.

### Visualisasi Hasil

**Perbandingan performa seluruh model pada data uji:**

![Perbandingan seluruh model](artifacts/figures/09_perbandingan_semua_model.png)

**Confusion Matrix — MLP vs TabNet (normalisasi per baris):**

![Confusion Matrix](artifacts/figures/07_confusion_matrix.png)

**Kurva belajar MLP (Loss & Accuracy per epoch):**

![Kurva belajar MLP](artifacts/figures/05_kurva_mlp.png)

**Kurva belajar TabNet (Loss & Accuracy per epoch):**

![Kurva belajar TabNet](artifacts/figures/06_kurva_tabnet.png)

**15 fitur paling berpengaruh (SHAP global — MLP vs TabNet):**

![SHAP Global](artifacts/figures/10_shap_global.png)

---

## Live Demo Link

Aplikasi telah dideploy di Streamlit Community Cloud.

**Tautan live demo:** https://uap-accident-severity-rml5fvnvgbp8wffi6xhybj.streamlit.app/

---

## Struktur Proyek

```
app.py              # UI Streamlit (4 halaman: Prediksi & SHAP, Perbandingan Model, EDA & Dataset, Q&A Asisten)
core/
  config.py         # Konstanta & konfigurasi UI
  artifacts.py      # Memuat model & artefak Fase 1
  inference.py      # Prediksi, SHAP lokal, formatting nilai
  charts.py         # Grafik kustom SVG (3D isometrik, radar, line, ring, orbit, SHAP)
assets/style.css    # Tema visual kustom (dark mode, responsif)
artifacts/          # Hasil Fase 1 (model, preprocessor, meta, eda, samples, tuning)
  figures/          # Gambar grafik dari notebook
notebook.ipynb      # Notebook Fase 1 (pelatihan dan evaluasi model)
README.md           # Dokumentasi ini
requirements.txt    # Dependensi Python
```

---

## Keterbatasan

- Grid tuning relatif kecil; sampel 200 ribu dari jutaan baris data asli.
- SHAP berbasis sampling dengan latar belakang terbatas (perkiraan, tidak eksak).
- Data hanya mencakup wilayah Amerika Serikat.
- Belum ada validasi silang (cross-validation) atau uji lintas periode waktu.
- Prediksi adalah alat bantu pengambilan keputusan, bukan pengganti penilaian petugas lapangan.
