# SKRIP LIVE CODING — UAP MACHINE LEARNING
## Prediksi Tingkat Keparahan Dampak Kecelakaan Lalu Lintas Menggunakan MLP dan TabNet Berbasis Web dengan SHAP
### FASE 1 — NOTEBOOK (Google Colab, GPU)

Dataset: US Accidents (Moosavi et al.) — https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
Fase 2 (dashboard web) dikerjakan setelah notebook ini selesai dan artefaknya tersimpan.

Format skrip: `[NGOMONG]` → `[KETIK]` → `[JEDA & JELASKAN]` → `[JELASKAN OUTPUT]`.
Tidak ada komentar `#` di dalam kode. Semua penjelasan ada di `[JEDA & JELASKAN]`.

---

## PETA KRITERIA UAP → BAGIAN NOTEBOOK

| Kriteria UAP (bobot) | Dipenuhi di bagian |
|---|---|
| Selected Datasets and Problems (10) | Bagian 0, 2, 3, 4 (≥50.000 baris, ≥12 kolom, sumber Kaggle dikutip) |
| Projects That Meet the Criteria (10) | Bagian 7 & 8 (dua model DL berbeda), 9 (perbandingan), 10 (tuning + ensemble), 11 (SHAP) |
| Program Runs Without Errors (10) | Seluruh notebook, urut dari atas ke bawah (Runtime → Run all) |
| Model Implementation and Analysis (10) | Bagian 7–10 |
| Explanation of the Analysis Result Model (20) | Bagian 9, 11, 13 (teks analisis otomatis + bahan jawaban) |
| Deployment, Functionality, Creativity (10) | Fase 2 — artefak disiapkan di Bagian 12 |
| Documentation and GitHub Repository (10) | Gambar PNG tersimpan di `artifacts/figures`, checklist README di Bagian 13 |
| Answering Assistant's Questions (20) | Bagian 13 (Q&A siap jawab) |

---

## BAGIAN 0 — PEMBUKAAN

**[NGOMONG]**
"Halo semuanya. Hari ini kita kerjakan UAP Machine Learning. Judulnya: Prediksi Tingkat Keparahan Dampak Kecelakaan Lalu Lintas menggunakan MLP dan TabNet, berbasis web, dengan SHAP.

Sebelum ngoding, kita baca dulu soal UAP-nya. Untuk data tabular syaratnya minimal 50 ribu baris dan 12 kolom. Kita wajib pakai minimal dua model deep learning, bandingkan pakai metrik seperti accuracy dan F1, lalu jelaskan hasilnya ke asisten. Ada nilai tambah untuk XAI seperti SHAP, peningkatan akurasi lewat tuning atau ensemble, dan deploy ke web.

Makanya kita bagi dua fase. Fase 1 notebook ini: data, dua model, perbandingan, tuning, ensemble, SHAP, lalu simpan semua artefak. Fase 2 dashboard web, yang nanti memakai artefak dari notebook ini."

**[JEDA & JELASKAN]**
- Masalah kita: klasifikasi multikelas. Input = kondisi saat kecelakaan terjadi (lokasi, cuaca, jam, fasilitas jalan). Output = Severity 1 sampai 4 (1 dampak lalu lintas paling ringan, 4 paling berat).
- Penting untuk dijelaskan ke asisten: Severity di dataset ini mengukur **dampak terhadap lalu lintas (panjang antrean/delay)**, bukan tingkat cedera korban. Jadi jangan bilang "memprediksi korban luka".
- Analogi: ini seperti prakiraan "seberapa macet jalan jika terjadi kecelakaan di sini, jam segini, cuaca begini".
- Dataset asli sekitar 7,7 juta baris. Terlalu besar untuk Colab gratis, jadi kita ambil sampel seimbang. Alasannya dijelaskan di Bagian 3.

---

## BAGIAN 1 — SETUP LIBRARY

**[NGOMONG]**
"Pertama kita install tiga library tambahan: shap untuk penjelasan model, pytorch-tabnet untuk model TabNet, dan kagglehub untuk download dataset. Pastikan runtime Colab pakai GPU."

**[KETIK]**
```python
!pip install -q shap pytorch-tabnet kagglehub
```

**[JEDA & JELASKAN]**
- `shap`: alat XAI. Analogi: "audit yang menunjukkan fitur mana yang paling menyumbang pada keputusan model".
- `pytorch-tabnet`: implementasi TabNet, model deep learning khusus data tabular dengan mekanisme attention.
- `kagglehub`: mengunduh dataset Kaggle langsung dari kode, tidak perlu upload manual 3 GB.

**[KETIK]**
```python
import os
import json
import time
import random
import shutil
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

import tensorflow as tf
from tensorflow import keras

import torch
import shap
from pytorch_tabnet.tab_model import TabNetClassifier

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)

warnings.filterwarnings("ignore")
```

**[JEDA & JELASKAN]**
- Kita pakai **dua framework berbeda**: MLP di TensorFlow/Keras, TabNet di PyTorch. Itu normal, karena kedua model nanti hanya kita bandingkan lewat probabilitas prediksinya.
- `ColumnTransformer` adalah "lini perakitan" preprocessing: kolom angka diperlakukan beda dengan kolom kategori.
- Metrik yang kita impor: accuracy, precision, recall, F1, dan ROC-AUC. Kita butuh semuanya karena kelas dataset ini aslinya tidak seimbang.

**[KETIK]**
```python
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
torch.manual_seed(SEED)

os.makedirs("artifacts/figures", exist_ok=True)

def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"artifacts/figures/{name}.png", dpi=150, bbox_inches="tight")
    plt.show()

print("TensorFlow:", tf.__version__)
print("GPU TF:", tf.config.list_physical_devices("GPU"))
print("GPU PyTorch:", torch.cuda.is_available())
```

**[JEDA & JELASKAN]**
- Seed = nomor kocokan tetap. Tanpa ini, hasil tiap run beda dan kita tidak bisa mereproduksi angka yang kita presentasikan.
- `save_fig` menyimpan setiap grafik ke folder `artifacts/figures`. Nanti PNG itu langsung dipakai untuk README di GitHub (syarat dokumentasi: grafik dan tabel hasil).

**[JELASKAN OUTPUT]**
Tunjukkan versi TensorFlow dan status GPU. Kalau PyTorch GPU `False`, ganti runtime: Runtime → Change runtime type → GPU. TabNet jauh lebih cepat dengan GPU.

---

## BAGIAN 2 — UNDUH DATASET

**[NGOMONG]**
"Sekarang kita unduh dataset US Accidents. Sumbernya dari Kaggle, dibuat oleh Sobhan Moosavi dan kawan-kawan. Sumber ini wajib kita tulis di README."

**[KETIK]**
```python
import kagglehub

DATA_DIR = kagglehub.dataset_download("sobhanmoosavi/us-accidents")
CSV_PATH = os.path.join(DATA_DIR, "US_Accidents_March23.csv")
print(os.listdir(DATA_DIR))
print(round(os.path.getsize(CSV_PATH) / 1e9, 2), "GB")
```

**[JEDA & JELASKAN]**
- `dataset_download` mengunduh dan menyimpan di cache Colab, lalu mengembalikan nama foldernya.
- Kalau nama file di folder berbeda dari `US_Accidents_March23.csv`, cek hasil `os.listdir` dan sesuaikan.
- Kalau kagglehub meminta login, ambil token API di akun Kaggle (Settings → Create New Token) dan ikuti instruksi yang muncul.

**[JELASKAN OUTPUT]**
Daftar file dan ukuran sekitar 3 GB. Katakan: "Terlalu besar kalau dibaca sekaligus. Kita baca per potongan."

---

## BAGIAN 3 — SAMPLING SEIMBANG (MEMBACA PER CHUNK)

**[NGOMONG]**
"Langkah pertama: kita lihat dulu distribusi Severity-nya. Kita hanya baca satu kolom, jadi ringan."

**[KETIK]**
```python
sev = pd.read_csv(CSV_PATH, usecols=["Severity"])["Severity"]
counts = sev.value_counts().sort_index()
TOTAL_ROWS = len(sev)
del sev

print("Total baris dataset asli:", TOTAL_ROWS)
print(counts)
```

**[JEDA & JELASKAN]**
- `usecols` memberi tahu pandas hanya memuat kolom tertentu, jadi memori kecil.
- Kita simpan `counts` untuk grafik "sebelum sampling" nanti.

**[JELASKAN OUTPUT]**
Tunjukkan bahwa kelas tidak seimbang: kelas 2 mendominasi, kelas 1 jauh lebih sedikit. Ini temuan penting pertama untuk dijelaskan ke asisten.

**[NGOMONG]**
"Kalau kita latih langsung di data asli, model akan malas. Dia cukup selalu menebak 'Severity 2' dan akurasinya sudah tinggi, padahal tidak berguna. Jadi kita buat sampel seimbang: maksimal 50 ribu baris per kelas."

**[KETIK]**
```python
CAP = 50_000

frac = {k: min(1.0, CAP * 1.3 / v) for k, v in counts.items()}
print(frac)
```

**[JEDA & JELASKAN]**
- `CAP` = batas baris per kelas. Empat kelas × 50 ribu ≈ 200 ribu baris, jauh di atas syarat minimal 50 ribu.
- `frac` = peluang tiap baris diambil saat kita membaca file. Dikali 1,3 agar kita mengambil sedikit lebih banyak dari target, lalu dipangkas tepat 50 ribu.
- Kelas yang jumlahnya di bawah CAP diambil semuanya (peluang 1).
- Analogi: seperti survei yang memastikan setiap kelompok punya jumlah responden yang adil, bukan hanya kelompok terbesar.

**[KETIK]**
```python
USECOLS = ["Severity", "Start_Time", "Start_Lat", "Start_Lng",
           "Temperature(F)", "Humidity(%)", "Pressure(in)", "Visibility(mi)",
           "Wind_Direction", "Wind_Speed(mph)", "Precipitation(in)",
           "Weather_Condition",
           "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit",
           "Railway", "Roundabout", "Station", "Stop", "Traffic_Calming",
           "Traffic_Signal", "Sunrise_Sunset"]

rng = np.random.default_rng(SEED)
parts = []

for chunk in pd.read_csv(CSV_PATH, usecols=USECOLS, chunksize=500_000):
    keep = rng.random(len(chunk)) < chunk["Severity"].map(frac).values
    parts.append(chunk[keep])

raw = pd.concat(parts, ignore_index=True)
del parts

raw = pd.concat([g.sample(n=min(len(g), CAP), random_state=SEED)
                 for _, g in raw.groupby("Severity")])
raw = raw.sample(frac=1, random_state=SEED).reset_index(drop=True)

print(raw.shape)
print(raw["Severity"].value_counts().sort_index())
```

**[JEDA & JELASKAN]**
- Kita hanya memilih 25 dari 46 kolom. Kolom lain dibuang dengan alasan yang jelas, ini penting untuk ditanyakan asisten:
  - **Distance(mi), End_Time, End_Lat, End_Lng**: baru diketahui **setelah** kecelakaan terjadi. Memakainya disebut *data leakage* (model mengintip kunci jawaban). Distance(mi) terutama berkaitan langsung dengan panjang dampak.
  - **ID, Source, Description, Street, City, Zipcode, Airport_Code**: identitas atau teks bebas, kardinalitas sangat tinggi.
  - **Wind_Chill, twilight, Turning_Loop**: Wind_Chill banyak kosong dan mirip suhu; twilight mirip Sunrise_Sunset; Turning_Loop nilainya selalu False.
- `chunksize=500_000`: file dibaca 500 ribu baris sekali, disaring, lalu dibuang. RAM aman.
- Baris terakhir memangkas tiap kelas persis 50 ribu lalu mengacak urutan.
- Jujur soal kekurangan: dengan sampel seimbang, probabilitas yang dihasilkan model bukan peluang di dunia nyata (di dunia nyata kelas 2 jauh lebih sering). Karena itu metrik utama kita **macro-F1**, bukan accuracy semata.

**[JELASKAN OUTPUT]**
Bentuk sekitar (200000, 25) dan tiap kelas 50.000 (kelas 1 bisa lebih kecil bila datanya memang kurang dari 50 ribu). Katakan: "Syarat 50 ribu baris dan 12 kolom terpenuhi."

---

## BAGIAN 4 — PEMBERSIHAN & FEATURE ENGINEERING

**[NGOMONG]**
"Sekarang kita ubah data mentah jadi fitur yang bermakna. Dari waktu mulai kecelakaan kita ambil jam, hari, dan bulan. Kondisi cuaca yang ada ratusan variasi teks kita kelompokkan."

**[KETIK]**
```python
df = raw.copy()

t = pd.to_datetime(df["Start_Time"], format="mixed", errors="coerce")
df["hour"] = t.dt.hour
df["dayofweek"] = t.dt.dayofweek
df["month"] = t.dt.month
df = df.drop(columns=["Start_Time"])

df = df.rename(columns={
    "Severity": "severity",
    "Start_Lat": "lat",
    "Start_Lng": "lng",
    "Temperature(F)": "temperature_f",
    "Humidity(%)": "humidity",
    "Pressure(in)": "pressure_in",
    "Visibility(mi)": "visibility_mi",
    "Wind_Speed(mph)": "wind_speed_mph",
    "Precipitation(in)": "precip_in",
})
```

**[JEDA & JELASKAN]**
- `format="mixed"` karena format penulisan waktu di dataset ini tidak seragam; `errors="coerce"` mengubah yang gagal dibaca menjadi kosong, bukan error.
- Jam dan hari penting: kecelakaan jam sibuk berdampak ke lalu lintas lebih besar daripada tengah malam.
- Nama kolom dibuat `snake_case` tanpa tanda kurung agar rapi dan aman saat dipakai di dashboard.

**[KETIK]**
```python
def group_weather(w):
    if pd.isna(w):
        return "Unknown"
    w = str(w).lower()
    if "thunder" in w or "t-storm" in w:
        return "Thunderstorm"
    if any(k in w for k in ["snow", "ice", "sleet", "wintry", "freezing", "hail"]):
        return "Snow/Ice"
    if any(k in w for k in ["rain", "drizzle", "shower"]):
        return "Rain"
    if any(k in w for k in ["fog", "haze", "mist", "smoke"]):
        return "Fog/Haze"
    if "cloud" in w or "overcast" in w:
        return "Cloudy"
    if "clear" in w or "fair" in w:
        return "Clear"
    return "Other"

def clean_wind(w):
    if pd.isna(w):
        return "Unknown"
    w = str(w).upper()
    if w == "CALM":
        return "Calm"
    if w in ("VAR", "VARIABLE"):
        return "Variable"
    return {"NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W"}.get(w, w)

df["weather_group"] = df["Weather_Condition"].apply(group_weather)
df["wind_dir"] = df["Wind_Direction"].apply(clean_wind)
df["sunrise_sunset"] = df["Sunrise_Sunset"].fillna("Unknown").astype(str)
df = df.drop(columns=["Weather_Condition", "Wind_Direction", "Sunrise_Sunset"])

FLAGS = ["Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit",
         "Railway", "Roundabout", "Station", "Stop", "Traffic_Calming",
         "Traffic_Signal"]
df = df.rename(columns={c: c.lower() for c in FLAGS})
FLAGS = [c.lower() for c in FLAGS]
df[FLAGS] = df[FLAGS].astype(int)

print(df["weather_group"].value_counts())
print(df["wind_dir"].value_counts().head(8))
```

**[JEDA & JELASKAN]**
- Ratusan label seperti "Light Rain", "Heavy Rain", "Rain / Windy" dikelompokkan jadi 8 grup. Analogi: merapikan rak buku berdasarkan genre, bukan judul.
- Arah angin juga ditulis tidak konsisten ("N" vs "North", "Calm", "VAR"), kita seragamkan.
- Kolom POI (`crossing`, `junction`, `traffic_signal`, dst.) adalah penanda fasilitas jalan di sekitar lokasi kecelakaan, kita ubah True/False menjadi 1/0.

**[JELASKAN OUTPUT]**
Tunjukkan sebaran grup cuaca (Clear/Cloudy dominan) dan arah angin yang sudah rapi.

**[KETIK]**
```python
NUM = ["lat", "lng", "temperature_f", "humidity", "pressure_in",
       "visibility_mi", "wind_speed_mph", "precip_in",
       "hour", "dayofweek", "month"]
CAT = ["weather_group", "wind_dir", "sunrise_sunset"]
RAW_FEATURES = NUM + FLAGS + CAT

X_raw = df[RAW_FEATURES].copy()
y = (df["severity"] - 1).astype(int)

print("Jumlah baris :", len(X_raw))
print("Jumlah fitur :", len(RAW_FEATURES), "(syarat UAP minimal 12 kolom)")
print(X_raw.dtypes.value_counts())
```

**[JEDA & JELASKAN]**
- Target dikurangi 1 supaya kelas jadi 0, 1, 2, 3 (library deep learning mengharapkan label mulai dari 0).
- Kita punya 26 fitur mentah: 11 numerik, 12 fasilitas jalan, 3 kategorikal.

---

## BAGIAN 5 — EDA (EXPLORATORY DATA ANALYSIS)

**[NGOMONG]**
"Sebelum modeling kita kenali dulu datanya lewat empat grafik. Semuanya disimpan untuk README."

**[KETIK]**
```python
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(counts.index.astype(str), counts.values, color="#4C72B0")
ax[0].set_title("Distribusi Severity — dataset asli")
ax[0].set_xlabel("Severity")
ax[0].set_ylabel("Jumlah kejadian")
after = y.value_counts().sort_index()
ax[1].bar((after.index + 1).astype(str), after.values, color="#55A868")
ax[1].set_title("Distribusi Severity — sampel seimbang")
ax[1].set_xlabel("Severity")
save_fig("01_distribusi_severity")
```

**[JEDA & JELASKAN]**
Kiri: kondisi asli yang timpang. Kanan: hasil sampel seimbang yang kita latih. Ini bukti keputusan sampling kita punya dasar.

**[KETIK]**
```python
hour_share = pd.crosstab(df["hour"], df["severity"], normalize="index")

plt.figure(figsize=(9, 4))
for s in hour_share.columns:
    plt.plot(hour_share.index, hour_share[s], marker="o", label=f"Severity {s}")
plt.title("Proporsi tiap Severity menurut jam kejadian (sampel seimbang)")
plt.xlabel("Jam")
plt.ylabel("Proporsi")
plt.xticks(range(0, 24, 2))
plt.legend()
save_fig("02_severity_per_jam")
```

**[JEDA & JELASKAN]**
Karena sampel seimbang, kita melihat jam mana yang **relatif** lebih sering diisi kelas tertentu. Kalau garisnya naik-turun mengikuti jam, berarti jam punya sinyal untuk model.

**[KETIK]**
```python
corr = df[NUM + FLAGS + ["severity"]].corr()

plt.figure(figsize=(11, 9))
sns.heatmap(corr, cmap="coolwarm", center=0, annot=False)
plt.title("Korelasi fitur numerik dan fasilitas jalan terhadap severity")
save_fig("03_korelasi")

print(corr["severity"].drop("severity").sort_values(key=abs, ascending=False).head(8))
```

**[JEDA & JELASKAN]**
- Heatmap korelasi linear. Merah = berbanding lurus, biru = berbanding terbalik.
- Korelasi terhadap severity umumnya lemah. Katakan jujur: "Hubungan antar fitur dan severity tidak linear, justru ini alasan kita memakai deep learning."
- Suhu dan wind chill/tekanan mungkin saling berkorelasi: itu sebabnya Wind_Chill dibuang tadi.

**[KETIK]**
```python
miss = raw[USECOLS].isna().mean().sort_values(ascending=False)
miss = miss[miss > 0]

plt.figure(figsize=(8, 4))
if len(miss) > 0:
    plt.barh(miss.index[::-1], (miss.values * 100)[::-1], color="#C44E52")
plt.title("Persentase nilai kosong per kolom (sampel)")
plt.xlabel("% kosong")
save_fig("04_missing_values")
```

**[JEDA & JELASKAN]**
Kolom cuaca (suhu, kelembapan, visibilitas, curah hujan) biasanya punya nilai kosong. Kita tangani dengan imputasi median di Bagian 6, bukan membuang baris, supaya data tidak menyusut.

---

## BAGIAN 6 — PREPROCESSING & PEMBAGIAN DATA

**[NGOMONG]**
"Kita bagi data 70% latih, 15% validasi, 15% uji. Penting: kita split dulu, baru fit preprocessing hanya di data latih."

**[KETIK]**
```python
X_train_raw, X_tmp, y_train, y_tmp = train_test_split(
    X_raw, y, test_size=0.30, stratify=y, random_state=SEED)
X_val_raw, X_test_raw, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

print(len(X_train_raw), len(X_val_raw), len(X_test_raw))
print(y_train.value_counts(normalize=True).sort_index().round(3).to_dict())
```

**[JEDA & JELASKAN]**
- `stratify=y` menjaga proporsi kelas sama di ketiga bagian.
- Train = bahan belajar. Validation = latihan soal untuk mengatur model (early stopping, memilih konfigurasi). Test = ujian akhir, **disentuh sekali** di akhir.
- Kalau preprocessing di-fit di seluruh data sebelum split, statistik data uji bocor ke latihan. Itu kebocoran halus yang sering ditanyakan.

**[KETIK]**
```python
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), NUM),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ("flag", "passthrough", FLAGS),
])

preprocessor.fit(X_train_raw)

FEATURES = [n.split("__", 1)[1] for n in preprocessor.get_feature_names_out()]

X_train = preprocessor.transform(X_train_raw).astype(np.float32)
X_val = preprocessor.transform(X_val_raw).astype(np.float32)
X_test = preprocessor.transform(X_test_raw).astype(np.float32)

y_train_np = y_train.values
y_val_np = y_val.values
y_test_np = y_test.values

print(X_train.shape, "→", len(FEATURES), "fitur setelah encoding")
print(FEATURES[:15])
```

**[JEDA & JELASKAN]**
- Numerik: nilai kosong diisi median (median tahan terhadap outlier), lalu distandarkan (rata-rata 0, simpangan baku 1). Jaringan saraf sensitif terhadap skala: tanpa ini, "lat/lng" yang besarnya puluhan mendominasi "precip" yang cuma 0,01.
- Kategorikal: One-Hot, setiap kategori jadi kolom 0/1. `handle_unknown="ignore"` supaya kategori baru di dashboard tidak membuat error.
- Fasilitas jalan sudah 0/1, dilewatkan apa adanya.
- Kedua model nanti memakai **input yang sama persis** agar perbandingannya adil.

**[JELASKAN OUTPUT]**
Ukuran data latih ≈ (140000, ~49). Katakan: "26 fitur mentah jadi sekitar 49 kolom setelah one-hot."

---

## BAGIAN 7 — MODEL 1: MLP (KERAS)

**[NGOMONG]**
"Model pertama: MLP, Multi-Layer Perceptron, atau di soal disebut Feedforward Neural Network. Kita bangun lewat fungsi supaya nanti bisa dipakai ulang saat tuning."

**[KETIK]**
```python
N_FEATURES = X_train.shape[1]
N_CLASSES = 4
CLASS_NAMES = ["Severity 1", "Severity 2", "Severity 3", "Severity 4"]

def build_mlp(n_features, units=(256, 128, 64), dropout=0.3, lr=1e-3):
    inp = keras.Input(shape=(n_features,))
    x = inp
    for u in units:
        x = keras.layers.Dense(u, activation="relu")(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.Dropout(dropout)(x)
    out = keras.layers.Dense(N_CLASSES, activation="softmax")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model

mlp_base = build_mlp(N_FEATURES)
mlp_base.summary()
```

**[JEDA & JELASKAN]**
- Tiap blok = Dense → BatchNorm → Dropout.
  - **Dense (ReLU)**: lapisan neuron yang mempelajari pola. Analogi: tim analis, tiap analis menilai kombinasi fitur berbeda.
  - **BatchNormalization**: menstabilkan angka antar lapisan, seperti menyamakan satuan nilai antar tim sebelum digabung.
  - **Dropout 0,3**: 30% neuron dimatikan acak saat latihan, supaya model tidak menghafal. Seperti siswa yang berlatih dengan buku catatan yang sebagian dirobek: dipaksa benar-benar paham.
- Lapisan akhir 4 neuron + **softmax** menghasilkan peluang untuk Severity 1–4 yang jumlahnya 1.
- `sparse_categorical_crossentropy` dipakai karena label kita bilangan bulat 0–3, bukan one-hot.
- Arsitektur menyempit 256→128→64: informasi dipadatkan bertahap.

**[JELASKAN OUTPUT]**
Tunjukkan ringkasan arsitektur dan jumlah parameter (sekitar 60 ribu). Catat angka itu untuk tabel perbandingan.

**[KETIK]**
```python
def make_callbacks():
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=3, min_lr=1e-5),
    ]

def fit_mlp(model, epochs=60):
    t0 = time.time()
    hist = model.fit(X_train, y_train_np,
                     validation_data=(X_val, y_val_np),
                     epochs=epochs, batch_size=512,
                     callbacks=make_callbacks(), verbose=2)
    return hist, time.time() - t0

hist_mlp, time_mlp = fit_mlp(mlp_base)
print("Waktu latih MLP:", round(time_mlp, 1), "detik")
```

**[JEDA & JELASKAN]**
- **EarlyStopping**: berhenti kalau val_loss tidak membaik 6 epoch, lalu kembali ke bobot terbaik. Seperti berhenti belajar saat nilai try-out tidak naik lagi.
- **ReduceLROnPlateau**: kalau macet, langkah belajar dikecilkan separuh, seperti memelankan langkah mendekati puncak.
- `batch_size=512`: model memperbarui diri setiap melihat 512 contoh.
- Waktu latih dicatat karena nanti masuk perbandingan.

**[JELASKAN OUTPUT]**
Perhatikan val_accuracy per epoch. Ia naik lalu mendatar. Jelaskan jika val_loss mulai naik: itu tanda overfitting dan EarlyStopping akan menghentikan.

**[KETIK]**
```python
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(hist_mlp.history["loss"], label="train")
ax[0].plot(hist_mlp.history["val_loss"], label="validasi")
ax[0].set_title("MLP — Loss")
ax[0].set_xlabel("Epoch")
ax[0].legend()
ax[1].plot(hist_mlp.history["accuracy"], label="train")
ax[1].plot(hist_mlp.history["val_accuracy"], label="validasi")
ax[1].set_title("MLP — Accuracy")
ax[1].set_xlabel("Epoch")
ax[1].legend()
save_fig("05_kurva_mlp")
```

**[JEDA & JELASKAN]**
Kurva train dan validasi yang berdekatan berarti model tidak overfitting parah. Jika jarak lebar, tambahkan dropout atau perkecil model. Ini bahan jelasin ke asisten.

---

## BAGIAN 8 — MODEL 2: TABNET (PYTORCH)

**[NGOMONG]**
"Model kedua: TabNet. Ini deep learning yang dirancang khusus untuk data tabular. Berbeda dengan MLP yang melihat semua fitur sekaligus, TabNet memilih fitur di setiap langkah."

**[KETIK]**
```python
tabnet = TabNetClassifier(
    n_d=32, n_a=32, n_steps=5, gamma=1.5,
    n_independent=2, n_shared=2, lambda_sparse=1e-4,
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=2e-2),
    scheduler_fn=torch.optim.lr_scheduler.StepLR,
    scheduler_params=dict(step_size=10, gamma=0.9),
    mask_type="entmax",
    seed=SEED,
    verbose=1,
)
```

**[JEDA & JELASKAN]**
- **n_steps=5**: TabNet melihat data dalam 5 langkah. Analogi: detektif yang di tiap langkah memilih beberapa petunjuk yang paling relevan, bukan membaca seluruh berkas sekaligus.
- **n_d / n_a=32**: lebar representasi keputusan (n_d) dan lebar attention (n_a).
- **mask_type="entmax"**: bentuk attention yang membuat pemilihan fitur lebih tegas/sparse, sehingga model lebih mudah ditafsirkan.
- **lambda_sparse**: penalti agar TabNet hanya memakai sedikit fitur per langkah.
- **gamma=1.5**: seberapa boleh fitur yang sama dipakai ulang di langkah berikutnya.
- Optimizer Adam dengan learning rate 0,02 dan dikecilkan 10% tiap 10 epoch (StepLR).

**[KETIK]**
```python
t0 = time.time()
tabnet.fit(
    X_train, y_train_np,
    eval_set=[(X_val, y_val_np)],
    eval_name=["val"],
    eval_metric=["accuracy"],
    max_epochs=60,
    patience=10,
    batch_size=2048,
    virtual_batch_size=256,
    num_workers=0,
)
time_tabnet = time.time() - t0
print("Waktu latih TabNet:", round(time_tabnet, 1), "detik")
```

**[JEDA & JELASKAN]**
- `patience=10`: berhenti jika val_accuracy tidak naik 10 epoch, bobot terbaik otomatis dipulihkan.
- `virtual_batch_size=256`: TabNet memakai *ghost batch normalization*, batch besar dipecah mini-batch virtual agar normalisasi stabil.
- Perbedaan dengan MLP: early stopping TabNet memantau accuracy validasi, MLP memantau val_loss. Sebutkan ini bila ditanya, supaya jujur soal perbedaan setup.

**[JELASKAN OUTPUT]**
Tabel log per epoch (loss, val_accuracy). Tunjukkan "Best weights from best epoch are automatically used".

**[KETIK]**
```python
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(tabnet.history["loss"])
ax[0].set_title("TabNet — Loss latih")
ax[0].set_xlabel("Epoch")
ax[1].plot(tabnet.history["val_accuracy"])
ax[1].set_title("TabNet — Accuracy validasi")
ax[1].set_xlabel("Epoch")
save_fig("06_kurva_tabnet")
```

**[JEDA & JELASKAN]**
Kurva loss turun, accuracy validasi naik lalu mendatar. Bila bergelombang, itu karena learning rate TabNet besar di awal.

---

## BAGIAN 9 — EVALUASI & PERBANDINGAN DUA MODEL

**[NGOMONG]**
"Sekarang bagian paling penting untuk dijelaskan ke asisten: membandingkan dua model di data uji yang belum pernah dilihat."

**[KETIK]**
```python
def to_proba(p):
    p = np.asarray(p, dtype=np.float64)
    return p / p.sum(axis=1, keepdims=True)

def mlp_predict(model, X):
    return to_proba(model.predict(X, batch_size=2048, verbose=0))

def tabnet_predict(model, X):
    return to_proba(model.predict_proba(X.astype(np.float32)))

def measure_latency(fn, X, n=1000):
    t0 = time.time()
    fn(X[:n])
    return (time.time() - t0) / n * 1000

def evaluate(name, proba, y_true, train_time, n_params, latency_ms):
    pred = proba.argmax(axis=1)
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, pred),
        "Precision (macro)": precision_score(y_true, pred, average="macro"),
        "Recall (macro)": recall_score(y_true, pred, average="macro"),
        "F1 (macro)": f1_score(y_true, pred, average="macro"),
        "F1 (weighted)": f1_score(y_true, pred, average="weighted"),
        "ROC-AUC (OvR)": roc_auc_score(y_true, proba, multi_class="ovr",
                                       average="macro"),
        "Waktu latih (dtk)": train_time,
        "Parameter": n_params,
        "Latensi (ms/baris)": latency_ms,
    }

results = []
probas = {}

p_mlp = mlp_predict(mlp_base, X_test)
probas["MLP"] = p_mlp
results.append(evaluate(
    "MLP", p_mlp, y_test_np, time_mlp, mlp_base.count_params(),
    measure_latency(lambda X: mlp_predict(mlp_base, X), X_test)))

p_tab = tabnet_predict(tabnet, X_test)
probas["TabNet"] = p_tab
results.append(evaluate(
    "TabNet", p_tab, y_test_np, time_tabnet,
    sum(p.numel() for p in tabnet.network.parameters()),
    measure_latency(lambda X: tabnet_predict(tabnet, X), X_test)))

table = pd.DataFrame(results).set_index("Model")
table.round(4)
```

**[JEDA & JELASKAN]**
- **Accuracy**: persentase tebakan benar. Karena kelas sudah seimbang, accuracy di sini bermakna. Tebakan acak = 25%.
- **Precision (macro)**: dari yang ditebak kelas X, berapa yang benar, dirata-rata semua kelas.
- **Recall (macro)**: dari kejadian kelas X yang sebenarnya, berapa yang berhasil ditemukan.
- **F1 (macro)**: gabungan precision dan recall, tiap kelas bobot sama. Ini metrik utama kita.
- **ROC-AUC (OvR)**: kemampuan model *mengurutkan* peluang (1 = sempurna, 0,5 = acak), tidak bergantung ambang batas.
- Parameter, waktu latih, dan latensi: sisi praktis untuk deployment di web.
- `to_proba` menormalkan peluang supaya jumlah tiap baris tepat 1 (dibutuhkan ROC-AUC).

**[JELASKAN OUTPUT]**
Baca tabel: model mana yang menang di F1 macro? Selisihnya besar atau tipis? Sebutkan juga siapa yang lebih ringan/cepat. Jangan menyimpulkan sebelum melihat angka sebenarnya.

**[KETIK]**
```python
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for a, (name, p) in zip(ax, probas.items()):
    cm = confusion_matrix(y_test_np, p.argmax(axis=1), normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", ax=a,
                xticklabels=[1, 2, 3, 4], yticklabels=[1, 2, 3, 4])
    a.set_title(f"Confusion Matrix — {name}")
    a.set_xlabel("Prediksi")
    a.set_ylabel("Aktual")
save_fig("07_confusion_matrix")

for name, p in probas.items():
    print("=====", name)
    print(classification_report(y_test_np, p.argmax(axis=1),
                                target_names=CLASS_NAMES, digits=3))
```

**[JEDA & JELASKAN]**
- Confusion matrix dinormalisasi per baris: baris = kelas sebenarnya, kolom = tebakan. Diagonal terang = benar.
- Perhatikan kelas mana yang paling sering salah, dan salahnya ke kelas tetangga atau jauh. Severity bersifat **ordinal** (1<2<3<4), jadi salah ke tetangga lebih "dimaafkan" daripada salah jauh.
- `classification_report` memberi precision, recall, F1 per kelas.

**[JELASKAN OUTPUT]**
Tunjukkan diagonal tertinggi dan terendah. Biasanya kelas ekstrem (1 dan 4) atau kelas tengah punya pola kesalahan berbeda, jelaskan sesuai angka yang muncul.

**[KETIK]**
```python
metric_cols = ["Accuracy", "Precision (macro)", "Recall (macro)",
               "F1 (macro)", "ROC-AUC (OvR)"]
table[metric_cols].plot(kind="bar", figsize=(9, 4.5), rot=0)
plt.title("Perbandingan MLP vs TabNet pada data uji")
plt.ylabel("Skor")
plt.ylim(0, 1)
plt.legend(loc="lower right", fontsize=8)
save_fig("08_perbandingan_model")
```

**[JEDA & JELASKAN]**
Grafik batang untuk laporan dan README: selisih antar model terlihat sekilas.

**[KETIK]**
```python
def analysis_text(table, probas, y_true):
    best = table["F1 (macro)"].idxmax()
    other = [m for m in table.index if m != best][0]
    gap = table.loc[best, "F1 (macro)"] - table.loc[other, "F1 (macro)"]
    pred = probas[best].argmax(axis=1)
    rec = pd.Series(
        [(pred[y_true == k] == k).mean() for k in range(N_CLASSES)],
        index=CLASS_NAMES)
    wrong = pred != y_true
    near = (np.abs(pred[wrong] - y_true[wrong]) == 1).mean()
    print(f"Model terbaik (F1 macro): {best} ({table.loc[best, 'F1 (macro)']:.4f}), "
          f"unggul {gap:.4f} dari {other}.")
    print(f"Kelas paling sulit: {rec.idxmin()} (recall {rec.min():.3f}); "
          f"paling mudah: {rec.idxmax()} (recall {rec.max():.3f}).")
    print(f"Dari seluruh kesalahan {best}, {near*100:.1f}% hanya meleset satu tingkat severity.")

analysis_text(table, probas, y_test_np)
```

**[JEDA & JELASKAN]**
- Fungsi ini menyusun kesimpulan otomatis dari angka, bukan dari asumsi. Jadi narasi kita selalu sesuai hasil terbaru.
- "Meleset satu tingkat" penting: kalau mayoritas kesalahan hanya selisih 1 tingkat, model tetap berguna secara praktis meski accuracy tidak tinggi.

**[JELASKAN OUTPUT]**
Bacakan tiga kalimat output itu ke penonton sebagai kesimpulan sementara.

---

## BAGIAN 10 — PENINGKATAN AKURASI: TUNING & ENSEMBLE

**[NGOMONG]**
"UAP memberi nilai tambah untuk peningkatan akurasi: hyperparameter tuning, ensemble, atau preprocessing lebih baik. Kita lakukan tuning MLP dan ensemble dengan TabNet. Preprocessing sudah kita perbaiki lewat pengelompokan cuaca, fitur waktu, dan pembuangan kolom bocor."

**[KETIK]**
```python
configs = {
    "baseline (256-128-64, d=0.3, lr=1e-3)": dict(units=(256, 128, 64), dropout=0.3, lr=1e-3),
    "lebar (512-256-128, d=0.3, lr=1e-3)": dict(units=(512, 256, 128), dropout=0.3, lr=1e-3),
    "ringkas (128-64, d=0.2, lr=2e-3)": dict(units=(128, 64), dropout=0.2, lr=2e-3),
}

tuning_rows = []
tuned_models = {}

for name, cfg in configs.items():
    if name.startswith("baseline"):
        m = mlp_base
        tt = time_mlp
    else:
        m = build_mlp(N_FEATURES, **cfg)
        _, tt = fit_mlp(m, epochs=40)
    val_pred = mlp_predict(m, X_val).argmax(axis=1)
    tuning_rows.append({"Konfigurasi": name,
                        "Val F1 (macro)": f1_score(y_val_np, val_pred, average="macro"),
                        "Val Accuracy": accuracy_score(y_val_np, val_pred),
                        "Parameter": m.count_params(),
                        "Waktu (dtk)": tt})
    tuned_models[name] = (m, tt)

tuning = pd.DataFrame(tuning_rows).set_index("Konfigurasi")
tuning.round(4)
```

**[JEDA & JELASKAN]**
- Ini *grid search* mini: tiga konfigurasi dicoba, dinilai di **data validasi** (bukan data uji!) agar data uji tetap murni.
- Baseline tidak dilatih ulang, kita pakai model Bagian 7.
- Analogi: mencoba tiga resep dengan takaran berbeda, dicicipi oleh juri latihan (validasi) sebelum dibawa ke lomba (uji).
- Grid kecil karena keterbatasan waktu Colab. Di laporan sebutkan ini keterbatasan, dan ruang pencarian bisa diperluas.

**[JELASKAN OUTPUT]**
Tabel tuning: tunjukkan konfigurasi dengan Val F1 tertinggi. Jika selisihnya kecil, katakan jujur bahwa model relatif tidak sensitif terhadap hyperparameter ini.

**[KETIK]**
```python
best_name = tuning["Val F1 (macro)"].idxmax()
mlp_best, time_mlp_best = tuned_models[best_name]
print("Konfigurasi MLP terpilih:", best_name)

p_mlp_best = mlp_predict(mlp_best, X_test)
probas["MLP (tuned)"] = p_mlp_best
results.append(evaluate(
    "MLP (tuned)", p_mlp_best, y_test_np, time_mlp_best, mlp_best.count_params(),
    measure_latency(lambda X: mlp_predict(mlp_best, X), X_test)))

p_ens = to_proba((p_mlp_best + p_tab) / 2)
probas["Ensemble (MLP+TabNet)"] = p_ens
results.append(evaluate(
    "Ensemble (MLP+TabNet)", p_ens, y_test_np,
    time_mlp_best + time_tabnet,
    mlp_best.count_params() + sum(p.numel() for p in tabnet.network.parameters()),
    measure_latency(lambda X: to_proba((mlp_predict(mlp_best, X) + tabnet_predict(tabnet, X)) / 2), X_test)))

table = pd.DataFrame(results).set_index("Model")
table.round(4)
```

**[JEDA & JELASKAN]**
- Pemilihan konfigurasi berdasarkan **validasi**, evaluasi akhir di **uji**.
- **Ensemble soft voting**: rata-rata peluang dari dua model. Analogi: dua dokter dengan cara berpikir berbeda; diagnosis gabungan biasanya lebih stabil jika kesalahan mereka tidak persis sama.
- Ensemble tidak dijamin menang. Jika dua model sama-sama salah di kasus yang sama, hasilnya tidak membaik. Bacalah sesuai angka.
- Harga ensemble: dua kali parameter dan dua kali latensi.

**[JELASKAN OUTPUT]**
Tabel kini berisi empat baris. Tunjukkan apakah tuning dan ensemble meningkatkan F1 macro dibanding model dasar, dan seberapa besar. Peningkatan kecil tetap dilaporkan apa adanya.

**[KETIK]**
```python
table[metric_cols].plot(kind="bar", figsize=(11, 4.5), rot=10)
plt.title("Perbandingan seluruh model pada data uji")
plt.ylabel("Skor")
plt.ylim(0, 1)
plt.legend(loc="lower right", fontsize=8)
save_fig("09_perbandingan_semua_model")

analysis_text(table, probas, y_test_np)
BEST_MODEL = table["F1 (macro)"].idxmax()
print("Model terbaik keseluruhan:", BEST_MODEL)
```

**[JEDA & JELASKAN]**
Satu grafik final untuk README, dan `BEST_MODEL` akan kita simpan ke metadata supaya dashboard bisa menampilkannya.

---

## BAGIAN 11 — EXPLAINABLE AI DENGAN SHAP

**[NGOMONG]**
"Nilai plus berikutnya: XAI. Model deep learning sering disebut kotak hitam. Dengan SHAP kita buka kotaknya: fitur apa yang mendorong prediksi ke Severity tertentu."

**[JEDA & JELASKAN]**
- SHAP menghitung kontribusi setiap fitur terhadap prediksi, berdasarkan teori permainan (nilai Shapley). Analogi: setelah tim menang, kita bagi "jasa" ke tiap pemain secara adil.
- Nilai SHAP positif = fitur mendorong prediksi ke kelas itu; negatif = menjauhkan.
- Kita pakai `KernelExplainer` karena bersifat *model-agnostic*: bisa dipakai di Keras maupun PyTorch TabNet dengan cara yang sama. Konsekuensinya lambat, jadi kita batasi 100 sampel uji dan 25 titik latar belakang.

**[KETIK]**
```python
N_EXPLAIN = 100
NSAMPLES = 300

background = shap.kmeans(X_train, 25)
X_explain = X_test[:N_EXPLAIN]

def to_class_first(sv):
    if isinstance(sv, list):
        return np.stack(sv)
    sv = np.asarray(sv)
    if sv.ndim == 3:
        return sv.transpose(2, 0, 1)
    return sv[None]

f_mlp = lambda x: mlp_predict(mlp_best, np.asarray(x, dtype=np.float32))
f_tab = lambda x: tabnet_predict(tabnet, np.asarray(x, dtype=np.float32))
```

**[JEDA & JELASKAN]**
- `shap.kmeans` meringkas data latih menjadi 25 titik representatif sebagai "pembanding normal".
- `to_class_first` menyeragamkan format keluaran SHAP yang berbeda antar versi library menjadi bentuk (kelas, sampel, fitur).
- `f_mlp` dan `f_tab` adalah pembungkus: SHAP hanya perlu fungsi "masukkan angka, keluarkan peluang".

**[KETIK]**
```python
t0 = time.time()
explainer_mlp = shap.KernelExplainer(f_mlp, background)
sv_mlp = to_class_first(explainer_mlp.shap_values(X_explain, nsamples=NSAMPLES))
print("SHAP MLP selesai:", round(time.time() - t0, 1), "detik", sv_mlp.shape)
```

**[JELASKAN OUTPUT]**
Bentuk (4, 100, ~49): 4 kelas, 100 sampel, tiap fitur punya satu nilai SHAP. Proses ini bisa beberapa menit, wajar.

**[KETIK]**
```python
t0 = time.time()
explainer_tab = shap.KernelExplainer(f_tab, background)
sv_tab = to_class_first(explainer_tab.shap_values(X_explain, nsamples=NSAMPLES))
print("SHAP TabNet selesai:", round(time.time() - t0, 1), "detik", sv_tab.shape)
```

**[JEDA & JELASKAN]**
Hal yang sama untuk TabNet. Karena memakai fungsi pembungkus, kodenya identik walau frameworknya berbeda. Inilah keunggulan KernelExplainer.

**[KETIK]**
```python
imp_mlp = np.abs(sv_mlp).mean(axis=(0, 1))
imp_tab = np.abs(sv_tab).mean(axis=(0, 1))

imp = pd.DataFrame({"fitur": FEATURES, "MLP": imp_mlp, "TabNet": imp_tab})
top = imp.assign(total=imp["MLP"] + imp["TabNet"]).nlargest(15, "total").drop(columns="total")
top = top.iloc[::-1]

pos = np.arange(len(top))
plt.figure(figsize=(9, 6))
plt.barh(pos - 0.2, top["MLP"], height=0.4, label="MLP")
plt.barh(pos + 0.2, top["TabNet"], height=0.4, label="TabNet")
plt.yticks(pos, top["fitur"])
plt.xlabel("Rata-rata |nilai SHAP| (semua kelas)")
plt.title("15 fitur paling berpengaruh (SHAP global)")
plt.legend()
save_fig("10_shap_global")
```

**[JEDA & JELASKAN]**
- Rata-rata nilai mutlak SHAP = "seberapa besar rata-rata pengaruh fitur ini". Makin panjang batang, makin penting.
- Dua batang per fitur: apakah dua model sepakat fitur mana yang penting? Jika urutannya mirip, itu kabar baik: yang dipelajari model memang sinyal di data, bukan kebetulan.
- Fitur lokasi (lat/lng) dan waktu biasanya tinggi. Interpretasikan sesuai grafik yang muncul, jangan menebak sebelum melihat.

**[JELASKAN OUTPUT]**
Sebutkan tiga fitur teratas dari grafik dan beri alasan yang masuk akal, misalnya lokasi mewakili karakter wilayah/jalan, jam mewakili kepadatan lalu lintas.

**[KETIK]**
```python
plt.figure()
shap.summary_plot(sv_mlp[3], X_explain, feature_names=FEATURES,
                  max_display=15, show=False)
plt.title("SHAP MLP — arah pengaruh fitur terhadap Severity 4")
save_fig("11_shap_beeswarm_mlp_severity4")
```

**[JEDA & JELASKAN]**
- Cara baca beeswarm: setiap titik = satu kecelakaan. Posisi horizontal = dorongan ke Severity 4 (kanan = menaikkan peluang). Warna = nilai fitur (merah tinggi, biru rendah).
- Contoh membaca: jika titik merah (jam tinggi) bergerombol di kanan, berarti nilai fitur tinggi mendorong ke Severity 4. Baca sesuai pola yang muncul.
- Ini jawaban atas pertanyaan "bagaimana arah pengaruhnya", yang tidak dijawab oleh feature importance biasa.

**[KETIK]**
```python
i = 0
proba_i = f_mlp(X_explain[i:i + 1])[0]
k = int(proba_i.argmax())
print("Prediksi MLP:", CLASS_NAMES[k], "| peluang:", proba_i.round(3))
print("Label aktual:", CLASS_NAMES[int(y_test_np[i])])

exp = shap.Explanation(values=sv_mlp[k][i],
                       base_values=explainer_mlp.expected_value[k],
                       data=X_explain[i],
                       feature_names=FEATURES)
plt.figure()
shap.plots.waterfall(exp, max_display=12, show=False)
save_fig("12_shap_lokal_waterfall")
```

**[JEDA & JELASKAN]**
- Penjelasan **lokal** untuk satu kecelakaan: dimulai dari rata-rata dasar (E[f(x)]), tiap fitur menambah atau mengurangi hingga sampai ke nilai akhir f(x).
- Bar merah menaikkan peluang kelas yang diprediksi; biru menurunkan.
- Inilah yang nanti tampil di dashboard Fase 2: pengguna mengisi data, lalu melihat "mengapa model memprediksi begitu".
- Nilai fitur di grafik berskala terstandar (hasil StandardScaler), bukan satuan asli. Di dashboard kita terjemahkan.

**[KETIK]**
```python
tab_imp = pd.Series(tabnet.feature_importances_, index=FEATURES)
cmp_imp = pd.DataFrame({
    "TabNet (attention mask)": tab_imp.nlargest(10).index,
    "SHAP TabNet": pd.Series(imp_tab, index=FEATURES).nlargest(10).index,
    "SHAP MLP": pd.Series(imp_mlp, index=FEATURES).nlargest(10).index,
})
cmp_imp.index = cmp_imp.index + 1
cmp_imp
```

**[JEDA & JELASKAN]**
- TabNet punya cara penjelasan bawaan: *attention mask* (`feature_importances_`). SHAP adalah penjelasan **post-hoc** dari luar.
- Membandingkan keduanya memberi keyakinan: jika top fitur beririsan, penjelasan konsisten.
- Jika ada perbedaan, wajar: mask menunjukkan fitur yang *dipilih* model, SHAP mengukur dampak ke *keluaran*. Dua pertanyaan berbeda.

**[JELASKAN OUTPUT]**
Tiga kolom top 10. Tunjukkan irisannya, tidak perlu identik.

---

## BAGIAN 12 — SIMPAN ARTEFAK UNTUK FASE 2 (DASHBOARD)

**[NGOMONG]**
"Semua yang dibutuhkan dashboard kita simpan sekarang: preprocessor, kedua model, metadata, data latar belakang SHAP, dan contoh input."

**[KETIK]**
```python
joblib.dump(preprocessor, "artifacts/preprocessor.pkl")
mlp_best.save("artifacts/mlp_model.keras")
tabnet.save_model("artifacts/tabnet_model")

np.save("artifacts/shap_background.npy", np.asarray(background.data, dtype=np.float32))
X_test_raw.head(20).to_csv("artifacts/sample_inputs.csv", index=False)
table.round(4).to_csv("artifacts/metrics_table.csv")
tuning.round(4).to_csv("artifacts/tuning_table.csv")
cmp_imp.to_csv("artifacts/importance_comparison.csv")

print(os.listdir("artifacts"))
```

**[JEDA & JELASKAN]**
- Preprocessor harus ikut disimpan: dashboard wajib mengubah input pengguna dengan aturan yang **persis sama** dengan saat training. Analogi: kamus penerjemah yang sama.
- `tabnet.save_model` otomatis membuat file `.zip`.
- `shap_background.npy` dipakai dashboard sebagai titik pembanding SHAP.
- `sample_inputs.csv` = contoh baris nyata untuk tombol "isi contoh" di dashboard.

**[KETIK]**
```python
cat_options = {c: list(map(str, cats)) for c, cats in
               zip(CAT, preprocessor.named_transformers_["cat"].categories_)}

num_stats = {c: {"min": float(X_train_raw[c].min()),
                 "max": float(X_train_raw[c].max()),
                 "median": float(X_train_raw[c].median())} for c in NUM}

meta = {
    "title": "Prediksi Tingkat Keparahan Dampak Kecelakaan Lalu Lintas (MLP & TabNet + SHAP)",
    "dataset": "US Accidents (Moosavi et al.) — https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents",
    "raw_features": RAW_FEATURES,
    "num_features": NUM,
    "flag_features": FLAGS,
    "cat_features": CAT,
    "model_features": FEATURES,
    "class_names": CLASS_NAMES,
    "cat_options": cat_options,
    "num_stats": num_stats,
    "mlp_config": best_name,
    "best_model": BEST_MODEL,
    "cap_per_class": CAP,
    "n_rows_used": int(len(X_raw)),
    "total_rows_original": int(TOTAL_ROWS),
    "metrics": table.round(4).to_dict(orient="index"),
}

with open("artifacts/meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print(json.dumps({k: meta[k] for k in ["mlp_config", "best_model", "n_rows_used"]}, indent=2))
```

**[JEDA & JELASKAN]**
- `meta.json` = "kartu identitas" proyek: urutan fitur, pilihan kategori, batas min/max slider, daftar metrik. Dashboard Fase 2 membaca file ini agar formnya otomatis mengikuti data, tidak ditulis manual.
- Urutan `raw_features` harus dijaga karena preprocessor mengenali kolom lewat nama dan urutan.

**[KETIK]**
```python
shutil.make_archive("artifacts_uap", "zip", "artifacts")
print(round(os.path.getsize("artifacts_uap.zip") / 1e6, 2), "MB")

try:
    from google.colab import files
    files.download("artifacts_uap.zip")
except ImportError:
    print("Bukan di Colab, file ada di folder kerja.")
```

**[JEDA & JELASKAN]**
Semua artefak dikemas jadi satu zip dan diunduh. Zip ini yang kita bawa ke VS Code untuk Fase 2. Simpan juga salinannya di Google Drive.

**[JELASKAN OUTPUT]**
Ukuran zip (puluhan MB) dan unduhan otomatis di browser.

---

## BAGIAN 13 — RINGKASAN, BAHAN JAWABAN ASISTEN, & CHECKLIST README

**[NGOMONG]**
"Terakhir, kita rangkum dan siapkan bahan menjelaskan ke asisten. Poin 'Explanation of the Analysis Result Model' dan 'Answering Assistant's Questions' bobotnya masing-masing 20, jadi bagian ini sama pentingnya dengan kodingnya."

**[KETIK]**
```python
print("RINGKASAN HASIL")
print("=" * 60)
print(f"Data asli          : {TOTAL_ROWS:,} baris")
print(f"Data dipakai       : {len(X_raw):,} baris, {len(RAW_FEATURES)} fitur mentah, {len(FEATURES)} setelah encoding")
print(f"Model              : MLP (Keras) dan TabNet (PyTorch), plus tuning dan ensemble")
print(f"Model terbaik      : {BEST_MODEL}")
print()
print(table[["Accuracy", "F1 (macro)", "ROC-AUC (OvR)"]].round(4))
```

**[JEDA & JELASKAN]**
Satu layar ringkasan untuk dibacakan di awal presentasi ke asisten.

### Bahan Jawaban: Pertanyaan yang Mungkin Ditanyakan Asisten

1. **Kenapa dua model ini?** MLP adalah baseline deep learning klasik untuk tabular. TabNet adalah deep learning khusus tabular berbasis attention. Jadi kita membandingkan pendekatan "semua fitur sekaligus" dengan "pilih fitur bertahap".
2. **Kenapa sampling 50 ribu per kelas?** Dataset asli sangat timpang, kelas 2 mendominasi. Tanpa penyeimbangan, model cukup menebak kelas mayoritas. Konsekuensinya: peluang model tidak mencerminkan frekuensi dunia nyata, dan itu keterbatasan yang kita akui.
3. **Kenapa macro-F1, bukan accuracy saja?** Macro-F1 memberi bobot sama ke tiap kelas, jadi kelas jarang tidak tenggelam. Pada data uji yang seimbang accuracy juga bermakna, tapi macro-F1 tetap lebih jujur.
4. **Apa itu data leakage dan apa yang kamu buang?** Fitur yang baru diketahui setelah kejadian (Distance, End_Time, End_Lat/Lng). Kita buang agar model tidak mengintip jawaban.
5. **Kenapa preprocessing di-fit hanya di data latih?** Agar statistik data uji tidak bocor ke proses belajar.
6. **Kenapa model ini akurasinya tidak sangat tinggi?** Severity diukur dari dampak ke lalu lintas, yang dipengaruhi banyak faktor yang tidak ada di data (jumlah kendaraan, respons petugas, durasi penanganan). Fitur kita hanya kondisi saat kejadian. Batas atas prediktabilitasnya memang terbatas.
7. **Bedanya SHAP dengan feature importance TabNet?** TabNet mask menunjukkan fitur yang dipilih model saat memproses; SHAP mengukur dampak tiap fitur pada keluaran dan bisa menunjukkan arah pengaruh serta berlaku di model apa pun.
8. **Kenapa KernelExplainer, dan apa kelemahannya?** Model-agnostic sehingga sama untuk Keras dan PyTorch. Lambat dan hanya memakai sampel dan titik latar belakang terbatas, jadi hasilnya perkiraan.
9. **Apa yang kamu lakukan untuk meningkatkan akurasi?** Preprocessing (grup cuaca, fitur waktu, imputasi, scaling, one-hot), tuning MLP lewat tiga konfigurasi yang dinilai di validasi, dan ensemble soft voting.
10. **Apa keterbatasan penelitian ini?** Grid tuning kecil; sampel 200 ribu dari 7,7 juta; SHAP hanya 100 sampel; data hanya wilayah AS; target mengukur dampak lalu lintas, bukan korban; belum diuji validasi silang atau pada periode waktu berbeda.
11. **Apa arti Severity 1–4?** Dampak pada lalu lintas (1 paling ringan, 4 paling panjang/berat), bukan tingkat cedera.

Catatan: jawaban angka (model mana menang, selisih, fitur teratas) **harus diambil dari output notebook milikmu sendiri**, bukan dari skrip ini.

### Checklist README.md (syarat UAP poin 6)

| Bagian README | Isi yang diambil dari notebook |
|---|---|
| Project Description | Latar belakang (kecelakaan lalu lintas, perlunya estimasi dampak), tujuan, catatan arti Severity |
| Dataset | Tautan Kaggle, jumlah baris asli dan terpakai, fitur yang dibuang beserta alasan |
| Installation Steps | `pip install -r requirements.txt`, perintah menjalankan dashboard |
| Model Description | Arsitektur MLP dan TabNet, hyperparameter, tuning, ensemble |
| Results and Analysis | `metrics_table.csv`, grafik 07–10 dan teks analisis, SHAP 10–12 |
| Live Demo Link | Diisi setelah Fase 2 dideploy |

Checklist akhir sebelum Fase 2:
- Notebook berjalan dari atas ke bawah tanpa error (Runtime → Restart and run all).
- Folder `artifacts/figures` berisi 12 gambar.
- `artifacts_uap.zip` terunduh dan tersimpan.
- Notebook (.ipynb) di-commit ke GitHub, dengan output sel tidak dihapus.
- Peringatan UAP: kemiripan kode signifikan dengan mahasiswa lain membatasi nilai maksimal D, jadi ubah gaya penamaan, struktur fitur, dan konfigurasi tuning sesuai pilihan Anda sendiri.

**[NGOMONG]**
"Selesai Fase 1. Kita punya dua model yang sudah dibandingkan, ditingkatkan, dan dijelaskan dengan SHAP, plus semua artefak siap. Di Fase 2 kita bangun dashboard web yang memakai artefak ini, lengkap dengan form input interaktif dan penjelasan SHAP per prediksi."
