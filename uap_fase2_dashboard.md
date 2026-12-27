# SKRIP LIVE CODING — UAP MACHINE LEARNING
## FASE 2 — DASHBOARD WEB (VS Code + Streamlit)
### Prediksi Tingkat Keparahan Dampak Kecelakaan Lalu Lintas Menggunakan MLP dan TabNet Berbasis Web dengan SHAP

Prasyarat: Fase 1 selesai dan `artifacts_uap.zip` sudah terunduh.
Format skrip: `[NGOMONG]` → `[KETIK]` → `[JEDA & JELASKAN]` → `[JELASKAN OUTPUT]`.
Tanda `**[KETIK]** \`nama/berkas\`` berarti kode di bawahnya diketik ke berkas itu. Beberapa blok berturut-turut dengan nama berkas sama = ditambahkan ke bawah berkas yang sama.
Tidak ada komentar `#` di dalam kode.

---

## PETA KRITERIA UAP → DASHBOARD

| Kriteria UAP | Di mana ditunjukkan di dashboard |
|---|---|
| Creative web: UI/UX responsif | Tema gelap kustom, kolom otomatis menumpuk di layar kecil, grafik SVG yang menyesuaikan lebar |
| Visualisasi hasil prediksi | Grafik batang 3D isometrik peluang Severity 1–4, ring confidence, kubus orbit 3D |
| XAI (SHAP) | Kartu "SHAP Lokal": kontribusi fitur untuk input yang diisi pengguna, bisa dipilih per kelas |
| Input data interaktif | Slider, dropdown, multi-pilih fasilitas jalan, tombol "Isi Contoh" dan reset |
| Perbandingan dua model | Halaman "Perbandingan Model": benchmark 3D, radar, tabel metrik, confusion matrix, analisis otomatis |
| Peningkatan akurasi | Opsi model Ensemble dan MLP Tuned langsung bisa dicoba di halaman prediksi |
| Deployment | Streamlit Community Cloud (disebut di soal) |
| Dokumentasi & GitHub | Bagian 9: README + langkah push GitHub |
| Menjawab asisten | Halaman "Q&A Asisten" + Bagian 10 |

Catatan teknologi: soal menyebut Custom Web (HTML/PHP) sebagai yang direkomendasikan, tetapi Streamlit juga diizinkan dan bisa langsung di-publish. Kita pakai Streamlit supaya model Python (Keras, PyTorch, SHAP) bisa dipanggil langsung tanpa membuat API terpisah. Tampilannya kita buat kustom dengan CSS dan grafik HTML/SVG, jadi tidak terlihat seperti Streamlit standar.

---

## BAGIAN 1 — TAMBAHAN DI NOTEBOOK FASE 1 (JALANKAN DI COLAB)

**[NGOMONG]**
"Sebelum pindah ke VS Code, ada satu sel tambahan di notebook Fase 1. Dashboard kita butuh beberapa data yang belum kita simpan: confusion matrix, akurasi ordinal, tren per jam, dan jumlah kelas. Sel ini dijalankan di sesi Colab yang sama, setelah Bagian 12."

**[KETIK]** `(sel baru di notebook Colab Fase 1, setelah Bagian 12)`
```python
ordinal_acc = {}
confusion = {}
for name, p in probas.items():
    pred = p.argmax(axis=1)
    ordinal_acc[name] = float((np.abs(pred - y_test_np) <= 1).mean())
    confusion[name] = confusion_matrix(y_test_np, pred, normalize="true").round(4).tolist()

hour_json = {
    str(s): [float(hour_share.loc[h, s]) if h in hour_share.index else 0.0 for h in range(24)]
    for s in hour_share.columns
}

eda = {
    "counts_original": {str(k): int(v) for k, v in counts.items()},
    "counts_balanced": {str(k + 1): int(v) for k, v in y.value_counts().sort_index().items()},
    "hour_share": hour_json,
    "ordinal_acc": ordinal_acc,
    "confusion": confusion,
}

with open("artifacts/eda.json", "w") as f:
    json.dump(eda, f)

import sklearn
print("tensorflow-cpu==" + tf.__version__)
print("torch==" + torch.__version__.split("+")[0])
print("pytorch-tabnet==" + __import__("importlib.metadata", fromlist=["version"]).version("pytorch-tabnet"))
print("shap==" + shap.__version__)
print("scikit-learn==" + sklearn.__version__)
print("pandas==" + pd.__version__)
print("numpy==" + np.__version__)
print("joblib==" + joblib.__version__)

shutil.make_archive("artifacts_uap", "zip", "artifacts")
try:
    from google.colab import files
    files.download("artifacts_uap.zip")
except ImportError:
    print("Bukan di Colab, file ada di folder kerja.")
```

**[JEDA & JELASKAN]**
- **Akurasi ordinal ±1**: persentase prediksi yang benar atau meleset hanya satu tingkat. Karena Severity berurutan, meleset dari 3 ke 4 lebih ringan daripada dari 1 ke 4.
- **Confusion matrix** dinormalisasi per baris dan disimpan untuk halaman perbandingan.
- `hour_json` menyimpan proporsi tiap Severity per jam untuk grafik tren.
- Kode juga mencetak **versi library**. Catat output ini: versi di VS Code harus sama dengan di Colab, kalau tidak, model `.keras` atau preprocessor bisa gagal dimuat.
- Zip dibuat ulang dan terunduh lagi (yang lama ditimpa).

**[JELASKAN OUTPUT]**
Daftar baris `paket==versi`. Salin semuanya ke catatan, akan dipakai di `requirements.txt`.

---

## BAGIAN 2 — SETUP PROYEK DI VS CODE

**[NGOMONG]**
"Sekarang kita ke VS Code. Pertama buat folder proyek, lalu virtual environment, lalu pasang library."

**[KETIK]** `(terminal — PowerShell atau Terminal VS Code)`
```text
mkdir uap-accident-severity
cd uap-accident-severity
python -m venv .venv
.venv\Scripts\activate
python --version
```

**[JEDA & JELASKAN]**
- Di macOS/Linux, aktivasinya `source .venv/bin/activate`.
- Gunakan **Python 3.11 atau 3.12**. TensorFlow dan PyTorch belum tentu mendukung versi Python yang terlalu baru.
- Analogi venv: kotak peralatan terpisah untuk proyek ini, sehingga library proyek lain tidak bentrok.
- Di VS Code: Ctrl+Shift+P → "Python: Select Interpreter" → pilih yang ada `.venv`.

**[NGOMONG]**
"Buat struktur foldernya. Ini target akhir kita."

**[KETIK]** `(struktur folder — buat folder dan berkas kosong lewat Explorer VS Code)`
```text
uap-accident-severity/
├── .streamlit/
│   └── config.toml
├── artifacts/
│   ├── figures/
│   ├── preprocessor.pkl
│   ├── mlp_model.keras
│   ├── tabnet_model.zip
│   ├── shap_background.npy
│   ├── meta.json
│   ├── eda.json
│   ├── sample_inputs.csv
│   ├── metrics_table.csv
│   ├── tuning_table.csv
│   └── importance_comparison.csv
├── assets/
│   └── style.css
├── core/
│   ├── artifacts.py
│   ├── charts.py
│   ├── config.py
│   └── inference.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

**[JEDA & JELASKAN]**
- `artifacts/` = hasil Fase 1 (ekstrak `artifacts_uap.zip` ke sini, isi zip langsung di dalam folder `artifacts`, bukan folder bersarang).
- `core/` = logika (memuat model, prediksi, SHAP, grafik). `app.py` hanya urusan tampilan. Pemisahan ini membuat kode mudah dijelaskan: "tampilan terpisah dari otak".
- `assets/style.css` = seluruh tema visual.

**[KETIK]** `requirements.txt`
```text
streamlit==1.69.0
tensorflow-cpu
torch
pytorch-tabnet
shap
scikit-learn
pandas
numpy
joblib
```

**[JEDA & JELASKAN]**
- Ganti baris tanpa versi dengan versi **persis dari output Colab** di Bagian 1 (contoh `tensorflow-cpu==2.xx.x`). Versi Keras dan scikit-learn yang berbeda adalah penyebab paling umum "model tidak mau dimuat".
- `tensorflow-cpu` cukup karena dashboard hanya inferensi, tidak butuh GPU.
- Streamlit **tidak** memakai versi 1.37.0 dari modul 6: versi lama itu membatasi `protobuf` dan bisa bentrok dengan TensorFlow terbaru. Kita pakai versi baru yang sudah diuji di skrip ini (1.69.0).

**[KETIK]** `(terminal)`
```text
pip install -r requirements.txt
```

**[JELASKAN OUTPUT]**
Instalasi beberapa menit (library besar). Kalau torch gagal karena ukuran, cukup ulangi perintahnya.

**[KETIK]** `.streamlit/config.toml`
```toml
[theme]
base = "dark"
primaryColor = "#4ade80"
backgroundColor = "#0a0c10"
secondaryBackgroundColor = "#121820"
textColor = "#e6edf3"
font = "sans serif"
borderColor = "#222c3a"

[server]
headless = true

[browser]
gatherUsageStats = false
```

**[JEDA & JELASKAN]**
Tema dasar gelap dan warna aksen hijau. Widget bawaan Streamlit (slider, tag) otomatis memakai warna ini. Sisanya kita atur lewat CSS.

**[KETIK]** `.gitignore`
```text
.venv/
__pycache__/
*.pyc
.DS_Store
```

**[JEDA & JELASKAN]**
Folder `artifacts/` **tidak** di-ignore: model harus ikut ke GitHub supaya aplikasi bisa jalan saat dideploy.

---

## BAGIAN 3 — KONFIGURASI & KONSTANTA

**[NGOMONG]**
"Kita mulai dari berkas konstanta, supaya angka dan teks yang dipakai di banyak tempat ada satu sumber."

**[KETIK]** `core/config.py`
```python
PAGES = ["Prediksi & SHAP", "Perbandingan Model", "EDA & Dataset", "Q&A Asisten"]

DAYS = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

SEV_NAMES = ["Ringan", "Sedang", "Tinggi", "Sangat Tinggi"]

SEV_DESC = [
    "Gangguan lalu lintas singkat dan terbatas.",
    "Gangguan lalu lintas sedang, antrean pendek.",
    "Gangguan lalu lintas panjang, antrean signifikan.",
    "Gangguan lalu lintas terpanjang, penutupan atau antrean sangat panjang.",
]

MODEL_KEYS = {
    "Ensemble": "Ensemble (MLP+TabNet)",
    "MLP Tuned": "MLP (tuned)",
    "TabNet": "TabNet",
}

SHORT = {
    "MLP": "MLP Base",
    "TabNet": "TabNet",
    "MLP (tuned)": "MLP Tuned",
    "Ensemble (MLP+TabNet)": "Ensemble",
}

UI = {
    "lat": (24.5, 49.5, 0.01),
    "lng": (-125.0, -66.5, 0.01),
    "temperature_f": (-20.0, 115.0, 0.5),
    "humidity": (0.0, 100.0, 1.0),
    "pressure_in": (27.0, 31.5, 0.01),
    "visibility_mi": (0.0, 20.0, 0.5),
    "wind_speed_mph": (0.0, 60.0, 0.5),
    "precip_in": (0.0, 2.0, 0.01),
}

UNITS = {
    "temperature_f": "°F",
    "visibility_mi": "mi",
    "precip_in": "in",
    "humidity": "%",
    "pressure_in": "in",
    "wind_speed_mph": "mph",
}

PREFERRED = {"weather_group": "Rain", "wind_dir": "W", "sunrise_sunset": "Day"}
```

**[JEDA & JELASKAN]**
- `UI` = batas (min, max, langkah) slider. Batas ini sengaja dibuat wajar secara fisik (misalnya suhu −20 sampai 115 °F) supaya pengguna tidak memasukkan angka tidak masuk akal yang jauh di luar data latih.
- `SEV_DESC` mengingatkan bahwa Severity = **dampak lalu lintas**, bukan korban.
- `MODEL_KEYS` memetakan nama tombol di UI ke nama model di tabel metrik Fase 1.

---

## BAGIAN 4 — MEMUAT ARTEFAK

**[NGOMONG]**
"Berikutnya modul yang memuat semua artefak Fase 1: preprocessor, MLP, TabNet, dan metadata."

**[KETIK]** `core/artifacts.py`
```python
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ART = Path(__file__).resolve().parent.parent / "artifacts"

REQUIRED = ["preprocessor.pkl", "mlp_model.keras", "tabnet_model.zip",
            "shap_background.npy", "meta.json"]


def artifact_status():
    return {name: (ART / name).exists() for name in REQUIRED}


@st.cache_resource(show_spinner="Memuat model dan preprocessor...")
def load_all():
    from tensorflow import keras
    from pytorch_tabnet.tab_model import TabNetClassifier

    meta = json.loads((ART / "meta.json").read_text(encoding="utf-8"))
    pre = joblib.load(ART / "preprocessor.pkl")
    mlp = keras.models.load_model(str(ART / "mlp_model.keras"))
    tab = TabNetClassifier()
    tab.load_model(str(ART / "tabnet_model.zip"))
    bg = np.load(ART / "shap_background.npy")
    return {"meta": meta, "pre": pre, "mlp": mlp, "tab": tab, "bg": bg}


@st.cache_data
def load_eda():
    path = ART / "eda.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def load_samples():
    return pd.read_csv(ART / "sample_inputs.csv")


@st.cache_data
def load_tuning():
    path = ART / "tuning_table.csv"
    return pd.read_csv(path) if path.exists() else None
```

**[JEDA & JELASKAN]**
- `@st.cache_resource`: model dimuat **sekali** lalu dipakai semua pengguna dan semua interaksi. Tanpa ini, setiap kali slider digeser model akan dimuat ulang dan dashboard lambat. Analogi: menyalakan mesin sekali di pagi hari, bukan tiap pelanggan datang.
- `@st.cache_data`: untuk data biasa (tabel, JSON) yang cukup disalin.
- `import` TensorFlow dan TabNet ditaruh di dalam fungsi supaya aplikasi cepat menampilkan halaman error yang jelas bila artefak hilang.
- `artifact_status` dipakai untuk menampilkan pesan ramah jika ada berkas Fase 1 yang belum disalin.

---

## BAGIAN 5 — INFERENSI & SHAP LOKAL

**[NGOMONG]**
"Ini otaknya: mengubah input pengguna menjadi prediksi, dan menghitung SHAP untuk satu input."

**[KETIK]** `core/inference.py`
```python
import time

import numpy as np
import shap

from core import config as K


def _norm(p):
    p = np.asarray(p, dtype=np.float64)
    return p / p.sum(axis=1, keepdims=True)


def make_predictor(bundle, key):
    mlp, tab = bundle["mlp"], bundle["tab"]

    def f_mlp(x):
        return _norm(mlp.predict(np.asarray(x, dtype=np.float32), verbose=0))

    def f_tab(x):
        return _norm(tab.predict_proba(np.asarray(x, dtype=np.float32)))

    if key == "MLP Tuned":
        return f_mlp
    if key == "TabNet":
        return f_tab
    return lambda x: _norm((f_mlp(x) + f_tab(x)) / 2)
```

**[JEDA & JELASKAN]**
- Fungsi ini mengembalikan fungsi prediksi sesuai pilihan pengguna: MLP saja, TabNet saja, atau rata-rata keduanya (**ensemble yang sama persis** dengan di notebook).
- Pola "fungsi yang mengembalikan fungsi" membuat SHAP nanti bisa memakai kode yang sama untuk ketiga pilihan.
- `_norm` memastikan peluang tiap baris berjumlah 1.

**[KETIK]** `core/inference.py`
```python
def to_class_first(sv):
    if isinstance(sv, list):
        return np.stack(sv)
    sv = np.asarray(sv)
    if sv.ndim == 3:
        return sv.transpose(2, 0, 1)
    return sv[None]


def group_to_raw(meta, vec):
    out = {}
    for name, value in zip(meta["model_features"], vec):
        if name in meta["raw_features"]:
            raw = name
        else:
            raw = next(c for c in meta["cat_features"] if name.startswith(c + "_"))
        out[raw] = out.get(raw, 0.0) + float(value)
    return out
```

**[JEDA & JELASKAN]**
- `to_class_first` menyeragamkan bentuk keluaran SHAP (beda versi library, beda bentuk) menjadi (kelas, sampel, fitur), sama seperti di notebook.
- `group_to_raw`: di notebook SHAP dihitung per kolom **setelah one-hot** (misalnya `weather_group_Rain`, `weather_group_Clear`). Pengguna tidak peduli pecahannya; mereka ingin tahu "cuaca" secara keseluruhan. Fungsi ini **menjumlahkan** nilai SHAP semua kolom one-hot milik fitur yang sama kembali menjadi satu fitur asli. Analogi: menjumlahkan sumbangan per item belanja menjadi sumbangan per kategori.

**[KETIK]** `core/inference.py`
```python
def run(bundle, key, row_df, with_shap=True, nsamples=200):
    meta = bundle["meta"]
    X = bundle["pre"].transform(row_df[meta["raw_features"]]).astype(np.float32)
    f = make_predictor(bundle, key)

    f(X)
    t0 = time.perf_counter()
    proba = f(X)[0]
    latency = (time.perf_counter() - t0) * 1000

    result = {"proba": proba, "pred": int(proba.argmax()), "latency": latency, "key": key}

    if with_shap:
        explainer = shap.KernelExplainer(f, bundle["bg"])
        sv = to_class_first(explainer.shap_values(X, nsamples=nsamples))
        result["shap"] = [group_to_raw(meta, sv[k][0]) for k in range(len(proba))]
        result["base"] = [float(b) for b in np.atleast_1d(explainer.expected_value)]

    return result


def fmt_value(name, value):
    if name == "hour":
        return f"{int(value):02d}:00"
    if name == "dayofweek":
        return K.DAYS[int(value)]
    if isinstance(value, str):
        return value
    unit = K.UNITS.get(name, "")
    if name in ("lat", "lng"):
        text = f"{float(value):.2f}"
    elif float(value).is_integer():
        text = str(int(value))
    else:
        text = f"{float(value):.2f}"
    return f"{text} {unit}".strip()
```

**[JEDA & JELASKAN]**
- Urutan: input mentah → **preprocessor yang sama dengan training** → model → peluang. Inilah alasan preprocessor disimpan di Fase 1.
- `f(X)` dipanggil sekali dulu sebagai pemanasan (TensorFlow lambat di panggilan pertama), baru panggilan kedua diukur sebagai **latensi inferensi**.
- `KernelExplainer(f, bundle["bg"])` memakai 25 titik latar belakang dari Fase 1. `nsamples=200` = jumlah kombinasi fitur yang dicoba. Lebih besar = lebih akurat tapi lebih lambat. Tahan di 200 agar dashboard tetap responsif.
- `result["base"]` = nilai rata-rata prediksi per kelas (titik awal SHAP).
- `fmt_value` memformat nilai untuk ditampilkan: jam jadi `17:00`, suhu jadi `62 °F`.

---

## BAGIAN 6 — TEMA VISUAL (CSS)

**[NGOMONG]**
"Sekarang tampilannya. Semua gaya ada di satu berkas CSS. Kita atur warna, kartu, tombol, dan menu navigasi ala pill."

**[KETIK]** `assets/style.css`
```css
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap");

:root {
  --bg: #0a0c10;
  --card: #121820;
  --line: #222c3a;
  --txt: #e6edf3;
  --mut: #8b98a9;
  --g: #4ade80;
  --c: #22d3ee;
  --o: #f59e0b;
  --r: #ff6b6b;
}

.stApp {
  background: radial-gradient(1100px 520px at 8% -8%, #0f1d16 0%, transparent 60%), var(--bg);
  color: var(--txt);
  font-family: "Inter", sans-serif;
}

header[data-testid="stHeader"],
[data-testid="stSidebar"],
[data-testid="stToolbar"],
#MainMenu,
footer {
  display: none !important;
}

.block-container {
  max-width: 1600px;
  padding: 1rem 1.2rem 3rem;
}

.g { color: var(--g); }
.c { color: var(--c); }
.o { color: var(--o); }
.r { color: var(--r); }
.m { color: var(--mut); }
```

**[JEDA & JELASKAN]**
- `:root` = palet warna tunggal. Mau ganti tema cukup ubah di sini.
- Font Inter untuk teks dan JetBrains Mono untuk label teknis: kombinasi yang memberi kesan dashboard "kontrol".
- Header, sidebar, dan footer bawaan Streamlit disembunyikan agar tampilannya bersih; navigasi kita buat sendiri.
- Kelas `.g .c .o .r` = warna hijau, cyan, oranye, merah untuk teks.

**[KETIK]** `assets/style.css`
```css
.kick {
  font-family: "JetBrains Mono", monospace;
  font-size: 0.72rem !important;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--mut);
  margin: 0;
}

.ttl {
  font-size: 1.22rem;
  font-weight: 600;
  margin: 0.15rem 0 0.35rem;
}

.sub {
  color: var(--mut);
  font-size: 0.86rem;
  line-height: 1.45;
}

.brand {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  font-weight: 700;
  font-size: 1.05rem;
}

.brand i {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  border: 1px solid #1f6b3a;
  background: #11261a;
  display: inline-block;
  position: relative;
}

.brand i::after {
  content: "";
  position: absolute;
  inset: 9px;
  border: 2px solid var(--g);
  border-radius: 3px;
  transform: rotate(45deg);
}

.brand small {
  font-family: "JetBrains Mono", monospace;
  font-weight: 400;
  color: var(--mut);
  letter-spacing: 0.06em;
}

.badge {
  display: inline-block;
  font-family: "JetBrains Mono", monospace;
  font-size: 0.78rem;
  color: var(--g);
  background: #11261a;
  border: 1px solid #1f6b3a;
  padding: 0.35rem 0.8rem;
  border-radius: 999px;
}

.badge::before {
  content: "";
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--g);
  margin-right: 0.5rem;
}

.strip {
  display: flex;
  justify-content: space-between;
  gap: 0.5rem;
  font-family: "JetBrains Mono", monospace;
  font-size: 0.8rem;
  color: var(--mut);
  border: 1px solid var(--line);
  background: #0f141b;
  border-radius: 8px;
  padding: 0.5rem 0.8rem;
  margin: 0.2rem 0 0.6rem;
}

.metric-row {
  display: flex;
  justify-content: space-between;
  font-family: "JetBrains Mono", monospace;
  font-size: 0.82rem;
  padding: 0.2rem 0;
  color: var(--mut);
}

.metric-row b {
  color: var(--txt);
  font-weight: 500;
}

.kpi-val {
  font-family: "JetBrains Mono", monospace;
  font-size: 1.7rem;
  font-weight: 700;
  line-height: 1.1;
}

.kpi-val small {
  font-size: 0.75rem;
  font-weight: 400;
  color: var(--mut);
  margin-left: 0.4rem;
}

.warn {
  font-family: "JetBrains Mono", monospace;
  font-size: 0.78rem !important;
  color: var(--o);
}
```

**[JEDA & JELASKAN]**
- Kartu = elemen `st.container(border=True)`. Warna latar dan garisnya datang dari tema di `config.toml` (`secondaryBackgroundColor` dan `borderColor`), jadi tidak perlu selector CSS yang rapuh.
- `.kick` = label kecil huruf kapital di atas judul kartu, `.ttl` = judul kartu.
- `.brand`, `.badge`: logo dan lencana model aktif di bilah atas, digambar murni dengan CSS tanpa gambar.
- `.strip`, `.metric-row`, `.kpi-val`: potongan kecil yang akan kita pakai ulang di beberapa halaman.

**[KETIK]** `assets/style.css`
```css
div[role="radiogroup"] {
  gap: 0.3rem;
  flex-wrap: wrap;
}

div[role="radiogroup"] label {
  background: transparent;
  border: 1px solid transparent;
  border-radius: 10px;
  padding: 0.3rem 0.85rem;
  margin: 0;
  font-family: "JetBrains Mono", monospace;
  font-size: 0.82rem;
  color: var(--mut);
  cursor: pointer;
}

div[role="radiogroup"] label > div > div:first-child {
  display: none;
}

div[role="radiogroup"] label[data-selected="true"] {
  background: #11261a;
  border-color: #1f6b3a;
  color: var(--g);
}

div[role="radiogroup"] label p {
  font-family: "JetBrains Mono", monospace;
  font-size: 0.82rem;
}

button[kind="primary"] {
  background: var(--g);
  color: #06210f;
  border: 0;
  font-family: "JetBrains Mono", monospace;
  font-weight: 700;
  letter-spacing: 0.07em;
  border-radius: 10px;
  padding: 0.55rem 1rem;
}

button[kind="primary"]:hover {
  background: #6ee79a;
  color: #06210f;
}

button[kind="secondary"] {
  background: #0f141b;
  border: 1px solid var(--line);
  color: var(--txt);
  font-family: "JetBrains Mono", monospace;
  font-size: 0.8rem;
  border-radius: 10px;
}

button[kind="secondary"]:hover {
  border-color: var(--g);
  color: var(--g);
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
  background: #0f141b;
  border-color: var(--line);
}

.stSlider label p,
.stSelectbox label p,
.stMultiSelect label p,
.stNumberInput label p {
  color: var(--mut);
  font-size: 0.86rem;
}

details {
  background: #0f141b;
  border: 1px solid var(--line) !important;
  border-radius: 10px;
}
```

**[JEDA & JELASKAN]**
- Trik utama: `st.radio` horizontal kita ubah jadi **menu pill / segmented control**. Lingkaran radio disembunyikan (`label > div > div:first-child`), dan pilihan aktif diberi latar hijau lewat atribut `data-selected`. Ini dipakai untuk menu navigasi atas dan pemilih model.
- Tombol primer hijau penuh (aksi utama: Eksekusi Prediksi), tombol sekunder gelap dengan garis tipis.
- Kolom input (select, input) diberi latar gelap agar menyatu.

**[KETIK]** `assets/style.css`
```css
.tbl {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.86rem;
}

.tbl th {
  font-family: "JetBrains Mono", monospace;
  font-size: 0.7rem;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--mut);
  text-align: left;
  padding: 0.6rem 0.5rem;
  border-bottom: 1px solid var(--line);
}

.tbl td {
  padding: 0.65rem 0.5rem;
  border-bottom: 1px solid #19212c;
  font-family: "JetBrains Mono", monospace;
}

.tbl tr.best td {
  color: var(--g);
}

.tbl td.nm {
  font-family: "Inter", sans-serif;
  font-weight: 600;
}

.pill {
  display: inline-block;
  font-family: "JetBrains Mono", monospace;
  font-size: 0.7rem;
  padding: 0.18rem 0.55rem;
  border-radius: 999px;
  border: 1px solid var(--line);
  color: var(--mut);
}

.pill.ok {
  color: var(--g);
  border-color: #1f6b3a;
  background: #11261a;
}

.pill.bad {
  color: var(--r);
  border-color: #6b2b2b;
  background: #2a1313;
}

.chip-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 0.5rem;
}

.chip {
  display: flex;
  justify-content: space-between;
  gap: 0.5rem;
  align-items: center;
  font-family: "JetBrains Mono", monospace;
  font-size: 0.8rem;
  border: 1px solid var(--line);
  background: #0f141b;
  border-radius: 8px;
  padding: 0.55rem 0.7rem;
}

.scroll-x {
  overflow-x: auto;
}

@media (max-width: 900px) {
  .block-container { padding: 0.6rem 0.6rem 2rem; }
  .kpi-val { font-size: 1.35rem; }
  .chip-grid { grid-template-columns: 1fr; }
  .brand small { display: none; }
}
```

**[JEDA & JELASKAN]**
- `.tbl` = tabel metrik dengan baris terbaik berwarna hijau; `.pill` = lencana kecil (READY, DROPPED).
- Bagian `@media (max-width: 900px)` = **responsif**: di layar sempit padding diperkecil, font KPI dikecilkan, kotak 2 kolom menjadi 1 kolom. Streamlit sendiri menumpuk kolom otomatis di layar kecil. Syarat UAP "responsive web interface" kita penuhi dua lapis.

---

## BAGIAN 7 — GRAFIK KUSTOM (HTML/SVG)

**[NGOMONG]**
"Grafik kita gambar sendiri dengan SVG supaya bisa 3D isometrik, tanpa library berat. Tiap grafik adalah halaman HTML kecil yang ditampilkan di dalam kartu."

**[KETIK]** `core/charts.py`
```python
import html
import json
import math

GREEN, CYAN, ORANGE, RED = "#4ade80", "#22d3ee", "#f59e0b", "#ff6b6b"
SEV_COLORS = [GREEN, CYAN, ORANGE, RED]

BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;700&display=swap');
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:transparent;color:#e6edf3;font-family:Inter,sans-serif}
.wrap{display:flex;flex-direction:column;height:100vh}
.wrap svg{flex:1;min-height:0;width:100%}
.grid{stroke:#222c3a;stroke-width:1;fill:none}
.tick,.lbl{fill:#8b98a9;font:11px 'JetBrains Mono',monospace}
.val{fill:#e6edf3;font:700 11px 'JetBrains Mono',monospace}
.bar{transform-box:fill-box;transform-origin:50% 100%;animation:grow .7s ease-out both;cursor:pointer}
.bar:hover{filter:brightness(1.25)}
.bar.dim{opacity:.55}
@keyframes grow{from{transform:scaleY(0)}to{transform:scaleY(1)}}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:8px}
.tile{border:1px solid #222c3a;border-radius:10px;padding:8px 4px;text-align:center;font-family:'JetBrains Mono',monospace;background:#0f141b}
.tile small{display:block;color:#8b98a9;font-size:11px}
.tile b{font-size:15px}
.tile.on{border-color:#4ade80;box-shadow:inset 0 0 0 1px #4ade8055}
.legend{display:flex;gap:14px;flex-wrap:wrap;font:11px 'JetBrains Mono',monospace;color:#8b98a9;margin-bottom:4px}
.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}
"""


def _doc(body, extra_css=""):
    return (f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<style>{BASE_CSS}{extra_css}</style></head><body>{body}</body></html>")


def _shade(color, factor):
    h = color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    if factor >= 0:
        r, g, b = (int(c + (255 - c) * factor) for c in (r, g, b))
    else:
        r, g, b = (int(c * (1 + factor)) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def _legend(items):
    dots = "".join(f"<span><i style='background:{c}'></i>{html.escape(n)}</span>" for n, c in items)
    return f"<div class='legend'>{dots}</div>"
```

**[JEDA & JELASKAN]**
- Setiap grafik dibungkus `_doc(...)`: halaman HTML mini lengkap dengan CSS-nya sendiri, karena Streamlit menampilkannya dalam `iframe` terpisah yang tidak mewarisi CSS utama.
- `.wrap` dengan `height:100vh`: grafik mengisi tinggi kartu dan SVG otomatis mengecil/membesar mengikuti lebar layar. Ini bagian dari responsivitas.
- `_shade` membuat warna lebih terang atau lebih gelap dari satu warna dasar. Kita butuh tiga turunan warna untuk menggambar kubus: sisi atas (terang), depan (asli), samping (gelap). Itulah trik efek 3D isometrik.
- Animasi `grow` membuat batang tumbuh dari bawah saat grafik muncul.

**[KETIK]** `core/charts.py`
```python
def iso_bars(groups, labels, vmin=0.0, vmax=1.0, tick="{:.0%}", value_fmt=None, highlight=None):
    W, H, L, R, T, B = 640, 300, 46, 24, 34, 38
    pw, ph = W - L - R, H - T - B
    gw = pw / len(groups)
    base = T + ph
    out = [f"<svg viewBox='0 0 {W} {H}' preserveAspectRatio='xMidYMid meet'>"]

    for t in range(5):
        y = base - ph * t / 4
        v = vmin + (vmax - vmin) * t / 4
        out.append(f"<line class='grid' x1='{L}' x2='{W - R}' y1='{y:.1f}' y2='{y:.1f}'/>")
        out.append(f"<text class='tick' x='{L - 8}' y='{y + 4:.1f}' text-anchor='end'>{tick.format(v)}</text>")

    for gi, group in enumerate(groups):
        n = len(group)
        bw = min(46.0, gw * 0.66 / n)
        gap = 6.0 if n > 1 else 0.0
        d = bw * 0.38
        total = n * bw + (n - 1) * gap + d
        x0 = L + gi * gw + (gw - total) / 2

        for bi, (value, color, tip) in enumerate(group):
            frac = (value - vmin) / (vmax - vmin) if vmax > vmin else 0.0
            h = max(3.0, ph * min(1.0, max(0.0, frac)))
            x = x0 + bi * (bw + gap)
            top = base - h
            dim = " dim" if highlight is not None and gi != highlight else ""
            delay = (gi * n + bi) * 70

            top_face = f"{x:.1f},{top:.1f} {x + d:.1f},{top - d * 0.6:.1f} {x + bw + d:.1f},{top - d * 0.6:.1f} {x + bw:.1f},{top:.1f}"
            side_face = f"{x + bw:.1f},{top:.1f} {x + bw + d:.1f},{top - d * 0.6:.1f} {x + bw + d:.1f},{base - d * 0.6:.1f} {x + bw:.1f},{base:.1f}"

            out.append(f"<g class='bar{dim}' style='animation-delay:{delay}ms'><title>{html.escape(tip)}</title>")
            out.append(f"<polygon points='{top_face}' fill='{_shade(color, 0.35)}'/>")
            out.append(f"<polygon points='{side_face}' fill='{_shade(color, -0.35)}'/>")
            out.append(f"<rect x='{x:.1f}' y='{top:.1f}' width='{bw:.1f}' height='{h:.1f}' fill='{color}'/>")
            if value_fmt:
                out.append(f"<text class='val' x='{x + (bw + d) / 2:.1f}' y='{top - d * 0.6 - 6:.1f}' text-anchor='middle'>{value_fmt.format(value)}</text>")
            out.append("</g>")

        out.append(f"<text class='lbl' x='{L + gi * gw + gw / 2:.1f}' y='{H - 14}' text-anchor='middle'>{html.escape(labels[gi])}</text>")

    out.append("</svg>")
    return "".join(out)
```

**[JEDA & JELASKAN]**
- Ini fungsi inti grafik 3D. Setiap batang = **tiga bidang**: persegi panjang (sisi depan), jajar genjang di atas (sisi atas, lebih terang), jajar genjang di kanan (sisi samping, lebih gelap). Offset `d` membuat kesan kedalaman.
- Sumbu Y bisa dimulai dari `vmin` bukan nol, supaya selisih model yang kecil tetap terlihat. Label sumbu selalu ditampilkan agar tidak menyesatkan.
- `groups` = daftar kelompok batang; tiap batang berisi (nilai, warna, teks tooltip). Arahkan kursor ke batang untuk melihat angka detail (tag `<title>`).
- `highlight` meredupkan kelompok lain, dipakai untuk menandai kelas hasil prediksi.

**[KETIK]** `core/charts.py`
```python
def prob_chart(proba, pred):
    groups = [[(float(p), SEV_COLORS[i], f"Severity {i + 1}: {p:.2%}")] for i, p in enumerate(proba)]
    svg = iso_bars(groups, [f"S{i + 1}" for i in range(4)], 0.0, 1.0, value_fmt="{:.1%}", highlight=pred)
    tiles = "".join(
        f"<div class='tile{' on' if i == pred else ''}'><small>Sev {i + 1}</small>"
        f"<b style='color:{SEV_COLORS[i]}'>{p:.1%}</b></div>"
        for i, p in enumerate(proba)
    )
    return _doc(f"<div class='wrap'>{svg}<div class='tiles'>{tiles}</div></div>")


def compare_chart(names, series, vmin, vmax):
    groups = [
        [(vals[i], color, f"{names[i]} · {label}: {vals[i]:.4f}") for label, color, vals in series]
        for i in range(len(names))
    ]
    svg = iso_bars(groups, names, vmin, vmax, tick="{:.2f}")
    legend = _legend([(label, color) for label, color, _ in series])
    return _doc(f"<div class='wrap'>{legend}{svg}</div>")


def hbar_chart(items, color=GREEN):
    mx = max(v for _, v in items) or 1
    rows = "".join(
        f"<div style='display:grid;grid-template-columns:90px 1fr 90px;gap:10px;align-items:center;margin:6px 0;font:12px JetBrains Mono,monospace'>"
        f"<span style='color:#8b98a9'>{html.escape(n)}</span>"
        f"<div style='background:#0f141b;border:1px solid #222c3a;border-radius:6px;height:12px'>"
        f"<i style='display:block;height:100%;width:{v / mx * 100:.1f}%;background:{c};border-radius:5px'></i></div>"
        f"<b>{v:,}</b></div>"
        for (n, v), c in zip(items, SEV_COLORS)
    )
    return _doc(rows)
```

**[JEDA & JELASKAN]**
- `prob_chart` = grafik peluang 4 kelas + empat kotak kecil S1–S4 di bawahnya. Kelas yang menang disorot, yang lain diredupkan.
- `compare_chart` = batang berkelompok untuk membandingkan model: tiap model punya tiga batang (Macro-F1, ROC-AUC, Ordinal).
- `hbar_chart` = batang horizontal sederhana, dipakai untuk membandingkan jumlah data asli per kelas di halaman EDA.

**[KETIK]** `core/charts.py`
```python
def radar(axes, series):
    cx, cy, R, n = 220, 185, 115, len(axes)

    def pt(i, r):
        a = -math.pi / 2 + 2 * math.pi * i / n
        return cx + r * math.cos(a), cy + r * math.sin(a)

    out = ["<svg viewBox='0 0 440 370'>"]
    for k in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, R * k) for i in range(n)))
        out.append(f"<polygon class='grid' points='{pts}'/>")
    for i, name in enumerate(axes):
        x, y = pt(i, R)
        lx, ly = pt(i, R + 20)
        anchor = "middle" if abs(lx - cx) < 8 else ("start" if lx > cx else "end")
        out.append(f"<line class='grid' x1='{cx}' y1='{cy}' x2='{x:.1f}' y2='{y:.1f}'/>")
        out.append(f"<text class='lbl' x='{lx:.1f}' y='{ly + 4:.1f}' text-anchor='{anchor}'>{html.escape(name)}</text>")
    for name, values, color in series:
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (pt(i, R * min(1.0, max(0.02, v))) for i, v in enumerate(values)))
        out.append(f"<polygon points='{pts}' fill='{color}' fill-opacity='0.18' stroke='{color}' stroke-width='2'><title>{html.escape(name)}</title></polygon>")
    out.append("</svg>")
    legend = _legend([(name, color) for name, _, color in series])
    return _doc(f"<div class='wrap'>{legend}{''.join(out)}</div>")
```

**[JEDA & JELASKAN]**
- **Radar** = grafik laba-laba. Tiap sumbu satu kriteria, makin jauh dari pusat makin baik. Bentuk yang lebih "penuh" = model yang lebih unggul secara menyeluruh.
- `pt(i, r)` menghitung koordinat titik pada sudut ke-i dengan trigonometri (sin/cos). Pentagon = 5 sumbu.
- Dua model digambar bertumpuk dengan warna semi-transparan agar mudah dibandingkan.

**[KETIK]** `core/charts.py`
```python
def line_chart(series):
    W, H, L, R, T, B = 640, 260, 46, 20, 16, 34
    pw, ph = W - L - R, H - T - B
    ymax = max(max(v) for _, v, _ in series)
    ymax = max(0.05, math.ceil(ymax * 20) / 20)
    n = len(series[0][1])

    def X(i):
        return L + pw * i / (n - 1)

    def Y(v):
        return T + ph - ph * v / ymax

    out = [f"<svg viewBox='0 0 {W} {H}'>"]
    for t in range(5):
        v = ymax * t / 4
        out.append(f"<line class='grid' x1='{L}' x2='{W - R}' y1='{Y(v):.1f}' y2='{Y(v):.1f}'/>")
        out.append(f"<text class='tick' x='{L - 8}' y='{Y(v) + 4:.1f}' text-anchor='end'>{v:.0%}</text>")
    for h in range(0, n, 3):
        out.append(f"<text class='tick' x='{X(h):.1f}' y='{H - 10}' text-anchor='middle'>{h:02d}:00</text>")
    for name, values, color in series:
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(values))
        out.append(f"<polyline points='{pts}' fill='none' stroke='{color}' stroke-width='2.2'/>")
        for i, v in enumerate(values):
            out.append(f"<circle cx='{X(i):.1f}' cy='{Y(v):.1f}' r='3' fill='{color}'><title>{html.escape(name)} · {i:02d}:00 · {v:.1%}</title></circle>")
    out.append("</svg>")
    legend = _legend([(name, color) for name, _, color in series])
    return _doc(f"<div class='wrap'>{legend}{''.join(out)}</div>")


def ring(conf, color):
    c = 2 * math.pi * 46
    svg = (
        "<svg viewBox='0 0 120 120'>"
        "<circle cx='60' cy='60' r='46' fill='none' stroke='#222c3a' stroke-width='9'/>"
        f"<circle cx='60' cy='60' r='46' fill='none' stroke='{color}' stroke-width='9' stroke-linecap='round' "
        f"stroke-dasharray='{c * conf:.1f} {c:.1f}' transform='rotate(-90 60 60)'/>"
        f"<text class='val' x='60' y='60' text-anchor='middle' style='font-size:17px'>{conf:.1%}</text>"
        "<text class='lbl' x='60' y='77' text-anchor='middle'>CONF</text></svg>"
    )
    return _doc(f"<div class='wrap'>{svg}</div>")
```

**[JEDA & JELASKAN]**
- `line_chart` = grafik garis proporsi Severity per jam. Setiap titik punya tooltip.
- `ring` = lingkaran progres untuk **confidence** (peluang kelas yang menang). Panjang busur = `keliling × peluang` lewat `stroke-dasharray`. Analogi: speedometer.

**[KETIK]** `core/charts.py`
```python
def orbit(proba):
    data = json.dumps({"p": [float(x) for x in proba], "c": SEV_COLORS})
    js = """
const D=__DATA__;
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
function fit(){cv.width=cv.clientWidth*devicePixelRatio;cv.height=cv.clientHeight*devicePixelRatio}
fit();addEventListener('resize',fit);
const V=[[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
const E=[[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
function draw(t){
  const w=cv.width,h=cv.height,s=Math.min(w,h)*0.2;
  ctx.clearRect(0,0,w,h);
  const a=t/2200,b=0.6;
  const P=V.map((v,i)=>{
    const k=0.65+1.1*D.p[i%4];
    const x=v[0]*k,y=v[1]*k,z=v[2]*k;
    const x1=x*Math.cos(a)+z*Math.sin(a),z1=-x*Math.sin(a)+z*Math.cos(a);
    const y1=y*Math.cos(b)-z1*Math.sin(b),z2=y*Math.sin(b)+z1*Math.cos(b);
    const f=3.5/(3.5+z2);
    return [w/2+x1*s*f,h/2+y1*s*f,i%4];
  });
  ctx.lineWidth=2*devicePixelRatio;
  E.forEach(([i,j])=>{
    ctx.strokeStyle=D.c[P[i][2]];
    ctx.beginPath();ctx.moveTo(P[i][0],P[i][1]);ctx.lineTo(P[j][0],P[j][1]);ctx.stroke();
  });
  P.forEach(p=>{
    ctx.fillStyle=D.c[p[2]];
    ctx.beginPath();ctx.arc(p[0],p[1],3.5*devicePixelRatio,0,7);ctx.fill();
  });
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
""".replace("__DATA__", data)
    css = "canvas{width:100%;height:100vh;display:block}"
    return _doc(f"<canvas id='cv'></canvas><script>{js}</script>", css)
```

**[JEDA & JELASKAN]**
- Kubus yang berputar ini adalah **visualisasi dekoratif yang tetap bermakna**: delapan sudut kubus diberi warna kelas Severity (S1–S4), dan jarak tiap sudut dari pusat dibesarkan sesuai peluang kelas itu. Jika Severity 3 dominan, sudut oranye menjulur jauh, bentuk kubus jadi miring.
- Bagian JavaScript menghitung rotasi 3D (sudut `a`), proyeksi perspektif (`f`), lalu menggambar garis dan titik di `<canvas>` terus-menerus lewat `requestAnimationFrame`.
- Jujur ke asisten: kubus ini ornamen visual, bukan metrik ilmiah. Angka sesungguhnya ada di grafik batang dan SHAP.

**[KETIK]** `core/charts.py`
```python
SHAP_CSS = """
.hd{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;font:12px 'JetBrains Mono',monospace;border:1px solid #222c3a;border-radius:8px;padding:8px 12px;margin-bottom:6px;background:#0f141b}
.row{display:grid;grid-template-columns:minmax(110px,1.15fr) 1.4fr 58px;gap:10px;align-items:center;font:12px 'JetBrains Mono',monospace;padding:5px 0}
.nm{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#c5d0dc}
.trk{position:relative;height:12px;background:#0f141b;border-radius:6px;border:1px solid #222c3a}
.trk i{position:absolute;top:0;bottom:0;border-radius:6px}
.trk u{position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:#3a4657}
.row b{text-align:right}
"""


def shap_rows(items, base, out):
    mx = max([abs(v) for _, v in items] + [1e-9])
    rows = []
    for label, v in items:
        w = abs(v) / mx * 50
        color = RED if v > 0 else CYAN
        left = 50 if v > 0 else 50 - w
        rows.append(
            f"<div class='row'><span class='nm' title='{html.escape(label)}'>{html.escape(label)}</span>"
            f"<div class='trk'><i style='left:{left:.1f}%;width:{w:.1f}%;background:{color}'></i><u></u></div>"
            f"<b style='color:{color}'>{v:+.3f}</b></div>"
        )
    head = (f"<div class='hd'><span>Base E[f(x)]: <b>{base:.3f}</b></span>"
            f"<span style='color:#4ade80'>Output f(x): <b>{out:.3f}</b></span></div>")
    return _doc(head + "".join(rows), SHAP_CSS)


HM_CSS = """
.hm{width:100%;border-collapse:separate;border-spacing:4px;font:12px 'JetBrains Mono',monospace}
.hm th{color:#8b98a9;font-weight:500;padding:6px 4px;text-align:center}
.hm td{text-align:center;padding:12px 4px;border-radius:6px;color:#e6edf3}
"""


def heat_table(matrix, names):
    head = "<tr><th></th>" + "".join(f"<th>Pred {html.escape(n)}</th>" for n in names) + "</tr>"
    rows = []
    for i, row in enumerate(matrix):
        cells = ""
        for j, v in enumerate(row):
            edge = "box-shadow:inset 0 0 0 1px #4ade80;" if i == j else ""
            cells += f"<td style='background:rgba(34,211,238,{0.07 + 0.75 * v:.2f});{edge}'>{v:.2f}</td>"
        rows.append(f"<tr><th>Aktual {html.escape(names[i])}</th>{cells}</tr>")
    return _doc(f"<table class='hm'>{head}{''.join(rows)}</table>", HM_CSS)


def html_table(headers, rows, best=None):
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = ""
    for i, row in enumerate(rows):
        cls = " class='best'" if best == i else ""
        cells = f"<td class='nm'>{html.escape(str(row[0]))}</td>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row[1:])
        body += f"<tr{cls}>{cells}</tr>"
    return f"<div class='scroll-x'><table class='tbl'><tr>{head}</tr>{body}</table></div>"
```

**[JEDA & JELASKAN]**
- `shap_rows`: batang SHAP gaya diverging. Garis tengah = nol. **Merah ke kanan** = fitur mendorong prediksi ke kelas yang dijelaskan; **cyan ke kiri** = menahan. Panjang = besar pengaruh.
- Baris header "Base E[f(x)]" dan "Output f(x)": titik awal rata-rata dan peluang akhir. Total sumbangan fitur menjembatani keduanya (secara perkiraan, karena KernelExplainer berbasis sampling).
- `heat_table`: confusion matrix berwarna. Diagonal diberi garis hijau (prediksi benar).
- `html_table`: tabel biasa yang dibangun dari daftar. Fungsi ini mengembalikan teks HTML mentah (bukan halaman), dipakai di dalam `st.markdown`.

---

## BAGIAN 8 — APLIKASI UTAMA (app.py)

### 8.1 Pembuka, status artefak, dan state

**[NGOMONG]**
"Sekarang berkas utama. Kita mulai dari pengaturan halaman, memuat CSS, dan memastikan artefak lengkap."

**[KETIK]** `app.py`
```python
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from core import artifacts as A
from core import charts as C
from core import config as K
from core import inference as I

ROOT = Path(__file__).parent

st.set_page_config(page_title="Severity AI · UAP Fase 2", page_icon="🛰️",
                   layout="wide", initial_sidebar_state="collapsed")

css = (ROOT / "assets" / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def md(html):
    st.markdown(re.sub(r"\n\s*", "", html), unsafe_allow_html=True)


def show(html, height):
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        components.html(html, height=height)


def head(kicker, title, color="g", sub=""):
    md(f"<p class='kick {color}'>{kicker}</p><div class='ttl'>{title}</div>"
       + (f"<div class='sub'>{sub}</div>" if sub else ""))


status = A.artifact_status()
if not all(status.values()):
    st.error("Artefak Fase 1 belum lengkap di folder `artifacts/`: "
             + ", ".join(k for k, v in status.items() if not v))
    st.stop()

bundle = A.load_all()
meta = bundle["meta"]
eda = A.load_eda()
```

**[JEDA & JELASKAN]**
- `layout="wide"`: memakai seluruh lebar layar, wajib untuk dashboard tiga kolom.
- `md()` = pembungkus untuk menampilkan HTML. Ia menghapus spasi di awal baris, karena di Markdown baris yang menjorok 4 spasi dianggap blok kode dan HTML kita rusak.
- `show()` menampilkan halaman HTML mini (grafik kita) di dalam kartu. Versi Streamlit baru memakai `st.iframe`; versi lama memakai `components.html`. Fungsi ini memilih yang tersedia.
- `head()` = pembuat judul kartu seragam (label kecil, judul, subjudul).
- Jika artefak belum disalin, aplikasi menampilkan pesan jelas dan berhenti, bukan error panjang.

**[KETIK]** `app.py`
```python
def pick(options, want):
    return want if want in options else options[0]


def defaults():
    d = {k: float(min(max(meta["num_stats"][k]["median"], lo), hi))
         for k, (lo, hi, _) in K.UI.items()}
    d["hour"] = 17
    d["month"] = int(min(max(meta["num_stats"]["month"]["median"], 1), 12))
    d["dow_name"] = "Jumat"
    d["pois"] = ["traffic_signal", "junction"]
    d["model_key"] = "Ensemble"
    for c in meta["cat_features"]:
        d[c] = pick(meta["cat_options"][c], K.PREFERRED.get(c, ""))
    return d


DEFAULTS = defaults()
STATE_KEYS = list(DEFAULTS) + ["res", "shap_k"]

for key in STATE_KEYS:
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault("nav", K.PAGES[0])
```

**[JEDA & JELASKAN]**
- `session_state` = "papan catatan" aplikasi. Streamlit menjalankan ulang seluruh skrip tiap interaksi; tanpa papan catatan, semua isian hilang.
- Nilai awal diambil dari **median data latih** (dari `meta.json`), jadi formulir otomatis berisi nilai yang masuk akal.
- Loop pertama adalah trik penting: Streamlit menghapus state widget yang tidak ditampilkan pada satu putaran (misalnya saat pengguna pindah ke halaman Perbandingan). Dengan menugaskan ulang nilainya, isian formulir **tetap tersimpan** saat pengguna kembali.

### 8.2 Bilah navigasi

**[KETIK]** `app.py`
```python
def navbar():
    with st.container(border=True):
        c1, c2, c3 = st.columns([2.4, 5, 2.2], vertical_alignment="center")
        with c1:
            md("<div class='brand'><i></i><span>SEVERITY&nbsp;AI <small>UAP&nbsp;//&nbsp;FASE&nbsp;2</small></span></div>")
        with c2:
            st.radio("Navigasi", K.PAGES, key="nav", horizontal=True, label_visibility="collapsed")
        with c3:
            md(f"<div style='text-align:right'><span class='badge'>{st.session_state.model_key}</span></div>")
```

**[JEDA & JELASKAN]**
- Menu atas = `st.radio` horizontal yang sudah kita ubah gayanya jadi pill di CSS. Pilihannya disimpan di `session_state.nav`.
- Lencana kanan menunjukkan model yang sedang aktif.
- `vertical_alignment="center"` meratakan logo, menu, dan lencana pada satu garis.

### 8.3 Halaman 1 — Prediksi & SHAP

**[NGOMONG]**
"Halaman utama. Tiga kolom: kiri formulir input, tengah hasil dan SHAP, kanan visual tambahan dan status artefak. Kita kerjakan bertahap. Pertama fungsi pembantu untuk mengisi contoh dan mengatur ulang."

**[KETIK]** `app.py`
```python
def reset_inputs():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def fill_sample():
    samples = A.load_samples()
    r = samples.sample(1).iloc[0]
    s = st.session_state

    for k, (lo, hi, _) in K.UI.items():
        s[k] = float(min(max(r[k], lo), hi)) if pd.notna(r[k]) else DEFAULTS[k]
    s["hour"] = int(r["hour"]) if pd.notna(r["hour"]) else DEFAULTS["hour"]
    s["month"] = int(r["month"]) if pd.notna(r["month"]) else DEFAULTS["month"]
    s["dow_name"] = K.DAYS[int(r["dayofweek"])] if pd.notna(r["dayofweek"]) else DEFAULTS["dow_name"]
    for c in meta["cat_features"]:
        v = str(r[c])
        s[c] = v if v in meta["cat_options"][c] else DEFAULTS[c]
    s["pois"] = [f for f in meta["flag_features"] if int(r[f]) == 1]


def current_inputs():
    s = st.session_state
    row = {k: s[k] for k in K.UI}
    row["hour"] = int(s["hour"])
    row["month"] = int(s["month"])
    row["dayofweek"] = K.DAYS.index(s["dow_name"])
    for f in meta["flag_features"]:
        row[f] = 1 if f in s["pois"] else 0
    for c in meta["cat_features"]:
        row[c] = s[c]
    return row
```

**[JEDA & JELASKAN]**
- `fill_sample` mengambil satu baris acak dari `sample_inputs.csv` (data uji nyata dari Fase 1) dan mengisikannya ke formulir. Berguna untuk demo cepat dan untuk menunjukkan ke asisten bahwa model bekerja pada data nyata.
- Nilai dari contoh dipotong (`min`/`max`) ke batas slider supaya tidak error jika ada nilai ekstrem.
- `current_inputs` merakit satu baris **dengan nama kolom persis seperti saat training**: 11 numerik, 12 penanda fasilitas (1/0), 3 kategori. Preprocessor mengenali kolom lewat nama, jadi nama harus sama.
- Callback seperti `reset_inputs` dan `fill_sample` dijalankan **sebelum** widget digambar ulang, itu sebabnya boleh mengubah nilai widget.

**[KETIK]** `app.py`
```python
def input_card():
    s = st.session_state
    with st.container(border=True):
        a, b, c = st.columns([3.2, 1.7, 0.8], vertical_alignment="center")
        with a:
            head("Protokol simulasi", "Parameter Sektor")
        with b:
            st.button("⚡ Isi Contoh", on_click=fill_sample, width="stretch")
        with c:
            st.button("↻", on_click=reset_inputs, width="stretch", help="Atur ulang")

        md(f"<div class='strip'><span>Skenario: {s['weather_group']} · {int(s['hour']):02d}:00</span>"
           f"<span class='g'>{s['dow_name']}</span></div>")

        st.radio("Arsitektur neural aktif", list(K.MODEL_KEYS), key="model_key", horizontal=True)
        st.slider("Jam kejadian (0–23)", 0, 23, key="hour")

        d1, d2 = st.columns(2)
        d1.selectbox("Hari", K.DAYS, key="dow_name")
        d2.selectbox("Siklus langit", meta["cat_options"]["sunrise_sunset"], key="sunrise_sunset")

        w1, w2 = st.columns(2)
        w1.selectbox("Kondisi cuaca", meta["cat_options"]["weather_group"], key="weather_group")
        w2.selectbox("Arah angin", meta["cat_options"]["wind_dir"], key="wind_dir")

        lo, hi, step = K.UI["visibility_mi"]
        st.slider("Visibilitas (mi)", lo, hi, step=step, key="visibility_mi")

        t1, t2 = st.columns(2)
        lo, hi, step = K.UI["temperature_f"]
        t1.slider("Suhu (°F)", lo, hi, step=step, key="temperature_f")
        lo, hi, step = K.UI["precip_in"]
        t2.slider("Curah hujan (in)", lo, hi, step=step, key="precip_in")

        st.multiselect("Fasilitas jalan di sekitar lokasi", meta["flag_features"], key="pois",
                       format_func=lambda x: x.replace("_", " ").title())

        with st.expander("Lokasi & kondisi lanjutan"):
            e1, e2 = st.columns(2)
            lo, hi, step = K.UI["lat"]
            e1.slider("Lintang", lo, hi, step=step, key="lat")
            lo, hi, step = K.UI["lng"]
            e2.slider("Bujur", lo, hi, step=step, key="lng")
            f1, f2 = st.columns(2)
            lo, hi, step = K.UI["humidity"]
            f1.slider("Kelembapan (%)", lo, hi, step=step, key="humidity")
            lo, hi, step = K.UI["pressure_in"]
            f2.slider("Tekanan (in)", lo, hi, step=step, key="pressure_in")
            g1, g2 = st.columns(2)
            lo, hi, step = K.UI["wind_speed_mph"]
            g1.slider("Kecepatan angin (mph)", lo, hi, step=step, key="wind_speed_mph")
            g2.slider("Bulan", 1, 12, key="month")

        return st.button("EKSEKUSI PREDIKSI", type="primary", width="stretch")
```

**[JEDA & JELASKAN]**
- Setiap widget punya `key` yang sama dengan nama fitur. Nilainya otomatis tersimpan di `session_state` dan langsung bisa dibaca `current_inputs()`.
- Input utama (jam, hari, cuaca, visibilitas, suhu, hujan, fasilitas jalan) di depan; lokasi, kelembapan, tekanan, angin, dan bulan disimpan di expander supaya formulir tidak terlalu panjang. **Semua 26 fitur tetap dikirim ke model.**
- Ini memenuhi syarat "interaktif data-input features" di soal UAP.
- Fungsi mengembalikan status tombol **Eksekusi Prediksi** (`True` hanya pada putaran saat ditekan).

**[NGOMONG]**
"Sekarang kartu hasil di tengah: kelas prediksi, confidence, dan grafik peluang 3D."

**[KETIK]** `app.py`
```python
def result_card(res):
    pred = res["pred"]
    conf = float(res["proba"][pred])
    color = ["g", "c", "o", "r"][pred]
    with st.container(border=True):
        a, b = st.columns([4, 1.1], vertical_alignment="center")
        with a:
            head(f"Mesin prediksi · {res['key']}",
                 f"<span class='{color}'>Severity {pred + 1} — Dampak {K.SEV_NAMES[pred]}</span>",
                 sub=f"{K.SEV_DESC[pred]} Skala 1 (ringan) sampai 4 (sangat tinggi) mengukur dampak ke lalu lintas.")
        with b:
            show(C.ring(conf, C.SEV_COLORS[pred]), height=120)
        md("<p class='kick'>Proyeksi probabilitas 3D · arahkan kursor ke batang</p>")
        show(C.prob_chart(res["proba"], pred), height=400)
```

**[JEDA & JELASKAN]**
- Judul kartu berwarna sesuai kelas (hijau untuk ringan, merah untuk sangat tinggi).
- Ring menampilkan **confidence** = peluang kelas yang menang. Peluang rendah (misalnya 40%) berarti model ragu; ini informasi penting untuk pengguna, bukan sekadar label.
- Grafik 3D menampilkan keempat peluang sekaligus, bukan hanya pemenangnya.
- Teks pada subjudul menegaskan lagi bahwa Severity = dampak lalu lintas.

**[NGOMONG]**
"Berikutnya kartu SHAP lokal, bagian XAI yang diminta soal."

**[KETIK]** `app.py`
```python
def shap_card(res):
    row = res["row"]
    with st.container(border=True):
        head("Explainable AI · SHAP lokal", "Kontribusi Fitur", color="c")
        choice = st.radio("Jelaskan kelas", ["Prediksi", "Severity 1", "Severity 2", "Severity 3", "Severity 4"],
                          key="shap_k", horizontal=True, label_visibility="collapsed")
        k = res["pred"] if choice == "Prediksi" else int(choice[-1]) - 1

        ranked = sorted(res["shap"][k].items(), key=lambda kv: -abs(kv[1]))[:6]
        items = [(f"{name} = {I.fmt_value(name, row[name])}", v) for name, v in ranked]

        md("<p class='kick'><span class='r'>● Mendorong (+)</span> &nbsp; <span class='c'>● Menahan (−)</span>"
           f" &nbsp; · kelas yang dijelaskan: Severity {k + 1}</p>")
        show(C.shap_rows(items, res["base"][k], float(res["proba"][k])),
                        height=64 + 29 * len(items))
```

**[JEDA & JELASKAN]**
- Pengguna bisa memilih kelas mana yang dijelaskan: default kelas prediksi, tetapi bisa juga "mengapa **bukan** Severity 4?". Ini jawaban atas pertanyaan asisten tentang interpretasi.
- Enam fitur dengan pengaruh terbesar ditampilkan (nilai mutlak SHAP terurut).
- Label berbentuk `weather_group = Rain` menggabungkan nama fitur dan nilai yang pengguna isi, jadi penjelasannya bisa dibaca orang awam.
- Cara baca: **Base** = rata-rata prediksi model untuk kelas itu. Tiap fitur menggeser angka ke atas (merah) atau ke bawah (cyan) hingga sampai ke **Output** = peluang akhir.

**[NGOMONG]**
"Terakhir kolom kanan: kubus orbit, ringkasan teknis, dan status artefak."

**[KETIK]** `app.py`
```python
def side_cards(res):
    pred = res["pred"]
    top_name, top_v = max(res["shap"][pred].items(), key=lambda kv: abs(kv[1]))
    verb = "mendorong" if top_v > 0 else "menahan"
    top_val = I.fmt_value(top_name, res["row"][top_name])
    acc = eda.get("ordinal_acc", {}).get(K.MODEL_KEYS[res["key"]])
    acc_text = f"{acc:.1%} (±1 lvl)" if acc is not None else "—"

    with st.container(border=True):
        a, b = st.columns([2, 1])
        a.markdown("<p class='kick g'>Tactical core 3D</p>", unsafe_allow_html=True)
        b.markdown("<p class='kick g' style='text-align:right'>Live orbit</p>", unsafe_allow_html=True)
        show(C.orbit(res["proba"]), height=200)
        md(f"<div class='ttl'>{res['row']['weather_group']} · {res['row']['hour']:02d}:00</div>"
           f"<div class='sub'>Berdasarkan {res['key']}, <b>{top_name} = {top_val}</b> adalah faktor paling berpengaruh "
           f"({verb}) pada prediksi Severity {pred + 1}.</div>")
        md(f"<div style='margin-top:.7rem'>"
           f"<div class='metric-row'><span>Latensi inferensi</span><b>{res['latency']:.2f} ms</b></div>"
           f"<div class='metric-row'><span>Dimensi fitur</span><b>{len(meta['model_features'])} fitur</b></div>"
           f"<div class='metric-row'><span>Akurasi ordinal</span><b class='g'>{acc_text}</b></div></div>")
        st.button("BANDINGKAN MODEL", width="stretch",
                  on_click=lambda: st.session_state.update(nav=K.PAGES[1]))

    with st.container(border=True):
        md("<p class='kick'>Artefak fase 1</p>")
        rows = "".join(
            f"<div class='metric-row'><span>{name}</span>"
            f"<span class='pill {'ok' if ok else 'bad'}'>{'READY' if ok else 'MISSING'}</span></div>"
            for name, ok in status.items())
        md(rows)
```

**[JEDA & JELASKAN]**
- Kalimat ringkasan dihasilkan otomatis dari SHAP: fitur dengan |SHAP| terbesar untuk kelas prediksi, ditambah apakah ia mendorong atau menahan.
- Tiga angka teknis: **latensi** (berapa ms satu prediksi), **dimensi fitur** (jumlah kolom setelah one-hot), **akurasi ordinal** (dari Fase 1).
- Tombol "Bandingkan Model" memindahkan menu ke halaman 2 lewat callback.
- Daftar artefak READY/MISSING membuktikan ke asisten bahwa dashboard benar-benar memakai berkas hasil Fase 1.

**[KETIK]** `app.py`
```python
def page_predict():
    left, mid, right = st.columns([1.05, 1.5, 1.0], gap="medium")

    with left:
        run = input_card()

    row = current_inputs()
    sig = repr((sorted(row.items()), st.session_state.model_key))

    if run or "res" not in st.session_state:
        with st.spinner("Menghitung prediksi dan SHAP..."):
            res = I.run(bundle, st.session_state.model_key, pd.DataFrame([row]))
        res["row"] = row
        res["sig"] = sig
        st.session_state["res"] = res

    res = st.session_state["res"]

    with mid:
        if res["sig"] != sig:
            md("<p class='warn'>⚠ Input atau model berubah sejak prediksi terakhir. Tekan EKSEKUSI PREDIKSI untuk memperbarui.</p>")
        result_card(res)
        shap_card(res)

    with right:
        side_cards(res)
```

**[JEDA & JELASKAN]**
- Alur halaman: gambar formulir → baca nilai → **jalankan model hanya saat tombol ditekan** (atau pertama kali dibuka) → tampilkan hasil.
- Kenapa tidak otomatis tiap slider digeser? SHAP butuh beberapa detik; menjalankannya tiap geseran akan membuat dashboard terasa macet. Kompromi: peringatan oranye muncul bila input berubah tapi belum dieksekusi.
- `sig` = "sidik jari" input untuk mendeteksi perubahan itu.
- Hasil terakhir tersimpan di `session_state["res"]`, sehingga tidak hilang saat pengguna pindah halaman.

**[JELASKAN OUTPUT]**
Setelah halaman ini dijalankan (Bagian 9), tunjukkan: tekan Isi Contoh, tekan Eksekusi, lihat peluang berubah, ganti ke TabNet atau MLP Tuned dan eksekusi lagi, bandingkan SHAP-nya.

### 8.4 Halaman 2 — Perbandingan Model

**[NGOMONG]**
"Halaman ini inti dari soal 'bandingkan dua model dan jelaskan ke asisten'. Semua angka diambil langsung dari hasil evaluasi Fase 1."

**[KETIK]** `app.py`
```python
def kpi(kicker, title, value, unit, color, border=False):
    with st.container(border=True):
        md(f"<p class='kick {color}'>{kicker}</p><div class='ttl'>{title}</div>"
           f"<div class='kpi-val {color}'>{value}<small>{unit}</small></div>")


def page_compare():
    M = meta["metrics"]
    order = ["MLP", "TabNet", "MLP (tuned)", "Ensemble (MLP+TabNet)"]
    names = [n for n in order if n in M]
    ordn = eda.get("ordinal_acc", {})
    best = meta["best_model"]
    auc_best = max(names, key=lambda n: M[n]["ROC-AUC (OvR)"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Model terbaik", K.SHORT[best], f"{M[best]['F1 (macro)']:.4f}", "Macro-F1", "g")
    with c2:
        kpi("ROC-AUC tertinggi", K.SHORT[auc_best], f"{M[auc_best]['ROC-AUC (OvR)']:.4f}", "ROC-AUC", "c")
    with c3:
        kpi("MLP Tuned", meta["mlp_config"], f"{M['MLP (tuned)']['F1 (macro)']:.4f}", "Macro-F1", "o")
    with c4:
        kpi("TabNet (PyTorch)", "Sparse attention", f"{M['TabNet']['F1 (macro)']:.4f}", "Macro-F1", "")
```

**[JEDA & JELASKAN]**
- Empat kartu ringkas di atas: pemenang berdasarkan F1, pemenang berdasarkan ROC-AUC (bisa berbeda!), serta dua model utama.
- `meta["metrics"]` adalah tabel yang kita simpan di Fase 1, jadi tidak ada angka yang diketik manual. Itu penting kalau asisten bertanya "dari mana angka ini".

**[KETIK]** `app.py`
```python
    series = [("Macro-F1", C.GREEN, [M[n]["F1 (macro)"] for n in names]),
              ("ROC-AUC", C.CYAN, [M[n]["ROC-AUC (OvR)"] for n in names])]
    if ordn:
        series.append(("Ordinal ±1", C.ORANGE, [ordn.get(n, 0.0) for n in names]))
    allv = [v for _, _, vals in series for v in vals]
    vmin = max(0.0, math.floor((min(allv) - 0.05) * 10) / 10)
    vmax = min(1.0, math.ceil(max(allv) * 10) / 10)

    left, right = st.columns([1.6, 1], gap="medium")

    with left:
        with st.container(border=True):
            head("Benchmark 3D isometrik", "Performa Arsitektur Model", color="g")
            show(C.compare_chart([K.SHORT[n] for n in names], series, vmin, vmax), height=400)
            md(f"<p class='sub'>Catatan: sumbu Y dimulai dari {vmin:.1f}, bukan 0, agar selisih antar model terlihat. Baca angka dari label sumbu atau tooltip.</p>")

    with right:
        with st.container(border=True):
            head("Radar multidimensi", "Bandingkan Dua Model", color="o")
            r1, r2 = st.columns(2)
            default_b = "MLP (tuned)" if best != "MLP (tuned)" else names[0]
            a_name = r1.selectbox("Model A", names, index=names.index(best), format_func=K.SHORT.get, key="rad_a")
            b_name = r2.selectbox("Model B", names, index=names.index(default_b), format_func=K.SHORT.get, key="rad_b")

            lat_min = min(M[n]["Latensi (ms/baris)"] for n in names)
            par_min = min(M[n]["Parameter"] for n in names)

            def score(n):
                return [M[n]["F1 (macro)"], M[n]["ROC-AUC (OvR)"], ordn.get(n, M[n]["Accuracy"]),
                        lat_min / M[n]["Latensi (ms/baris)"], par_min / M[n]["Parameter"]]

            axes = ["Macro-F1", "ROC-AUC", "Ordinal ±1", "Kecepatan", "Ringan"]
            show(C.radar(axes, [(K.SHORT[a_name], score(a_name), C.GREEN),
                                           (K.SHORT[b_name], score(b_name), C.CYAN)]), height=370)
            md("<p class='sub'>Kecepatan = latensi terkecil ÷ latensi model. Ringan = parameter terkecil ÷ parameter model. Skor 1 = terbaik di antara model yang dibandingkan.</p>")
```

**[JEDA & JELASKAN]**
- Grafik batang 3D: tiga metrik × empat model. Pengguna bisa mengarahkan kursor untuk angka empat desimal.
- Catatan sumbu Y ditulis eksplisit, karena memotong sumbu tanpa memberi tahu dapat menyesatkan. Sikap jujur seperti ini nilai plus saat ditanya asisten.
- Radar: pengguna **memilih dua model sendiri**. Dua sumbu pertama dan ketiga adalah kualitas prediksi; dua sumbu terakhir adalah sisi praktis (cepat dan ringan). Jadi radar menunjukkan *trade-off*, bukan sekadar siapa paling akurat.

**[KETIK]** `app.py`
```python
    with st.container(border=True):
        head("Evaluasi data uji seimbang", "Matriks Metrik Lengkap", color="c")
        headers = ["Model", "Accuracy", "Macro-F1", "Weighted-F1", "ROC-AUC", "Ordinal ±1",
                   "Latensi", "Parameter", "Waktu latih"]
        rows = []
        for n in names:
            m = M[n]
            rows.append([K.SHORT[n], f"{m['Accuracy']:.4f}", f"{m['F1 (macro)']:.4f}", f"{m['F1 (weighted)']:.4f}",
                         f"{m['ROC-AUC (OvR)']:.4f}",
                         f"{ordn[n]:.1%}" if n in ordn else "—",
                         f"{m['Latensi (ms/baris)']:.2f} ms", f"{int(m['Parameter']):,}",
                         f"{m['Waktu latih (dtk)']:.0f} dtk"])
        md(C.html_table(headers, rows, best=names.index(best)))

    left, right = st.columns([1, 1], gap="medium")

    with left:
        with st.container(border=True):
            head("Analisis kesalahan", "Confusion Matrix", color="r")
            conf_all = eda.get("confusion", {})
            if conf_all:
                pick_name = st.selectbox("Model", names, index=names.index(best), format_func=K.SHORT.get, key="cm_model")
                show(C.heat_table(conf_all[pick_name], ["1", "2", "3", "4"]), height=230)
                md("<p class='sub'>Tiap baris dinormalisasi: angka = proporsi kejadian kelas aktual yang diprediksi ke kelas kolom. Diagonal (garis hijau) = benar.</p>")
            else:
                st.info("Jalankan sel tambahan Bagian 1 di Colab agar confusion matrix tersedia.")

    with right:
        with st.container(border=True):
            head("Analisis otomatis", "Cara Menjelaskan Hasil", color="g")
            ranked = sorted(names, key=lambda n: -M[n]["F1 (macro)"])
            gap = M[ranked[0]]["F1 (macro)"] - M[ranked[1]]["F1 (macro)"]
            lines = [f"Model terbaik berdasarkan Macro-F1 adalah <b>{K.SHORT[ranked[0]]}</b> "
                     f"({M[ranked[0]]['F1 (macro)']:.4f}), unggul {gap:.4f} dari {K.SHORT[ranked[1]]}."]
            if conf_all:
                diag = [conf_all[best][i][i] for i in range(4)]
                lines.append(f"Kelas paling sulit: <b>Severity {int(np.argmin(diag)) + 1}</b> (recall {min(diag):.2f}); "
                             f"paling mudah: <b>Severity {int(np.argmax(diag)) + 1}</b> (recall {max(diag):.2f}).")
            if best in ordn:
                lines.append(f"{ordn[best]:.1%} prediksi benar atau hanya meleset satu tingkat severity.")
            lines.append(f"Biaya ensemble: parameter {int(M['Ensemble (MLP+TabNet)']['Parameter']):,} "
                         f"dan latensi {M['Ensemble (MLP+TabNet)']['Latensi (ms/baris)']:.2f} ms per baris.")
            md("<ul class='sub'>" + "".join(f"<li>{x}</li>" for x in lines) + "</ul>")

    tuning = A.load_tuning()
    if tuning is not None:
        with st.expander("Hasil hyperparameter tuning MLP (data validasi)"):
            st.dataframe(tuning, width="stretch", hide_index=True)

    figs = sorted((ROOT / "artifacts" / "figures").glob("*.png"))
    if figs:
        with st.expander("Galeri grafik dari notebook (untuk README)"):
            cols = st.columns(2)
            for i, p in enumerate(figs):
                cols[i % 2].image(str(p), caption=p.stem, width="stretch")
```

**[JEDA & JELASKAN]**
- Tabel lengkap: baris model terbaik berwarna hijau. Kolom latensi, parameter, dan waktu latih menunjukkan harga tiap model.
- **Confusion matrix** interaktif: pilih model, lihat di kelas mana ia sering salah. Asisten hampir pasti bertanya "kelas mana yang paling sulit dan kenapa".
- **Analisis otomatis**: kalimat kesimpulan dibangun dari angka sungguhan (pemenang, selisih, kelas tersulit, persentase meleset satu tingkat), jadi narasinya otomatis ikut berubah kalau model dilatih ulang.
- Dua expander di bawah: tabel tuning dan galeri PNG dari notebook, bukti proses eksperimen.

### 8.5 Halaman 3 — EDA & Dataset

**[KETIK]** `app.py`
```python
def page_eda():
    co = eda.get("counts_original", {})
    cb = eda.get("counts_balanced", {})
    total = meta["total_rows_original"]
    share2 = (co.get("2", 0) / total) if co and total else None

    c1, c2, c3 = st.columns(3)
    with c1:
        sub = f"Distribusi awal sangat timpang: Severity 2 ≈ {share2:.1%}." if share2 else "Dataset US Accidents (Moosavi et al.)."
        with st.container(border=True):
            md(f"<p class='kick'>Populasi asli US Accidents</p><div class='kpi-val'>{total:,}<small>baris</small></div><div class='sub'>{sub}</div>")
    with c2:
        with st.container(border=True):
            md(f"<p class='kick g'>Sampel latih seimbang</p><div class='kpi-val g'>{meta['n_rows_used']:,}<small>baris</small></div>"
               f"<div class='sub'>Maksimal {meta['cap_per_class']:,} baris per kelas Severity 1–4.</div>")
    with c3:
        with st.container(border=True):
            md(f"<p class='kick c'>Kebersihan anti-kebocoran</p><div class='kpi-val c'>{len(meta['model_features'])}<small>fitur</small></div>"
               f"<div class='sub'>Hasil encoding {len(meta['raw_features'])} fitur mentah tanpa kolom pasca-kejadian.</div>")

    left, right = st.columns([1.5, 1], gap="medium")

    with left:
        with st.container(border=True):
            head("Tren temporal", "Proporsi Severity per Jam", color="g")
            hs = eda.get("hour_share")
            if hs:
                series = [(f"S{s}", hs[s], C.SEV_COLORS[int(s) - 1]) for s in sorted(hs)]
                show(C.line_chart(series), height=330)
            else:
                st.info("Data tren belum ada. Jalankan sel tambahan Bagian 1 di Colab.")

    with right:
        with st.container(border=True):
            head("Jumlah data per kelas", "Asli vs Seimbang", color="o")
            if co:
                md("<p class='kick'>Dataset asli</p>")
                show(C.hbar_chart([(f"Severity {k}", co[k]) for k in sorted(co)]), height=140)
            if cb:
                md("<p class='kick'>Sampel seimbang</p>")
                show(C.hbar_chart([(f"Severity {k}", cb[k]) for k in sorted(cb)]), height=140)
```

**[JEDA & JELASKAN]**
- Kartu pertama menunjukkan skala dataset asli (jutaan baris) dibanding sampel yang dipakai. Ini jawaban atas "kenapa tidak pakai semua data".
- Grafik garis: pola Severity menurut jam. Karena sampelnya seimbang, grafik menunjukkan jam mana yang **relatif** lebih sering berasosiasi dengan kelas tertentu.
- Dua batang horizontal: sebelum dan sesudah penyeimbangan, bukti nyata masalah ketimpangan yang kita atasi.

**[KETIK]** `app.py`
```python
    leak = [
        ("Distance(mi)", "diukur setelah kejadian"),
        ("End_Time", "waktu selesai, belum diketahui saat prediksi"),
        ("End_Lat / End_Lng", "lokasi akhir dampak"),
        ("Description", "teks bebas pasca-kejadian"),
        ("ID / Source", "identitas, bukan sebab"),
        ("Wind_Chill, Turning_Loop", "redundan dan konstan"),
    ]

    def group_of(f):
        if f in ("hour", "dayofweek", "month") or f.startswith("sunrise_sunset"):
            return "Temporal & siklus"
        if f in meta["flag_features"]:
            return "Fasilitas jalan (POI)"
        if f in ("lat", "lng", "wind_speed_mph") or f.startswith("wind_dir"):
            return "Spasial & angin"
        return "Cuaca & visibilitas"

    counts = {}
    for f in meta["model_features"]:
        counts[group_of(f)] = counts.get(group_of(f), 0) + 1

    left, right = st.columns(2, gap="medium")

    with left:
        with st.container(border=True):
            head("Audit anti-kebocoran", "Kolom Dihapus Sebelum Pelatihan", color="r")
            chips = "".join(
                f"<div class='chip' title='{why}'><span>{name}</span><span class='pill bad'>DROPPED</span></div>"
                for name, why in leak)
            md(f"<div class='chip-grid'>{chips}</div>")
            md("<p class='sub' style='margin-top:.6rem'>Fitur yang baru diketahui setelah kecelakaan terjadi akan membuat model \"mengintip jawaban\" (data leakage). Arahkan kursor ke kolom untuk alasannya.</p>")

    with right:
        with st.container(border=True):
            head("Rekayasa fitur", f"Kelompok {len(meta['model_features'])} Fitur Aktif", color="g")
            colors = ["g", "c", "o", ""]
            chips = "".join(
                f"<div class='chip'><span>{name}</span><span class='{colors[i % 4]}'>{n} fitur</span></div>"
                for i, (name, n) in enumerate(sorted(counts.items(), key=lambda kv: -kv[1])))
            md(f"<div class='chip-grid'>{chips}</div>")

    with st.container(border=True):
        head("Sumber data", "Dataset & Sitasi", color="c")
        md(f"<div class='sub'>{meta['dataset']}<br>Sobhan Moosavi, Mohammad Hossein Samavatian, Srinivasan Parthasarathy, Rajiv Ramnath. "
           "<i>A Countrywide Traffic Accident Dataset</i>, 2019. Dataset dibagikan melalui Kaggle.</div>")
```

**[JEDA & JELASKAN]**
- **Audit anti-kebocoran** = daftar kolom yang dibuang beserta alasannya. Menunjukkan bahwa kita sadar masalah *data leakage* adalah poin nilai di "Selected Datasets and Problems".
- Kelompok fitur dihitung otomatis dari `model_features` (bukan diketik manual): temporal, cuaca, fasilitas jalan, spasial. Jumlahnya selalu cocok dengan dimensi model.
- Sitasi dataset ditaruh di dashboard dan README, sesuai syarat "informasi sumber dataset" di soal.

### 8.6 Halaman 4 — Q&A Asisten

**[KETIK]** `app.py`
```python
def page_qa():
    M = meta["metrics"]
    best = meta["best_model"]
    f1 = M[best]["F1 (macro)"]

    head("Persiapan presentasi", "Q&A Asisten", color="g",
         sub="Ringkasan jawaban untuk pertanyaan yang paling mungkin muncul. Angka diambil dari hasil evaluasi di notebook.")

    qa = [
        ("Apa masalah yang diselesaikan?",
         "Klasifikasi multikelas: memprediksi Severity 1–4 kecelakaan dari kondisi saat kejadian (lokasi, waktu, cuaca, fasilitas jalan). "
         "Severity mengukur dampak ke lalu lintas (panjang gangguan), bukan tingkat cedera korban."),
        ("Kenapa MLP dan TabNet?",
         "MLP adalah baseline deep learning untuk tabular. TabNet adalah deep learning khusus tabular berbasis attention yang memilih fitur "
         "di tiap langkah. Keduanya diberi input identik agar perbandingan adil."),
        ("Model mana yang terbaik?",
         f"Berdasarkan Macro-F1, <b>{K.SHORT[best]}</b> ({f1:.4f}). Macro-F1 dipilih karena memberi bobot sama ke tiap kelas."),
        ("Kenapa data di-undersample seimbang?",
         f"Dataset asli ±{meta['total_rows_original']:,} baris sangat timpang. Tanpa penyeimbangan, model cukup menebak kelas mayoritas. "
         f"Kita ambil maksimal {meta['cap_per_class']:,} baris per kelas. Konsekuensi: peluang model tidak mencerminkan frekuensi dunia nyata."),
        ("Apa itu data leakage dan apa yang dibuang?",
         "Fitur yang baru diketahui setelah kejadian: Distance(mi), End_Time, End_Lat/End_Lng, Description. Dibuang agar model tidak mengintip jawaban."),
        ("Apa arti nilai SHAP di dashboard?",
         "Kontribusi tiap fitur terhadap peluang satu kelas. Merah mendorong peluang naik, cyan menahan. Nilai dari beberapa kolom one-hot "
         "dijumlahkan kembali menjadi satu fitur asli agar mudah dibaca."),
        ("Apa bedanya SHAP dan feature importance TabNet?",
         "Mask TabNet menunjukkan fitur yang dipilih model saat memproses. SHAP mengukur dampak fitur pada keluaran dan menunjukkan arah pengaruh. "
         "Di notebook keduanya dibandingkan."),
        ("Kenapa akurasinya tidak sangat tinggi?",
         "Dampak lalu lintas dipengaruhi banyak hal yang tidak ada di data: jumlah kendaraan, respons petugas, durasi penanganan. "
         "Fitur kita hanya kondisi saat kejadian. Karena itu akurasi ordinal ±1 juga dilaporkan."),
        ("Apa yang dilakukan untuk meningkatkan akurasi?",
         "Preprocessing (pengelompokan cuaca, fitur waktu, imputasi median, scaling, one-hot), tuning MLP dengan tiga konfigurasi yang dinilai di validasi, "
         "dan ensemble soft voting MLP + TabNet."),
        ("Apa keterbatasan proyek ini?",
         "Grid tuning kecil; sampel 200 ribu dari jutaan baris; SHAP memakai sampel dan latar belakang terbatas (perkiraan); data hanya wilayah AS; "
         "belum ada validasi silang atau uji lintas periode waktu; prediksi ini alat bantu, bukan pengganti keputusan petugas."),
    ]

    for q, a in qa:
        with st.expander(q):
            md(f"<div class='sub'>{a}</div>")

    with st.container(border=True):
        head("Checklist UAP", "Kriteria dan Letak Buktinya", color="c")
        rows = [
            ["Dataset ≥ 50.000 baris, ≥ 12 kolom", f"{meta['n_rows_used']:,} baris · {len(meta['raw_features'])} fitur", "EDA & Dataset"],
            ["Minimal dua model deep learning", "MLP (Keras) dan TabNet (PyTorch)", "Perbandingan Model"],
            ["Perbandingan dengan metrik relevan", "Accuracy, F1, ROC-AUC, ordinal, latensi", "Perbandingan Model"],
            ["XAI (SHAP)", "SHAP lokal per input, pilih kelas", "Prediksi & SHAP"],
            ["Input interaktif", "Slider, dropdown, multi-pilih, isi contoh", "Prediksi & SHAP"],
            ["Peningkatan akurasi", "Tuning MLP dan ensemble", "Perbandingan Model"],
            ["Antarmuka responsif", "Kolom adaptif, grafik SVG fleksibel", "Seluruh halaman"],
            ["Sumber dataset dikutip", "Kaggle · Moosavi et al.", "EDA & Dataset"],
        ]
        md(C.html_table(["Kriteria", "Bukti", "Halaman"], rows))
```

**[JEDA & JELASKAN]**
- Halaman ini bukan hiasan: ia latihan menjawab, dan angka di jawabannya otomatis mengikuti `meta.json`.
- Tabel checklist memetakan tiap kriteria soal ke halaman tempat buktinya bisa ditunjukkan. Saat demo ke asisten, tinggal buka halaman yang sesuai.
- **Penting:** jawablah dengan kata-katamu sendiri. Jangan membaca layar. Halaman ini sebagai catatan, bukan naskah.

### 8.7 Penutup: router halaman

**[KETIK]** `app.py`
```python
navbar()

PAGE_FUNCS = {
    K.PAGES[0]: page_predict,
    K.PAGES[1]: page_compare,
    K.PAGES[2]: page_eda,
    K.PAGES[3]: page_qa,
}

PAGE_FUNCS[st.session_state.nav]()
```

**[JEDA & JELASKAN]**
- Router sederhana: menu atas menentukan fungsi halaman yang dijalankan.
- Seluruh `app.py` rapi karena dibagi per fungsi: setiap kartu satu fungsi, mudah dijelaskan dan mudah diperbaiki.

---

## BAGIAN 9 — MENJALANKAN, MENGUJI, DAN DEPLOY

**[NGOMONG]**
"Waktunya menjalankan. Pastikan folder `artifacts/` sudah berisi isi `artifacts_uap.zip`."

**[KETIK]** `(terminal)`
```text
streamlit run app.py
```

**[JELASKAN OUTPUT]**
Browser terbuka di `http://localhost:8501`. Muatan pertama sedikit lama karena TensorFlow dan PyTorch dimuat. Setelah itu cepat berkat cache.

**Checklist uji sebelum deploy (jalankan satu per satu):**
1. Halaman Prediksi: klik **Isi Contoh** lalu **Eksekusi Prediksi**, hasil dan SHAP muncul.
2. Ganti model ke **TabNet** dan **MLP Tuned**, eksekusi lagi, hasil berbeda.
3. Geser slider tanpa eksekusi, peringatan oranye muncul.
4. Pindah ke Perbandingan Model dan kembali, isian formulir masih ada.
5. Perbandingan Model: pilih Model A dan B di radar, pilih model di confusion matrix.
6. EDA & Dataset dan Q&A Asisten terbuka tanpa error.
7. Perkecil jendela browser (lebar ±400 px): kolom menumpuk dan grafik masih terbaca.

**[JEDA & JELASKAN]**
Jika ada error `Could not deserialize` atau `InconsistentVersionWarning`: versi library di `requirements.txt` berbeda dari Colab. Samakan versi persis dari output Bagian 1 lalu `pip install -r requirements.txt` lagi.

### 9.1 README.md

**[KETIK]** `README.md`
```markdown
# Prediksi Tingkat Keparahan Dampak Kecelakaan Lalu Lintas dengan MLP dan TabNet (SHAP)

Aplikasi web untuk memprediksi **Severity (1–4) dampak kecelakaan terhadap lalu lintas** memakai dua model deep learning (MLP dan TabNet), perbandingan metrik, ensemble, dan penjelasan SHAP.

**Live Demo:** (isi tautan Streamlit Community Cloud)

## Project Description
Latar belakang: (isi 2–3 kalimat tentang pentingnya estimasi dampak kecelakaan bagi manajemen lalu lintas.)
Tujuan: membangun model klasifikasi Severity, membandingkan MLP dan TabNet, dan menjelaskan prediksi dengan SHAP dalam dashboard interaktif.
Catatan: Severity mengukur dampak pada lalu lintas, bukan tingkat cedera korban.

## Dataset
US Accidents (Moosavi et al.) — https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
Dataset asli ±7,7 juta baris. Dipakai sampel seimbang 50.000 baris per kelas (±200.000 baris), 26 fitur mentah. Kolom pasca-kejadian (Distance, End_Time, End_Lat/Lng) dibuang untuk mencegah data leakage.

## Installation Steps
1. Clone repositori dan masuk ke foldernya.
2. Buat virtual environment: `python -m venv .venv` lalu aktifkan.
3. Instal dependensi: `pip install -r requirements.txt`
4. Jalankan: `streamlit run app.py`

## Model Description
- **MLP (Keras):** Dense–BatchNorm–Dropout, softmax 4 kelas, EarlyStopping. (isi konfigurasi terpilih)
- **TabNet (PyTorch):** n_d=32, n_a=32, n_steps=5, mask entmax.
- **Peningkatan akurasi:** tuning MLP (3 konfigurasi, dinilai di validasi) dan ensemble soft voting.
- **XAI:** SHAP KernelExplainer (lokal di dashboard, global di notebook).

## Results and Analysis
(Tempel tabel dari artifacts/metrics_table.csv dan gambar dari artifacts/figures: perbandingan model, confusion matrix, SHAP global. Tulis analisis 1–2 paragraf: model terbaik, kelas tersulit, trade-off kecepatan.)

## Struktur Proyek
`app.py` (UI), `core/` (artefak, inferensi, grafik), `assets/style.css`, `artifacts/` (hasil Fase 1), `notebook/` (notebook Fase 1).

## Keterbatasan
Grid tuning kecil, sampel dari data besar, SHAP berbasis sampling, data hanya wilayah AS.
```

**[JEDA & JELASKAN]**
Empat bagian wajib README dari soal sudah ada kerangkanya: Project Description, Installation Steps, Model Description, Results and Analysis, ditambah Live Demo Link. Isi bagian bertanda kurung dengan hasil dan kata-katamu sendiri. Buat folder `notebook/` dan simpan notebook Fase 1 beserta outputnya di sana.

### 9.2 Push ke GitHub

**[KETIK]** `(terminal)`
```text
git init
git add .
git commit -m "UAP: dashboard prediksi severity kecelakaan (MLP, TabNet, SHAP)"
git branch -M main
git remote add origin https://github.com/USERNAME/uap-accident-severity.git
git push -u origin main
```

**[JEDA & JELASKAN]**
- Buat repositori kosong di github.com lebih dulu, lalu ganti `USERNAME`.
- Pastikan ukuran file di `artifacts/` di bawah 100 MB per berkas (batas GitHub). Model kita kecil, tidak masalah.

### 9.3 Deploy ke Streamlit Community Cloud

**[KETIK]** `requirements.txt (versi untuk deploy)`
```text
--extra-index-url https://download.pytorch.org/whl/cpu
streamlit==1.69.0
tensorflow-cpu
torch
pytorch-tabnet
shap
scikit-learn
pandas
numpy
joblib
```

**[JEDA & JELASKAN]**
- Baris `--extra-index-url` membuat pip mengambil PyTorch versi **CPU**, jauh lebih kecil daripada versi GPU, sehingga muat di server gratis.
- Tetap pakai versi persis dari Colab untuk TensorFlow, scikit-learn, dan lainnya.

**Langkah:**
1. Buka share.streamlit.io, login dengan GitHub, klik **Create app**.
2. Pilih repositori, branch `main`, berkas utama `app.py`.
3. Di **Advanced settings** pilih Python **3.11** atau **3.12**.
4. Klik **Deploy**, tunggu instalasi. Salin URL ke README dan ke spreadsheet UAP.

**Peringatan jujur:** TensorFlow + PyTorch + SHAP cukup berat untuk batas memori layanan gratis. Jika aplikasi crash saat memuat ("resource limits"), pilihan cadangan: (a) deploy di Hugging Face Spaces (Streamlit/Docker, memori lebih lega), atau (b) kurangi beban dengan hanya memuat model saat dibutuhkan. Siapkan cadangan ini sebelum hari demo, dan tetap bisa mendemokan lewat `localhost` bila perlu.

---

## BAGIAN 10 — PENUTUP & TIPS DEMO KE ASISTEN

**[NGOMONG]**
"Selesai. Kita punya notebook dengan dua model yang dibandingkan, dan dashboard web yang menjalankan model itu, memvisualisasikan peluangnya, dan menjelaskan tiap prediksi dengan SHAP."

**Alur demo yang disarankan (±5 menit):**
1. Buka halaman Prediksi: jelaskan masalah dan arti Severity (dampak lalu lintas).
2. Isi Contoh → Eksekusi: tunjukkan peluang 4 kelas dan confidence.
3. Buka kartu SHAP: jelaskan 2–3 fitur teratas dan arah pengaruhnya.
4. Ganti model ke TabNet, bandingkan.
5. Halaman Perbandingan Model: tunjukkan model terbaik, trade-off kecepatan, dan confusion matrix.
6. Halaman EDA: jelaskan ketimpangan data, undersampling, dan audit kebocoran.
7. Tunjukkan repositori GitHub dan README.

**Pengingat penting:**
- Jawab dengan pemahamanmu sendiri. Poin "menjawab pertanyaan asisten" bobotnya 20.
- Angka yang kamu sebut harus sama dengan yang tampil di layar.
- Kesamaan kode dengan mahasiswa lain berisiko nilai maksimal D: ubah gaya penamaan, tema, dan konfigurasi sesuai pilihanmu sendiri.
- Skrip ini sudah diuji menjalankan seluruh kode pada artefak percobaan. Kalau ada error di mesinmu, biasanya penyebabnya versi library atau nama file artefak.
