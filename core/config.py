PAGES = ["Prediksi & SHAP", "Perbandingan Model", "EDA & Dataset", "Ringkasan Proyek"]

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
    "temperature_f": "\u00b0F",
    "visibility_mi": "mi",
    "precip_in": "in",
    "humidity": "%",
    "pressure_in": "in",
    "wind_speed_mph": "mph",
}

PREFERRED = {"weather_group": "Rain", "wind_dir": "W", "sunrise_sunset": "Day"}
