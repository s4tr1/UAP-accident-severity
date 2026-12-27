import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ART = Path(__file__).resolve().parent.parent / "artifacts"

REQUIRED = ["preprocessor.pkl", "mlp_model.keras", "tabnet_model.zip",
            "shap_background.npy", "meta.json", "eda.json"]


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
