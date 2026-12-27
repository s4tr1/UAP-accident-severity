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
