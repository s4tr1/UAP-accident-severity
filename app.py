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


def navbar():
    with st.container(border=True):
        c1, c2, c3 = st.columns([2.4, 5, 2.2], vertical_alignment="center")
        with c1:
            md("<div class='brand'><i></i><span>SEVERITY&nbsp;AI <small>UAP&nbsp;//&nbsp;FASE&nbsp;2</small></span></div>")
        with c2:
            st.radio("Navigasi", K.PAGES, key="nav", horizontal=True, label_visibility="collapsed")
        with c3:
            md(f"<div style='text-align:right'><span class='badge'>{st.session_state.model_key}</span></div>")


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


navbar()

PAGE_FUNCS = {
    K.PAGES[0]: page_predict,
    K.PAGES[1]: page_compare,
    K.PAGES[2]: page_eda,
    K.PAGES[3]: page_qa,
}

PAGE_FUNCS[st.session_state.nav]()
