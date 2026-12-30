"""
C. Pipeline Online: Menggunakan Model (Aplikasi Streamlit)
Cara menjalankan:
    streamlit run Online--UAS.py
"""

import hashlib
import json
import re
import time
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from Preprocessing import bersihkan_teks

MODELS_ROOT = Path("models")
LOG_PATH = Path("log") / "log_demo.csv"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

@st.cache_resource
def validasi_input(teks: str, vectorizer) -> str | None:
    if not teks or not teks.strip():
        return "Input kosong atau hanya berisi spasi."
    if len(teks.strip()) > 300:
        return "Input melebihi batas 300 karakter."
    if not re.search(r"[a-zA-Z]", teks):
        return "Input harus mengandung huruf."
    bersih = bersihkan_teks(teks)
    if len(bersih.split()) < 3:
        return "Input minimal terdiri dari 3 kata."
    vec = vectorizer.transform([bersih])
    if vec.nnz < 2:
        return "Kurang dari 2 kata yang dikenal oleh kosakata model."
    return None

def load_artifacts(version: str):
    ver_dir = MODELS_ROOT / version
    model = joblib.load(ver_dir / "model.joblib")
    vectorizer = joblib.load(ver_dir / "tfidf.joblib")
    with open(ver_dir / "label_map.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)
    with open(ver_dir / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    return model, vectorizer, label_map["id2label"], config


def mask_pii(teks: str) -> str:
    """Menyamarkan email dan nomor panjang (telepon/NIK) sebelum ditulis ke log."""
    teks = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[EMAIL]", teks)
    return re.sub(r"(?<!\d)\d{10,16}(?!\d)", "[NOMOR]", teks)


def append_log(record: dict):
    df_row = pd.DataFrame([record])
    header = not LOG_PATH.exists()
    df_row.to_csv(LOG_PATH, mode="a", header=header, index=False)


st.set_page_config(page_title="Sentimen Berita Saham CNBC", layout="centered")
st.title("Analisis Sentimen Judul Berita Saham CNBC Indonesia")

if not MODELS_ROOT.exists():
    st.error("Folder 'models/' belum tersedia. Jalankan Offline--UAS.py terlebih dahulu.")
    st.stop()

versions = sorted([p.name for p in MODELS_ROOT.iterdir() if (p / "model.joblib").exists()])
if not versions:
    st.error("Belum ada model terlatih di dalam 'models/'. Jalankan Offline--UAS.py terlebih dahulu.")
    st.stop()

selected_version = st.selectbox("Pilih versi model", versions, index=len(versions) - 1)
model, vectorizer, id2label, config = load_artifacts(selected_version)

st.caption(
    f"Versi: {config.get('version')} | Model: {config.get('model_name')} | "
    f"Seed: {config.get('seed')} | Test macro-F1: {config.get('test_macro_f1', 0):.4f}"
)

teks_input = st.text_area(
    "Masukkan judul berita saham",
    placeholder="Contoh: Laba Bersih MDIY Meroket Hingga 205,6% di 2024",
)

if "last_pred" not in st.session_state:
    st.session_state.last_pred = None

if st.button("Prediksi Sentimen"):
    if not teks_input or not teks_input.strip():
        st.warning("Input kosong atau hanya berisi spasi. Silakan masukkan judul berita.")
    else:
        teks_bersih = bersihkan_teks(teks_input)
        if not teks_bersih:
            st.warning("Input tidak mengandung karakter huruf/angka yang valid.")
        else:
            t0 = time.perf_counter()
            X_vec = vectorizer.transform([teks_bersih])  # transform saja, BUKAN fit ulang
            pred_id = int(model.predict(X_vec)[0])
            pred_label = id2label[str(pred_id)]
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)

            # Log tanpa identitas pengguna: hash teks + teks yang sudah disamarkan
            text_hash = hashlib.sha256(teks_input.strip().encode("utf-8")).hexdigest()[:12]
            st.session_state.last_pred = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "model_version": selected_version,
                "text_hash": text_hash,
                "teks_bersih": mask_pii(teks_bersih),
                "pred_label": pred_label,
                "latency_ms": latency_ms,
            }
            st.success(f"Prediksi Sentimen: **{pred_label.upper()}** (Waktu respons: {latency_ms} ms)")
            with st.expander("Lihat hasil preprocessing"):
                st.code(teks_bersih)

if st.session_state.last_pred:
    st.divider()
    st.subheader("Umpan Balik & Koreksi Pengguna (Anonim)")
    koreksi = st.selectbox(
        "Jika prediksi kurang tepat, pilih label yang seharusnya:",
        ["", "negatif", "netral", "positif"],
    )
    catatan = st.text_input("Catatan singkat (opsional)")
    if st.button("Simpan Umpan Balik ke Log"):
        record = {
            **st.session_state.last_pred,
            "koreksi_label": koreksi,
            "catatan": mask_pii(catatan),
            "status_perbaikan": "pending_retrain" if koreksi else "ok",
        }
        append_log(record)
        st.info(f"Log anonim tersimpan ke {LOG_PATH}.")