"""
B. Pipeline Offline: Membangun Model (Kelanjutan Preprocessing--UAS.py)
Mata Kuliah : Pemrosesan Bahasa Alami (MKP04) - Project UAS Individu

Input  : dataset/data_bersih.csv (kolom teks_bersih, sentimen, split)
Output : models/v1/, laporan_data.json, hasil_evaluasi.csv,
         confusion_matrix_test.csv, analisis_kesalahan_test.csv
"""

import json
import platform
import random
import re
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.svm import LinearSVC

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

SIAP_MODEL_PATH = Path("dataset") / "data_bersih.csv"
MODEL_DIR = Path("models") / "v1"
PREPROCESS_SCRIPT = Path("Preprocessing.py")

# Menjaga angka, desimal, dan persen ("5", "2,5", "10%") tetap menjadi token
TOKEN_PATTERN = r"(?u)\d+(?:[.,]\d+)*%?|\w+"
NEAR_DUP_THRESHOLD = 0.90

PII_PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "telepon": r"(?<!\d)(?:\+?62|0)8\d{7,11}(?!\d)",
    "nik_16_digit": r"(?<!\d)\d{16}(?!\d)",
    "mention": r"(?<![\w.])@\w+",
    "url": r"https?://\S+",
}


def mask_pii(text):
    if not isinstance(text, str):
        return text
    for name, pattern in PII_PATTERNS.items():
        text = re.sub(pattern, f"[{name.upper()}]", text)
    return text


def distribusi(df):
    tabel = pd.crosstab(df["split"], df["sentimen"])
    return {s: {k: int(v) for k, v in row.items()} for s, row in tabel.iterrows()}


def load_and_audit():
    if not SIAP_MODEL_PATH.exists():
        raise FileNotFoundError(f"Tidak menemukan {SIAP_MODEL_PATH}. Jalankan preprocessing dulu.")
    df = pd.read_csv(SIAP_MODEL_PATH)

    required = ["teks_bersih", "sentimen", "split"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom tidak tersedia: {missing_cols}")

    report = {"jumlah_awal": len(df)}
    report["data_kosong"] = {c: int(df[c].isna().sum()) for c in required}
    report["privasi_baris_terindikasi"] = {
        name: int(
            df.select_dtypes(include=["object", "string"])
            .apply(lambda col: col.astype(str).str.contains(pattern, regex=True))
            .any(axis=1)
            .sum()
        )
        for name, pattern in PII_PATTERNS.items()
    }

    df = df.dropna(subset=required).copy()
    df["split"] = df["split"].str.strip().str.lower()
    df = df[df["teks_bersih"].str.strip() != ""]
    unknown = set(df["split"]) - {"train", "val", "test"}
    if unknown:
        raise ValueError(f"Nilai split tidak dikenal: {unknown}")

    key = df["teks_bersih"].str.lower().str.split().str.join(" ")

    n_label = df.groupby(key)["sentimen"].transform("nunique")
    report["baris_label_konflik_dibuang"] = int((n_label > 1).sum())
    df, key = df[n_label == 1], key[n_label == 1]

    order = df["split"].map({"test": 0, "val": 1, "train": 2}).sort_values(kind="stable").index
    keep = ~key.loc[order].duplicated()
    report["duplikat_persis_dibuang"] = int((~keep).sum())
    df = df.loc[keep[keep].index].sort_index()

    hasher = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), alternate_sign=False)
    X = hasher.transform(df["teks_bersih"])
    split = df["split"].to_numpy()
    drop = np.zeros(len(df), dtype=bool)
    for source, protected in [("val", ["test"]), ("train", ["val", "test"])]:
        src = np.where(split == source)[0]
        ref = np.where(np.isin(split, protected) & ~drop)[0]
        if len(ref) == 0:
            continue
        for start in range(0, len(src), 1000):
            idx = src[start:start + 1000]
            sim = (X[idx] @ X[ref].T).max(axis=1).toarray().ravel()
            drop[idx[sim >= NEAR_DUP_THRESHOLD]] = True
    report["duplikat_mirip_lintas_split_dibuang"] = int(drop.sum())
    df = df[~drop].reset_index(drop=True)

    report["jumlah_akhir"] = len(df)
    report["distribusi_label_per_split"] = distribusi(df)
    return df, report


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df, report = load_and_audit()
    print("=== AUDIT DATA ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    train_df, val_df, test_df = (df[df["split"] == s].copy() for s in ("train", "val", "test"))
    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError("Salah satu split kosong.")

    labels = sorted(train_df["sentimen"].unique().tolist())
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for lbl, i in label2id.items()}
    unseen = (set(val_df["sentimen"]) | set(test_df["sentimen"])) - set(labels)
    if unseen:
        raise ValueError(f"Label tidak ada di train: {unseen}")
    y_train, y_val, y_test = (
        d["sentimen"].map(label2id).to_numpy() for d in (train_df, val_df, test_df)
    )

    families = {
        "logreg_baseline": lambda C, cw: LogisticRegression(
            C=C, class_weight=cw, max_iter=2000, random_state=SEED),
        "linearsvc_pembanding": lambda C, cw: LinearSVC(
            C=C, class_weight=cw, max_iter=5000, random_state=SEED),
    }

    # Pilih konfigurasi HANYA dengan validation
    results, best = [], {}
    for ngram in [(1, 1), (1, 2)]:
        tfidf = TfidfVectorizer(max_features=5000, ngram_range=ngram, token_pattern=TOKEN_PATTERN)
        X_train = tfidf.fit_transform(train_df["teks_bersih"])
        X_val = tfidf.transform(val_df["teks_bersih"])
        for name, make in families.items():
            for C in [0.1, 1.0, 10.0]:
                for cw in [None, "balanced"]:
                    t0 = time.perf_counter()
                    clf = make(C, cw).fit(X_train, y_train)
                    row = {
                        "model": name,
                        "ngram_max": ngram[1],
                        "C": C,
                        "class_weight": cw or "none",
                        "train_sec": round(time.perf_counter() - t0, 3),
                        "val_macro_f1": float(f1_score(y_val, clf.predict(X_val), average="macro")),
                    }
                    results.append(row)
                    if name not in best or row["val_macro_f1"] > best[name][0]["val_macro_f1"]:
                        best[name] = (row, clf, tfidf)

    print("\n=== KONFIGURASI TERBAIK PER MODEL (VALIDATION) ===")
    for row, _, _ in best.values():
        print(row)
    pd.DataFrame(results).to_csv("hasil_evaluasi.csv", index=False)

    best_row, model, tfidf = max(best.values(), key=lambda b: b[0]["val_macro_f1"])
    print(f"\n[INFO] Model terpilih: {best_row['model']}")

    # Evaluasi test: sekali, hanya untuk model terpilih
    test_pred = model.predict(tfidf.transform(test_df["teks_bersih"]))
    test_macro_f1 = float(f1_score(y_test, test_pred, average="macro"))
    ids = list(range(len(labels)))
    cm = pd.DataFrame(
        confusion_matrix(y_test, test_pred, labels=ids),
        index=[f"aktual_{l}" for l in labels],
        columns=[f"pred_{l}" for l in labels],
    )
    cm.to_csv("confusion_matrix_test.csv")
    print(f"Test macro-F1: {test_macro_f1:.4f}\n{cm}")
    print(classification_report(
        y_test, test_pred, labels=ids, target_names=[str(l) for l in labels], zero_division=0))

    err_df = test_df.copy()
    err_df["y_true"] = [id2label[i] for i in y_test]
    err_df["y_pred"] = [id2label[i] for i in test_pred]
    errors = err_df[err_df["y_true"] != err_df["y_pred"]].head(10).copy()
    for col in errors.select_dtypes(include=["object", "string"]).columns:
        errors[col] = errors[col].map(mask_pii)
    errors["dugaan_penyebab"] = ""
    errors.to_csv("analisis_kesalahan_test.csv", index=False)
    total_salah = int((y_test != test_pred).sum())
    print(f"[INFO] Salah prediksi di test: {total_salah}")
    if total_salah < 5:
        print("[PERINGATAN] Kurang dari 5 kesalahan: lengkapi dengan analisis kekurangan sistem.")

    # Simpan artefak
    joblib.dump(model, MODEL_DIR / "model.joblib")
    joblib.dump(tfidf, MODEL_DIR / "tfidf.joblib")
    with open(MODEL_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, indent=2)

    if PREPROCESS_SCRIPT.exists():
        shutil.copy(PREPROCESS_SCRIPT, MODEL_DIR / PREPROCESS_SCRIPT.name)
    else:
        print(f"[PERINGATAN] {PREPROCESS_SCRIPT} tidak ditemukan; aturan preprocessing belum tersimpan.")

    config = {
        "version": "v1",
        "seed": SEED,
        "model_name": best_row["model"],
        "model": best_row,
        "max_features": 5000,
        "val_macro_f1": best_row["val_macro_f1"],
        "tfidf": {"max_features": 5000, "ngram_max": best_row["ngram_max"],
                  "token_pattern": TOKEN_PATTERN},
        "preprocessing": "preprocessing.bersihkan_teks",
        "preprocessing_script": PREPROCESS_SCRIPT.name if PREPROCESS_SCRIPT.exists() else None,
        "near_dup_threshold": NEAR_DUP_THRESHOLD,
        "test_macro_f1": test_macro_f1,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "library": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                    "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
    }
    with open(MODEL_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"\n[SELESAI] Artefak v1 tersimpan di: {MODEL_DIR.resolve()}")


if __name__ == "__main__":
    main()