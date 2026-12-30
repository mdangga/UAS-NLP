"""
Siklus Umpan Balik & Perbaikan Offline (v1 -> v2)
Membaca koreksi 'pending_retrain' dari log_demo.csv, menggabungkannya ke data train
(tanpa menyentuh test set), melatih ulang model versi v2, lalu menyimpannya ke models/v2/.

Cara menjalankan:
    python retrain_feedback.py
"""

import json
from importlib import import_module
from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

offline = import_module("Offline--UAS")
load_and_audit, TOKEN_PATTERN = offline.load_and_audit, offline.TOKEN_PATTERN

SEED = 42
LOG_PATH = "/log/log_demo.csv"
V1_DIR = Path("models") / "v1"
V2_DIR = Path("models") / "v2"
V2_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df, _ = load_and_audit()
    train_df = df[df["split"] == "train"][["teks_bersih", "sentimen"]].copy()
    val_df = df[df["split"] == "val"][["teks_bersih", "sentimen"]].copy()
    test_df = df[df["split"] == "test"][["teks_bersih", "sentimen"]].copy()

    with open(V1_DIR / "label_map.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)
    label2id = label_map["label2id"]

    with open(V1_DIR / "config.json", "r", encoding="utf-8") as f:
        v1_cfg = json.load(f)

    feedback_rows = []
    valid_fb = pd.DataFrame()
    log_df = pd.DataFrame()

    if LOG_PATH.exists():
        log_df = pd.read_csv(LOG_PATH)
        valid_fb = log_df[
            log_df["status_perbaikan"].isin(["pending_retrain", "applied_v2"])
            & (log_df["koreksi_label"].isin(label2id.keys()))
        ]
        for _, r in valid_fb.iterrows():
            feedback_rows.append(
                {"teks_bersih": str(r["teks_bersih"]), "sentimen": str(r["koreksi_label"])}
            )

    # Koreksi yang teksnya ada di val/test tidak boleh masuk train (mencegah leakage)
    terlarang = set(val_df["teks_bersih"]) | set(test_df["teks_bersih"])
    feedback_rows = [f for f in feedback_rows if f["teks_bersih"] not in terlarang]

    if feedback_rows:
        fb_df = pd.DataFrame(feedback_rows)
        train_v2 = pd.concat([train_df, fb_df], ignore_index=True)
        print(f"[INFO] Menambahkan {len(fb_df)} koreksi umpan balik ke data train.")
    else:
        train_v2 = train_df.copy()
        print("[INFO] Belum ada koreksi 'pending_retrain' di log_demo.csv; melatih v2 dari data dasar.")

    # Fit ulang TF-IDF hanya pada train_v2, dengan konfigurasi yang sama seperti v1
    best = v1_cfg["model"]
    vec_v2 = TfidfVectorizer(max_features=v1_cfg["max_features"],
                             ngram_range=(1, best["ngram_max"]), token_pattern=TOKEN_PATTERN)
    X_train_v2 = vec_v2.fit_transform(train_v2["teks_bersih"])
    X_val = vec_v2.transform(val_df["teks_bersih"])
    X_test = vec_v2.transform(test_df["teks_bersih"])

    y_train_v2 = train_v2["sentimen"].map(label2id).values
    y_val = val_df["sentimen"].map(label2id).values
    y_test = test_df["sentimen"].map(label2id).values

    cls = LogisticRegression if best["model"] == "logreg_baseline" else LinearSVC
    cw = None if best["class_weight"] == "none" else best["class_weight"]
    model_v2 = cls(C=best["C"], class_weight=cw, max_iter=5000, random_state=SEED)
    model_v2.fit(X_train_v2, y_train_v2)

    val_f1 = float(f1_score(y_val, model_v2.predict(X_val), average="macro"))
    test_f1 = float(f1_score(y_test, model_v2.predict(X_test), average="macro"))

    print(f"[v1] Test macro-F1 : {v1_cfg.get('test_macro_f1', 0):.4f}")
    print(f"[v2] Val macro-F1  : {val_f1:.4f}")
    print(f"[v2] Test macro-F1 : {test_f1:.4f}")

    # Simpan artefak v2
    joblib.dump(model_v2, V2_DIR / "model.joblib")
    joblib.dump(vec_v2, V2_DIR / "tfidf.joblib")
    with open(V2_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)
    v2_cfg = {
        **v1_cfg,
        "version": "v2",
        "model_name": best["model"] + "_feedback",
        "n_train": len(train_v2),
        "feedback_rows_added": len(feedback_rows),
        "val_macro_f1": val_f1,
        "test_macro_f1": test_f1,
    }
    with open(V2_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(v2_cfg, f, indent=2)

    # Tandai baris umpan balik yang sudah dipakai
    if len(valid_fb) > 0:
        log_df.loc[valid_fb.index, "status_perbaikan"] = "applied_v2"
        log_df.to_csv(LOG_PATH, index=False)

    print(f"[SELESAI] Model v2 tersimpan di: {V2_DIR.resolve()}")


if __name__ == "__main__":
    main()