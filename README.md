# Project UAS Individu NLP — Analisis Sentimen Berita Saham CNBC Indonesia

Repositori ini berisi implementasi lengkap **Pipeline NLP Offline dan Online** untuk klasifikasi sentimen judul berita saham CNBC Indonesia (`negatif`, `netral`, `positif`), sebagai kelanjutan dari proyek UTS pada mata kuliah **Pemrosesan Bahasa Alami (MKP04)**.

---

## 1. Fungsi Tiap Berkas

| Berkas / Folder | Fungsi |
| :--- | :--- |
| `Preprocessing.py` | Membersihkan teks (`bersihkan_teks`), menangani data kosong/duplikat, membagi dataset (70% train, 15% val, 15% test), dan menyimpan `dataset/data_bersih.csv`. |
| `Offline--UAS.py` | Audit data & privasi (`laporan_data.json`), pencegahan kebocoran data lintas split, pelatihan model baseline (`LogisticRegression`) & pembanding (`LinearSVC`), seleksi via validation, evaluasi pada test set (`hasil_evaluasi.csv`, `confusion_matrix_test.csv`, `analisis_kesalahan_test.csv`), serta penyimpanan artefak ke `models/v1/`. |
| `Online--UAS.py` | Aplikasi web interaktif berbasis Streamlit untuk memuat model terlatih, memvalidasi input baru, melakukan inferensi tanpa *fit* ulang, mencatat waktu respons, dan menyimpan log anonim serta koreksi pengguna ke `log_demo.csv`. |
| `retrain_feedback.py` | Siklus perbaikan offline: membaca koreksi `pending_retrain` dari `log_demo.csv` (dengan proteksi *data leakage* dari val/test), melatih ulang model, dan menyimpan versi baru ke `models/v2/`. |
| `main.py` | Skrip orkestrator untuk menjalankan seluruh rangkaian pipeline secara berurutan atau per tahap (`--skip-online`, `--only-app`, `--only-retrain`). |
| `models/v1/` | Berkas artefak model terlatih v1 (`model.joblib`, `tfidf.joblib`, `label_map.json`, `config.json`, `Preprocessing.py`). |
| `models/v2/` | Berkas artefak model terlatih v2 setelah siklus umpan balik (terbentuk setelah menjalankan `retrain_feedback.py`). |
| `requirements.txt` | Daftar pustaka Python dan versinya untuk reproduksibilitas. |
| `laporan_data.json`, `hasil_evaluasi.csv`, `confusion_matrix_test.csv`, `analisis_kesalahan_test.csv` | Bukti audit data, hasil eksperimen validation/test, confusion matrix, dan daftar kesalahan prediksi pada test set. |

---

## 2. Cara Memasang Dependensi

Pastikan Python 3.10+ (diuji pada Python 3.13.0) sudah terpasang, lalu jalankan:

```bash
pip install -r requirements.txt
```

---

## 3. Cara Mengunduh dan Memuat Model

Seluruh berkas model terlatih (`model.joblib` ~120 KB dan `tfidf.joblib` ~192 KB) disimpan langsung di dalam folder `models/v1/` (dan `models/v2/` jika sudah diperbarui) sehingga otomatis ikut terunduh saat melakukan `git clone` tanpa memerlukan Git LFS.

```bash
git clone <URL_REPOSITORI_GITHUB_ANDA>
cd UAS
pip install -r requirements.txt
```

Aplikasi `Online--UAS.py` akan memuat artefak model (`model.joblib`, `tfidf.joblib`, `label_map.json`, `config.json`) secara otomatis dari folder `models/` tanpa melakukan pelatihan ulang.

---

## 4. Perintah Menjalankan Aplikasi

### A. Menjalankan Aplikasi Online (Demo Inferensi Tanpa Pelatihan Ulang)
```bash
streamlit run Online--UAS.py
```

### B. Menjalankan Pipeline Offline (Pelatihan & Evaluasi Ulang)
```bash
python Offline--UAS.py
```

### C. Menjalankan Siklus Umpan Balik (v1 -> v2)
Setelah memberikan koreksi label pada aplikasi Streamlit (`log_demo.csv`), jalankan:
```bash
python retrain_feedback.py
```

### D. Menjalankan Seluruh Pipeline Sekaligus
```bash
python main.py
```

---

## 5. Contoh Input dan Output

| Jenis Input | Contoh Teks | Hasil Preprocessing | Prediksi / Respons Sistem |
| :--- | :--- | :--- | :--- |
| **Positif** | `Laba Bersih MDIY Meroket Hingga 205,6% di 2024` | `laba bersih mdiy meroket hingga 205,6% di 2024` | **POSITIF** (Waktu respons ~1–5 ms) |
| **Negatif** | `IHSG Anjlok 2,1% Tertekan Aksi Jual Investor Asing` | `ihsg anjlok 2,1% tertekan aksi jual investor asing` | **NEGATIF** (Waktu respons ~1–5 ms) |
| **Kosong / Spasi** | `   ` | *(tidak diproses)* | Peringatan: *"Input kosong atau hanya berisi spasi. Silakan masukkan judul berita."* |
| **Simbol Saja** | `!!! ??? ---` | `""` *(kosong)* | Peringatan: *"Input tidak mengandung karakter huruf/angka yang valid."* |

---

## 6. Catatan Versi Model

* **`v1` (Baseline / Pembanding Terbaik)**: `LinearSVC` (`C=1.0`, `class_weight="balanced"`, `ngram_range=(1, 2)`, `max_features=5000`, `seed=42`).
  * Validation Macro-F1: `0.8166`
  * Test Macro-F1: `0.8081`
* **`v2` (Pasca Umpan Balik)**: Dihasilkan oleh `retrain_feedback.py` dengan menggabungkan koreksi pengguna yang valid dari `log_demo.csv` ke data latih tanpa menyentuh data validation/test.

---

## 7. Sumber Data, Model, dan Lisensi

* **Sumber Data**: Dataset judul berita saham CNBC Indonesia (`Dataset-CNBCI-Sentimented.csv`) yang digunakan untuk keperluan akademik pada mata kuliah Pemrosesan Bahasa Alami.
* **Pustaka & Model**: Menggunakan `scikit-learn` (`TfidfVectorizer`, `LogisticRegression`, `LinearSVC`) berlisensi **BSD-3-Clause**.
* **Privasi**: Log demo (`log_demo.csv`) bersifat anonim (menggunakan `text_hash` SHA-256 dan penyamaran pola email/nomor telepon/NIK).
