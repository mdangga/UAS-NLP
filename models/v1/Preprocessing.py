from pathlib import Path
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

BASE_DIR = Path("dataset")
BASE_DIR.mkdir(parents=True, exist_ok=True)

# definition
def bersihkan_teks(teks):
    teks = str(teks).lower()
    # 1. Pertahankan titik/koma di antara digit (desimal / pemisah ribuan)
    #    dan tanda '%' yang langsung mengikuti digit
    #    Hapus karakter selain a-z, 0-9, spasi, '.', ',', '%'
    teks = re.sub(r"[^a-z0-9\s.,%]", " ", teks)
    # 2. Hapus '%' yang berdiri sendiri (bukan setelah angka, misal " % ")
    teks = re.sub(r"(?<!\d)%+", " ", teks)
    # 3. Hapus titik atau koma yang bukan pemisah angka (misal akhir kalimat, tanda kutip, atau "rp.")
    teks = re.sub(r"(?<!\d)[.,]|[.,](?!\d)", " ", teks)
    # 4. Rapikan spasi berlebih
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks


# 1. Memuat dataset
df = pd.read_csv(BASE_DIR / "Dataset-CNBCI-Sentimented.csv")

# 2. Bersihkan data kosong dan duplikasi (urutan aman)
print("Jumlah data kosong per kolom:\n", df.isnull().sum())
df = df.dropna(subset=["judul", "sentimen"]).copy()
print("Jumlah data duplikat (judul):", df.duplicated(subset=["judul"]).sum())
df = df.drop_duplicates(subset=["judul"]).copy()

# 3. Distribusi label sentimen
print("\nDistribusi Label Sentimen:\n", df["sentimen"].value_counts())

# 4. Statistik panjang teks
df["panjang_teks"] = df["judul"].astype(str).str.split().str.len()
print("\nStatistik Panjang Teks:\n", df["panjang_teks"].describe())

# 5. Preprocessing
df["teks_bersih"] = df["judul"].apply(bersihkan_teks)
df = df[df["teks_bersih"].str.len() > 0].copy()

# 6. Pembagian Data (70% Train, 15% Val, 15% Test)
SEED = 42
train_idx, temp_idx = train_test_split(
    df.index, test_size=0.3, random_state=SEED, stratify=df["sentimen"]
)
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.5, random_state=SEED, stratify=df.loc[temp_idx, "sentimen"]
)

df["split"] = "train"
df.loc[val_idx, "split"] = "val"
df.loc[test_idx, "split"] = "test"

X_train, y_train = df.loc[train_idx, "teks_bersih"], df.loc[train_idx, "sentimen"]
X_val, y_val = df.loc[val_idx, "teks_bersih"], df.loc[val_idx, "sentimen"]
X_test, y_test = df.loc[test_idx, "teks_bersih"], df.loc[test_idx, "sentimen"]

print(f"Distribusi Split -> Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")

# 7. Contoh sebelum vs sesudah
sample_df = df.sample(min(5, len(df)), random_state=SEED)
for _, row in sample_df.iterrows():
    print(f"Sebelum : {row['judul']}")
    print(f"Sesudah : {row['teks_bersih']}\n")

# 8. TF-IDF
tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)
X_test_tfidf = tfidf.transform(X_test)

print("Ukuran Matriks TF-IDF (Train):", X_train_tfidf.shape)
print("Contoh 10 Kosakata (Fitur):", tfidf.get_feature_names_out()[:10])

df.to_csv(BASE_DIR / "data_bersih.csv", index=False)