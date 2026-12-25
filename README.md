# Capstone Project — Prediksi Pengajuan Retur Pesanan E-Commerce

Proyek ini membangun model klasifikasi biner machine learning untuk memprediksi potensi pengajuan retur pesanan e-commerce (`return_requested`: `1` = Ya, `0` = Tidak) dan mendeploy model terbaik menggunakan **Streamlit Cloud**.

## Matriks Eksperimen (9 Model)
| Kategori | Model | Skenario |
| :--- | :--- | :--- |
| Konvensional | `LogisticRegression` | Direct, Preprocessing, Tuned |
| Ensemble Bagging | `RandomForestClassifier` | Direct, Preprocessing, Tuned |
| Ensemble Voting (`soft`) | `VotingClassifier` (`LogisticRegression` + `DecisionTreeClassifier` + `GaussianNB`) | Direct, Preprocessing, Tuned |

## Struktur Proyek
- `ecommerce_return.ipynb` — Notebook utama (Section 0–6: Setup/CONFIG, EDA, Direct Modeling, Preprocessing & Clean Modeling, Hyperparameter Tuning, Perbandingan & Interpretasi, Ekspor Artefak).
- `src/preprocessing.py` — Utilitas pembersihan data *stateless* & custom `OutlierClipper` yang dipakai bersama oleh notebook dan `app.py` (aman untuk pickle/unpickle di Streamlit Cloud).
- `models/` — Artefak model terbaik (`best_model.joblib`) dan `model_metadata.json`.
- `reports/` — Tabel perbandingan 9 model (`model_comparison.csv`), ringkasan agregat (`summary_metrics.json`), dan grafik evaluasi.
- `app.py` — Aplikasi web Streamlit (Prediksi Satuan, Prediksi Batch CSV, Performa & Insight Model).
- `requirements.txt` — Dependensi runtime Streamlit Cloud.
- `task.md` — Ringkasan proyek, temuan awal dataset, dan rencana tugas.

## Temuan Kualitas Data Utama
- **Dataset:** `BK_DS_Ecommerce_Return.csv` (25.000 baris × 27 kolom; rasio target `0:1` = 75% : 25%).
- **Target Leakage:** `return_reason` cocok ~93,7% dengan `return_requested` (*post-outcome feature*) → dihapus pada skenario Preprocessing & Tuning.
- **Duplikasi Tersembunyi:** 5.842 baris duplikat bila mengabaikan `order_id` → dihapus sebelum `train_test_split`.
- **Format & Nilai Kotor:** placeholder (`'?'`, `'-'`, `'tidak diisi'`), korupsi Excel `'Oct-49'` pada `order_value_band`, format campuran pada `account_age_months`, outlier `customer_rating` (`150`, `200`, `999`), serta `warehouse_processing_hours` negatif/ekstrem.

## Cara Menjalankan secara Lokal
```bash
# 1. Buat & aktifkan virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Instal dependensi
pip install -r requirements.txt
pip install matplotlib seaborn jupyter nbconvert imbalanced-learn

# 3. Jalankan notebook dari awal hingga akhir (menghasilkan models/ & reports/)
jupyter nbconvert --to notebook --execute --inplace ecommerce_return.ipynb

# 4. Jalankan aplikasi Streamlit
streamlit run app.py
```

## Deployment Streamlit Cloud
1. Pastikan file `models/best_model.joblib`, `models/model_metadata.json`, dan `reports/` sudah dihasilkan oleh notebook dan ter-commit ke GitHub (folder `dataset/` tetap di-ignore oleh `.gitignore`).
2. Hubungkan repositori GitHub di [share.streamlit.io](https://share.streamlit.io), pilih branch `main` dan main file `app.py` (rekomendasi Python `3.11` atau `3.12` pada *Advanced settings*).
3. Tambahkan tautan aplikasi publik di sini setelah deployment selesai: `TODO: <URL Streamlit Cloud>`.
