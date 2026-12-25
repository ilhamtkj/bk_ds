# Task Plan — Capstone Project: Prediksi Pengajuan Retur Pesanan E-Commerce

Dokumen ini berisi ringkasan proyek, temuan awal hasil inspeksi dataset nyata, standar desain notebook agar mudah diubah/dikoreksi oleh pengguna, serta daftar tugas lengkap dan spesifik untuk dieksekusi oleh agent berikutnya.

---

## 1. Ringkasan Proyek

- **Konteks Bisnis:** Perusahaan e-commerce memproses pesanan dalam jumlah besar lintas kategori dan kota. Sebagian pesanan diajukan retur oleh pelanggan setelah diterima, yang menimbulkan biaya pengiriman balik, penanganan ulang, beban layanan pelanggan, serta penurunan kepuasan pelanggan.
- **Tujuan Utama:** Membangun model machine learning klasifikasi biner untuk memprediksi apakah suatu pesanan akan diajukan retur (`return_requested`: `1` = ya, `0` = tidak), membandingkan **9 model** (3 kategori model × 3 skenario eksperimen), menginterpretasikan model terbaik, lalu melakukan deployment ke **Streamlit Cloud**.
- **Sumber Dataset:** `dataset/BK_DS_Ecommerce_Return.csv` ([Kaggle — BK DS Ecommerce Return](https://www.kaggle.com/datasets/muhaldo/bk-ds-ecommerce-return)), **25.000 baris × 27 kolom**.
- **Matriks Eksperimen Wajib (Total 9 Model):**
  - **3 Kategori Model** (sudah ditetapkan pengguna; tetap disimpan di `CONFIG` agar mudah diganti bila perlu):
    1. **Model Konvensional:** `LogisticRegression`.
    2. **Ensemble Bagging:** `RandomForestClassifier`.
    3. **Ensemble Voting:** `VotingClassifier(voting='soft')` berisi `LogisticRegression`, `DecisionTreeClassifier`, dan `GaussianNB`. *(Catatan: gunakan output dense untuk `GaussianNB` dan hindari mencampur `class_weight` karena `GaussianNB` tidak memiliki parameter tersebut.)*
  - **3 Skenario Eksperimen:**
    1. **Direct Modeling:** Tanpa preprocessing lanjutan & tanpa tuning (hanya konversi minimal agar model dapat dijalankan).
    2. **Modeling dengan Preprocessing:** Data dibersihkan, fitur leakage/ID/tidak relevan ditangani, encoding/scaling/imputasi via `Pipeline` anti-leakage, dan penanganan imbalance (bila diperlukan) hanya pada data latih; tanpa tuning.
    3. **Hyperparameter Tuning:** Optimasi hyperparameter ketiga model pada pipeline preprocessing menggunakan `StratifiedKFold` CV dan metrik sesuai distribusi kelas (utama: `f1`).
- **Metrik Evaluasi Wajib:** `Accuracy`, `Precision`, `Recall`, `F1-Score`, dan `Confusion Matrix`. (Rekomendasi tambahan: `ROC-AUC`, `PR-AUC`, serta waktu latih.)
- **Target Deliverable:**
  - Notebook utama: `ecommerce_return.ipynb` (bersih, modular, dapat dijalankan ulang `Restart & Run All`).
  - Artefak model: `models/best_model.joblib` (berisi **full `Pipeline`** preprocessing + model terbaik) + `models/model_metadata.json` (daftar fitur input, tipe/nilai kategori valid, threshold, metrik evaluasi, versi library).
  - Aplikasi Streamlit: `app.py` (serta modul helper bila perlu, misal `src/`).
  - File pendukung deployment: `requirements.txt`, `README.md`, dan `.gitignore` yang rapi.
  - Artefak perbandingan/visualisasi agregat: `reports/` (misal `model_comparison.csv`, metadata ringkasan EDA/evaluasi untuk ditampilkan di dashboard Streamlit tanpa mengunggah CSV mentah).

---

## 2. Kondisi Workspace & Temuan Awal Dataset (Hasil Inspeksi Langsung)

> **Catatan:** Temuan di bawah adalah hasil pemeriksaan langsung terhadap `dataset/BK_DS_Ecommerce_Return.csv` dan kondisi direktori saat `task.md` dibuat. Agent berikutnya tetap wajib memverifikasi ulang seluruh angka secara programatis di dalam notebook.

### 2.1 Kondisi Direktori & Environment
- File saat ini:
  - `dataset/BK_DS_Ecommerce_Return.csv` (~4 MB) & `dataset/archive.zip` (folder `dataset/` diabaikan oleh `.gitignore`).
  - `ecommerce_return.ipynb` (masih kosong, 1 cell kosong; metadata kernel Python `3.14.10`).
  - `.gitignore` (baru berisi `dataset/`).
  - `.ipynb_checkpoints/` (masih untracked di git — perlu ditambahkan ke `.gitignore`).
  - Git branch: `main`, belum ada commit.
- Python sistem (`/usr/bin/python3`) terdeteksi **Python 3.15.3** tanpa `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `imbalanced-learn`, `joblib`, maupun `streamlit`. Cek environment/venv yang dipakai pengguna terlebih dahulu sebelum menginstal paket baru.

### 2.2 Temuan Kritis pada Dataset (Wajib Ditangani & Didokumentasikan)
1. **Distribusi Target (`return_requested`):** `0` = **18.750 (75,00%)**, `1` = **6.250 (25,00%)** → *imbalanced* rasio **3:1** (tidak ekstrem, tetapi cukup membuat `Accuracy` menyesatkan sehingga `F1-Score` / `Recall` / `PR-AUC` sangat penting).
2. **Duplikasi Tersembunyi (5.842 baris!):**
   - Duplikat persis (termasuk `order_id`): **0**.
   - Duplikat mengabaikan `order_id`: **5.842 baris duplikat** (19.158 baris unik; seluruhnya pasangan multiplisitas maks 2; 0 konflik label).
   - **Implikasi Kritis:** Jika tidak didrop sebelum split pada skenario Preprocessing/Tuning, baris identik akan bocor dari data latih ke data uji dan menggelembungkan skor evaluasi secara artifisial!
3. **Target Leakage Kuat (`return_reason`):**
   - Kosong: **18.690** baris.
   - Crosstab `return_requested` vs `return_reason` terisi: `(0, kosong)=17.937`, `(1, terisi)=5.497`, `(0, terisi)=813`, `(1, kosong)=753` → cocok langsung pada **93,74%** baris!
   - Secara bisnis, alasan retur baru muncul *setelah* pelanggan mengajukan retur (*post-outcome feature*). **Wajib di-drop** pada skenario Preprocessing & Tuning (tetapi tetap ikut di skenario Direct Modeling sesuai instruksi, lalu dijelaskan dampaknya di Section 5).
4. **Placeholder Missing Value Tersembunyi (di luar `NaN` standar):**
   - Placeholder teks: `'?'`, `'-'`, `'tidak diisi'` tersebar di banyak kolom (`customer_city`, `customer_segment`, `order_priority`, `delivery_status`, `package_size`, `product_category`, `order_value_band`, `payment_method`, `shipping_method`, serta `'?'` & `'-'` di `product_weight_kg`, `promised_delivery_days`, `customer_rating`, `delivery_attempts`).
   - Karena itu, `df.isna().sum()` bawaan saja **tidak cukup** — harus ada konversi placeholder ke `NaN` saat inspeksi kualitas data di EDA dan saat pembersihan di Preprocessing!
5. **Korupsi Format Excel (`order_value_band`):**
   - Terdapat **`'Oct-49'` (8.714 baris)** yang jelas merupakan korupsi tanggal Excel dari rentang **`'10-49'`**. Harus dipulihkan menjadi `'10-49'` (sebelum ordinal encoding `10-49` < `50-99` < `100-499` < `500-999` < `1000+`).
6. **Kolom Numerik Bertipe `object` & Format Campuran:**
   - `account_age_months`: mengandung **`'>20'` (4.321 baris)**, **`'<1'` (664 baris)**, dan teks berakhiran **`' months'`** (mis. `'5 months'`, `'4 months'`, dll.) di samping angka `'1'`–`'20'`.
   - `product_weight_kg`: mengandung `'?'` (208), `'-'` (176); rentang numerik `0.10`–`292.60` (45 baris `> 50 kg`, termasuk nilai ekstrem `148.1`, `216.8`, `249.8`, `273.5`, `292.6`).
   - `promised_delivery_days`: mengandung `'?'` (184), `'-'` (170); rentang `0`–`15`. (Cek apakah `0` logis untuk `Same Day`.)
   - `delivery_attempts`: mengandung `'-'` (174), `'?'` (163); rentang `1`–`3`.
   - `customer_rating`: mengandung `'?'` (225), `'-'` (147), **serta nilai tidak logis di luar skala 1–5**: `'150'` (98), `'200'` (104), `'999'` (104).
7. **Nilai Tidak Logis & Outlier Ekstrem pada Kolom Numerik:**
   - `warehouse_processing_hours`: **383 nilai negatif** (`min = -42.80`) dan **388 nilai > 500 jam** (`max = 4989.00`).
8. **Inkonsistensi Kapitalisasi & Whitespace (Kategorikal):**
   - `customer_city`: 195 unik mentah → 102 unik setelah `strip().lower()` (99 kota valid + 3 placeholder).
   - `product_category`: 63 unik mentah → 15 unik (12 valid + 3 placeholder).
   - `customer_segment`: 23 → 7 (4 valid + 3 placeholder).
   - `order_priority`: 23 → 7 (4 valid + 3 placeholder).
   - `delivery_status`: 20 → 7 (4 valid: `delivered`, `in transit`, `delayed`, `failed delivery` [hanya 4 baris! — rare category]).
   - `package_size`: 23 → 7 (4 valid + 3 placeholder).
   - `payment_method`: 33 → 9 (6 valid + 3 placeholder).
   - `shipping_method`: 28 → 8 (5 valid + 3 placeholder).
9. **Missingness Tinggi, High Cardinality, & Fitur Kandidat Review:**
   - `product_certification`: **23.819 kosong (95,28%)**; return rate hampir identik (`25,06%` kosong vs `23,79%` terisi). Kandidat kuat di-drop (atau diuji sebagai fitur biner `has_certification`).
   - `origin_zone_code`: **10.056 kosong (40,22%)**, **10.801 nilai unik** (high cardinality!), pola `PREFIX-REGION-NNN` / `PREFIX_REGION_NNN`. Prefix (`RET`, `OPS`, `CSV`, `FUL`, `LOG`) return rate-nya hampir datar (~24,5%–25,7%). Cek di EDA apakah kode region punya sinyal atau di-drop.
   - `survey_satisfaction_score`: 1.475 kosong (`1.0`–`10.0`). **Wajib diverifikasi di EDA** apakah punya sinyal sangat kuat / indikasi *post-event leakage* (apakah survei diisi sebelum atau sesudah retur?). Dokumentasikan keputusan drop/keep secara eksplisit di notebook agar pengguna bisa membaliknya dengan mudah.
   - `order_date`: format `M/D/YYYY` (365 nilai unik sepanjang 2026). Harus diparse ke datetime; uji ekstraksi fitur (`order_month`, `order_dayofweek`, `is_weekend`, `order_quarter`) vs drop tanggal mentah.
   - `order_id`: 25.000 nilai unik (identifier murni → wajib di-drop pada Preprocessing & Tuning).
   - `order_amount_hike_pct`: 1.314 kosong (`11.0`–`30.0`).
   - `locker_distance_km`: 1.263 kosong (`0.31`–`34.57`).
   - `delivery_status` = `delayed` memiliki return rate lebih tinggi (~32,62%) dibanding `delivered` (~24,69%) — perhatikan juga apakah saat prediksi di dunia nyata status pengiriman sudah tersedia (*point-in-time validity*).

---

## 3. Prinsip Desain Notebook (Agar Mudah Dikoreksi & Diubah Pengguna)

Agent berikutnya **wajib** menerapkan standar berikut saat membangun `ecommerce_return.ipynb`:

1. **Daftar Isi & Navigasi Jelas:** Sel pertama berisi ringkasan proyek, catatan asumsi, dan *Table of Contents* bernomor (Section 0 s.d. Section 6).
2. **Satu Sel Konfigurasi Terpusat (`CONFIG`):** Semua parameter eksperimen berada di satu tempat di Section 0:
   - `DATA_PATH`, `TARGET_COL`, `RANDOM_STATE` (mis. `42`), `TEST_SIZE` (mis. `0.2`), `CV_FOLDS` (mis. `5`), `PRIMARY_METRIC` (mis. `'f1'`).
   - `DROP_COLS_PREPROCESS` (mis. `['order_id', 'return_reason', 'product_certification', 'origin_zone_code']` — mudah diedit untuk uji `survey_satisfaction_score` atau `delivery_status`).
   - `DEDUPLICATE_IGNORE_ID = True`.
   - `IMBALANCE_STRATEGY` (opsi: `'none'`, `'class_weight'`, `'smote'`, `'undersample'`).
   - `OUTLIER_STRATEGY` (opsi: `'clip_iqr'`, `'clip_quantile'`, `'none'`).
   - `NUMERIC_SCALER` (opsi: `'robust'`, `'standard'`, `'none'`).
   - `USE_DATE_FEATURES = True`.
   - `SELECTED_MODELS` (dictionary pilihan 1 model per kategori: `conventional`, `bagging`, `voting`).
   - `PARAM_GRIDS` (dictionary ruang pencarian hyperparameter per model, mudah disesuaikan ukuran grid/runtime).
   - `MODEL_EXPORT_DIR = 'models'`, `REPORT_DIR = 'reports'`.
   - `FORCE_BEST_MODEL = None` (default pilih otomatis berdasarkan `PRIMARY_METRIC`; pengguna bisa menimpa jika ingin mendeploy model lain).
3. **Helper Function Modular & Bebas Duplikasi:**
   - Fungsi evaluasi tunggal (`evaluate_model(...)`) yang menghitung semua metrik (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `pr_auc`, `tn/fp/fn/tp`), menampilkan `classification_report`, plot `ConfusionMatrixDisplay`, dan menambahkan baris ke list hasil `ALL_RESULTS`.
   - Fungsi pembersihan baris (*stateless cleaner*) yang terpisah jelas dari `ColumnTransformer` (*stateful pipeline*).
   - **Penting untuk Deployment (Anti Pickle-Error):** Jangan menyimpan *custom class/function* dari dalam notebook ke `.joblib` (rawan `AttributeError` / `ModuleNotFoundError` di Streamlit Cloud). Gunakan transformer bawaan `scikit-learn` di dalam `Pipeline`, **atau** jika perlu custom transformer (mis. clipping/cleaner), letakkan di file Python importable `src/preprocessing.py` yang diimpor oleh notebook *maupun* `app.py` (dan tetap terdaftar di git).
4. **Sel Markdown Keputusan Eksplisit ("Kenapa & Cara Mengubah"):** Di tiap keputusan desain penting (drop `return_reason`, drop duplikat, perlakuan `survey_satisfaction_score`, strategi imputasi/outlier, pilihan `class_weight` vs `SMOTE`, pilihan model, pemilihan model terbaik), tambahkan kotak catatan singkat berisi: alasan, dampak, dan cara mengubahnya di `CONFIG`.
5. **Satu Fungsi Plot Konsisten:** Atur tema `matplotlib`/`seaborn` terpusat, beri judul, label sumbu, satuan, anotasi angka, dan `plt.tight_layout()` di setiap visualisasi.
6. **Clean Top-to-Bottom Reproducibility:** Tidak boleh bergantung pada urutan eksekusi acak. Semua sel dijalankan ulang dari atas ke bawah (`Restart & Run All` / `jupyter nbconvert --execute`) tanpa warning berbahaya/error.
7. **Dataset Asli Read-Only:** Dilarang memodifikasi atau menimpa `dataset/BK_DS_Ecommerce_Return.csv`.
8. **Output Kompak & Terstruktur:** Hindari `print` beribu-ribu baris. Simpan tabel perbandingan dan ringkasan penting ke CSV/JSON kecil di `reports/` agar mudah diinspeksi pengguna maupun dimuat oleh `app.py`.

---

## 4. Daftar Tugas Lengkap & Spesifik

### Fase 0 — Persiapan Environment & Struktur Repositori
- [ ] **0.1 Cek environment Python & Jupyter:** Periksa interpreter/virtualenv yang sudah tersedia di sistem (termasuk lokasi kernel Python `3.14.10` bila ada di luar repo). Jika belum ada venv khusus proyek, buat `.venv` atau gunakan environment yang disetujui pengguna; jangan mengubah paket sistem global tanpa izin.
- [ ] **0.2 Instal dependensi inti:** `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `imbalanced-learn`, `joblib`, `streamlit`, `jupyter`/`nbconvert`. Catat versi eksak terpasang untuk konsistensi `requirements.txt`.
- [ ] **0.3 Rapikan `.gitignore`:** Pastikan minimal mencakup `dataset/`, `.ipynb_checkpoints/`, `__pycache__/`, `*.pyc`, `.venv/`, `venv/`, `.env`, `.DS_Store`, `.streamlit/secrets.toml`.
- [ ] **0.4 Siapkan struktur folder rapi:**
  - `ecommerce_return.ipynb` (notebook utama)
  - `src/` (opsional, direkomendasikan: `src/preprocessing.py` untuk konstanta skema & stateless cleaner bersama antara notebook & `app.py`)
  - `models/` (model pipeline terbaik `.joblib` & `model_metadata.json`)
  - `reports/` (CSV perbandingan 9 model, ringkasan EDA JSON/CSV, gambar PNG evaluasi/feature importance bila diperlukan di README/app)
  - `app.py` (aplikasi Streamlit)
  - `requirements.txt` & `README.md`

### Fase 1 — Notebook Section 0: Setup & Konfigurasi Terpusat
- [ ] **1.1 Tulis Markdown Header & Table of Contents:** Judul, ringkasan proyek, penjelasan 3 kategori × 3 skenario, serta panduan singkat cara mengedit `CONFIG`.
- [ ] **1.2 Import library & konfigurasi tampilan:** Pandas display options, seaborn theme, warning control minimal (jangan sembunyikan error penting seperti `ConvergenceWarning` tanpa dicatat).
- [ ] **1.3 Definisikan dictionary `CONFIG`:** Seluruh path, seed, rasio split, `CV_FOLDS`, `PRIMARY_METRIC`, daftar kolom, strategi preprocessing/imbalance, pilihan model, dan `PARAM_GRIDS`.
- [ ] **1.4 Definisikan helper functions terstandar:** `evaluate_model(...)`, `plot_confusion_matrices(...)`, `save_artifact(...)`, dan utilitas tampilan tabel ringkas.

### Fase 2 — Notebook Section 1: EDA Komprehensif (`Mengolah & Memvalidasi Data`)
- [ ] **2.1 Eksplorasi awal:**
  - Load `dataset/BK_DS_Ecommerce_Return.csv` tanpa memodifikasi file sumber.
  - Tampilkan `df.shape`, `df.head(5)`, `df.tail(5)`, `df.info()`, `df.describe(include='number')`, dan `df.describe(include='object')`.
- [ ] **2.2 Audit missing value (eksplisit + tersembunyi):**
  - Hitung & tampilkan persentase missing **standar (`NaN`)** seluruh kolom + visualisasi diagram batang horizontal terurut menurun (diberi anotasi persentase).
  - Hitung & tampilkan persentase **total missing efektif** setelah memperhitungkan placeholder (`'?'`, `'-'`, `'tidak diisi'`, string kosong, dan nilai tidak logis seperti `customer_rating` di luar 1–5) + visualisasi perbandingan *raw missing* vs *effective missing*.
- [ ] **2.3 Audit kualitas data menyeluruh (catat semua temuan dalam tabel ringkasan):**
  - Duplikasi: exact duplicate (termasuk `order_id`), duplicate mengabaikan `order_id` (harus mendeteksi ~5.842 baris), dan cek apakah ada konflik target pada fitur identik.
  - Inkonsistensi penulisan kategori: tampilkan jumlah nilai unik sebelum vs sesudah `strip().lower()` untuk semua kolom kategorikal (`customer_city`, `customer_segment`, `order_priority`, `delivery_status`, `package_size`, `product_category`, `payment_method`, `shipping_method`, dll.).
  - Korupsi format & tipe data salah: verifikasi `'Oct-49'` pada `order_value_band`, `'>20'` / `'<1'` / `'X months'` pada `account_age_months`, nilai non-numerik pada `product_weight_kg`, `promised_delivery_days`, `customer_rating`, `delivery_attempts`, dan format tanggal `order_date` (`M/D/YYYY`, rentang tanggal).
  - Nilai tidak wajar & outlier: `customer_rating` (`150`, `200`, `999`), `warehouse_processing_hours` (`< 0` dan ekstrem `> 500`), `product_weight_kg` (`> 50 kg`), `promised_delivery_days == 0` (silangkan dengan `shipping_method`), serta boxplot/persentil (`p1`, `p5`, `p95`, `p99`, `min`, `max`) seluruh fitur numerik.
  - High cardinality & sparsity: `order_id`, `origin_zone_code` (pola prefix & region), `product_certification` (~95% kosong).
- [ ] **2.4 Audit potensi target leakage & *point-in-time* validity:**
  - Crosstab & visualisasi `return_reason` (kosong vs terisi, dan tiap alasan) terhadap `return_requested` → buktikan tingkat kecocokan ~93,7%.
  - Cek hubungan `survey_satisfaction_score`, `customer_rating`, `support_contact_count`, dan `delivery_status` terhadap `return_requested` (tabel mean/median + visualisasi) dan dokumentasikan mana yang **post-outcome leakage** vs **risk feature yang valid** untuk kasus bisnis.
- [ ] **2.5 Visualisasi distribusi target (`return_requested`):**
  - Countplot/bar chart dengan jumlah & persentase (`0`: 18.750 / 75%, `1`: 6.250 / 25%), plus interpretasi ketidakseimbangan kelas (rasio 3:1) dan implikasinya terhadap pemilihan metrik (`F1-Score` / `Recall` / `PR-AUC`, bukan sekadar `Accuracy`).
- [ ] **2.6 Analisis hubungan fitur terhadap target (Univariate & Bivariate):**
  - Numerik (menggunakan salinan EDA sementara `df_eda` yang sudah di-parse numerik): histogram/KDE split per target & boxplot per target.
  - Kategorikal (setelah normalisasi sementara): *return rate* per kategori (diurutkan) dengan garis rata-rata global `25%` dan jumlah sampel per bar agar tidak tertipu kategori langka (`failed delivery` hanya 4 baris).
  - Temporal: tren *return rate* berdasarkan bulan dan hari dalam minggu dari `order_date`.
  - Cek `origin_zone_code` (prefix & region) dan `product_certification` (kosong vs terisi) terhadap *return rate*.
- [ ] **2.7 Analisis korelasi:**
  - Heatmap korelasi (Pearson & Spearman sebagai pelengkap) pada fitur numerik (salinan `df_eda` hasil parsing angka + `return_requested`).
  - Identifikasi multikolinearitas antar fitur dan fitur yang paling berkorelasi positif/negatif dengan `return_requested`.
- [ ] **2.8 Ringkasan Temuan EDA & Rencana Aksi Preprocessing:**
  - Tabel pemetaan: `Kolom | Masalah Ditemukan | Aksi di Preprocessing | Alasan & Risiko`.

### Fase 3 — Notebook Section 2: Direct Modeling (Baseline Mentah)
- [ ] **3.1 Tetapkan `X` dan `y`:** `y = df['return_requested']`, `X = df.drop(columns=['return_requested'])` (seluruh 26 kolom lain dipertahankan sesuai instruksi tugas, **termasuk** `order_id` dan `return_reason`).
- [ ] **3.2 Train-test split stratified:** `train_test_split(X, y, test_size=CONFIG['TEST_SIZE'], stratify=y, random_state=CONFIG['RANDOM_STATE'])`. Verifikasi rasio kelas train dan test sama (~25%).
- [ ] **3.3 Konversi minimal agar model bisa berjalan (tanpa preprocessing lanjutan & tanpa tuning):**
  - Catatan penting: tetap lakukan `fit` encoder/imputer minimal **hanya pada `X_train`** (mis. `SimpleImputer(strategy='most_frequent')` + `OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)` untuk kolom `object`, dan `SimpleImputer(strategy='median')` untuk numerik — **tanpa** cleaning teks/placeholder, **tanpa** deduplikasi, **tanpa** perbaikan `'Oct-49'`, **tanpa** drop kolom leakage/ID, **tanpa** handling outlier, **tanpa** scaling, **tanpa** resampling). Dokumentasikan bahwa langkah ini murni teknis agar `scikit-learn` tidak error saat menerima string/`NaN`.
- [ ] **3.4 Pilih & latih 3 model default (tanpa tuning):**
  - Konvensional: `LogisticRegression(max_iter=1000, random_state=CONFIG['RANDOM_STATE'])` (catat jika menaikkan `max_iter` agar tidak gagal konvergensi, atau tampilkan `ConvergenceWarning` jika memakai default).
  - Ensemble Bagging: `RandomForestClassifier(random_state=CONFIG['RANDOM_STATE'])`.
  - Ensemble Voting: `VotingClassifier(estimators=[('lr', LogisticRegression(...)), ('dt', DecisionTreeClassifier(random_state=CONFIG['RANDOM_STATE'])), ('gnb', GaussianNB())], voting='soft')`. Pastikan input ke `GaussianNB` berbentuk *dense array* (bila menggunakan `OneHotEncoder`, set `sparse_output=False` atau konversi `toarray()`).
- [ ] **3.5 Evaluasi ketiga model:**
  - Gunakan `evaluate_model(...)` untuk `Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, `PR-AUC`, dan plot Confusion Matrix berdampingan (3 subplot).
  - Tambahkan catatan interpretasi awal: **peringatkan** bahwa skor Direct Modeling berpotensi sangat tinggi secara semu karena keberadaan `return_reason` (leakage ~93,7%) dan duplikasi lintas train-test (5.842 pasangan).

### Fase 4 — Notebook Section 3: Preprocessing & Modeling Data Bersih
- [ ] **4.1 Definisikan fungsi pembersihan baris *stateless* (aman sebelum split, idealnya di `src/preprocessing.py` agar dipakai ulang oleh `app.py`):**
  - Jangan ubah `df` asli; mulai dari `df.copy()`.
  - Normalisasi string kategorikal: `strip()`, standardisasi casing konsisten (mis. `lower()`/`title()`), samakan spasi ganda.
  - Ganti seluruh placeholder (`'?'`, `'-'`, `'tidak diisi'`, `''`) menjadi `np.nan`.
  - Perbaiki korupsi format `'Oct-49'` / `'oct-49'` → `'10-49'` pada `order_value_band`.
  - Parse `account_age_months` menjadi numerik: buang teks `' months'`/`' month'`, petakan `'<1'` → `0.5` (atau `0`, dokumentasikan & jadikan opsi `CONFIG`), petakan `'>20'` → `21` (atau `20` + buat fitur flag opsional `is_account_age_gt20`!).
  - Konversi `product_weight_kg`, `promised_delivery_days`, `customer_rating`, `delivery_attempts` ke `float` (`errors='coerce'`).
  - Masking nilai di luar domain logis menjadi `np.nan` (bukan dibuang barisnya): `customer_rating` di luar `[1, 5]`, `warehouse_processing_hours < 0`.
  - Ekstraksi fitur tanggal dari `order_date` (jika `CONFIG['USE_DATE_FEATURES']`): parse `format='%m/%d/%Y'` (`errors='coerce'`), buat `order_month`, `order_dayofweek`, `is_weekend`, `order_quarter`, lalu drop kolom tanggal mentah `order_date`.
  - Opsi fitur tambahan dari EDA (dikendalikan `CONFIG`, uji & catat apakah membantu): mis. `has_certification` dari `product_certification`, `origin_prefix` dari `origin_zone_code`, rasio/interaksi bisnis seperti `warehouse_processing_hours / (promised_delivery_days * 24 + 1)`.
  - Drop kolom yang tidak relevan/bocor sesuai `CONFIG['DROP_COLS_PREPROCESS']` (`order_id`, `return_reason`, dan keputusan final untuk `product_certification`, `origin_zone_code`, serta dokumentasi alasan keep/drop `survey_satisfaction_score` & `delivery_status`).
- [ ] **4.2 Penanganan duplikasi (SEBELUM split!):**
  - Drop duplikat mengabaikan `order_id` (`keep='first'`), laporkan jumlah baris sebelum (25.000) dan sesudah deduplikasi (~19.158; verifikasi juga apakah ada duplikat tambahan yang muncul setelah normalisasi string/placeholder!).
  - Jelaskan secara transparan di markdown: kita tetap menggunakan `test_size=CONFIG['TEST_SIZE']` dan `random_state=CONFIG['RANDOM_STATE']` yang sama, namun jumlah sampel berubah karena duplikat wajib dibersihkan sebelum split guna mencegah kebocoran pasangan identik antara data latih dan data uji. (Opsional: catat juga ukuran train/test di kedua skenario dalam tabel metadata.)
- [ ] **4.3 Tetapkan kembali `X_clean`, `y_clean`, dan lakukan Train-Test Split Stratified:**
  - `train_test_split(X_clean, y_clean, test_size=CONFIG['TEST_SIZE'], stratify=y_clean, random_state=CONFIG['RANDOM_STATE'])`.
  - Verifikasi 0 duplikat antar `X_train` dan `X_test`.
- [ ] **4.4 Bangun *stateful preprocessing pipeline* anti-leakage (`ColumnTransformer` + `Pipeline` / `imblearn.pipeline.Pipeline`):**
  - **Fitur Numerik:** `SimpleImputer(strategy='median')` → penanganan outlier ekstrem (mis. clipping batas persentil/IQR yang di-*fit* **hanya** di `X_train`, e.g., `warehouse_processing_hours` max 4989 & `product_weight_kg` max 292.6 — jika memakai custom transformer, tempatkan di `src/preprocessing.py`) → `RobustScaler()` atau `StandardScaler()` (sesuai `CONFIG`).
  - **Fitur Kategorikal Ordinal:** `SimpleImputer(strategy='most_frequent')` → `OrdinalEncoder` dengan urutan bisnis eksplisit (`order_value_band`: `['10-49', '50-99', '100-499', '500-999', '1000+']`, `order_priority`: `['low', 'normal', 'high', 'urgent']`, `package_size`: `['small', 'medium', 'large', 'oversized']`) dan `handle_unknown='use_encoded_value', unknown_value=-1`.
  - **Fitur Kategorikal Nominal:** `SimpleImputer(strategy='most_frequent')` (atau `fill_value='missing'` untuk mempertahankan informasi missingness — uji/dokumentasikan!) → `OneHotEncoder(handle_unknown='ignore', sparse_output=False, min_frequency=...)` (membantu menangani kategori langka seperti `failed delivery` 4 baris & kota kecil `customer_city`; `sparse_output=False` wajib agar kompatibel dengan `GaussianNB` di dalam `VotingClassifier` — pastikan jumlah kolom tetap ringan agar memori aman).
  - **Penanganan Imbalance (hanya pada data latih!):** Bandingkan/pilih salah satu lewat `CONFIG['IMBALANCE_STRATEGY']`: `'none'` + *threshold tuning* (paling konsisten untuk `VotingClassifier` karena `GaussianNB` tidak mendukung `class_weight`), `SMOTE` di dalam `imblearn.pipeline.Pipeline` (sehingga hanya diterapkan pada fold latih di CV dan berlaku merata untuk semua estimator termasuk `GaussianNB`!), atau `class_weight='balanced'` (hanya untuk `LogisticRegression` & `RandomForestClassifier` — jangan dicampur ke `VotingClassifier` dengan `GaussianNB` tanpa kalibrasi/penjelasan).
- [ ] **4.5 Verifikasi zero data leakage & sanity check pipeline:**
  - Pastikan semua imputer/scaler/encoder/outlier-capper/resampler hanya di-*fit* pada `X_train`.
  - Uji `transform` pada 5 baris `X_test` tanpa `NaN`/`inf` dan cek dimensi fitur hasil transformasi.
- [ ] **4.6 Latih & evaluasi ulang 3 model (tanpa tuning hyperparameter):**
  - Gunakan 3 kategori model yang **sama** dengan Section 2 (kini terbungkus penuh dalam `Pipeline(preprocessor, model)`).
  - Evaluasi menggunakan `evaluate_model(...)` (Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC, Confusion Matrix).
  - Catat pula skor train vs test untuk mendeteksi overfitting/underfitting (terutama pada `RandomForest` & `DecisionTree`).

### Fase 5 — Notebook Section 4: Hyperparameter Tuning
- [ ] **5.1 Tentukan strategi CV & metrik optimasi:**
  - Gunakan `StratifiedKFold(n_splits=CONFIG['CV_FOLDS'], shuffle=True, random_state=CONFIG['RANDOM_STATE'])`.
  - Metrik utama: `scoring=CONFIG['PRIMARY_METRIC']` (`'f1'`), dengan `refit='f1'` (bisa pakai multi-metric scoring `['f1', 'roc_auc', 'precision', 'recall', 'accuracy']` agar distribusi skor CV lengkap terlihat!).
  - Catatan penting: pastikan tuning dijalankan pada **full `Pipeline`** (termasuk resampler bila ada) sehingga tidak terjadi leakage antar fold CV!
- [ ] **5.2 Susun ruang pencarian hyperparameter (`CONFIG['PARAM_GRIDS']`) yang realistis:**
  - **Model Konvensional (`LogisticRegression`):** `C`, `solver`, `class_weight` (dan `penalty` sesuai `solver`).
  - **Ensemble Bagging (`RandomForestClassifier`):** `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `class_weight`.
  - **Ensemble Voting (`VotingClassifier`, `voting='soft'`):** bobot `weights` (misal `[1, 1, 1]`, `[2, 1, 1]`, `[2, 2, 1]`, `[3, 2, 1]`), serta hyperparameter utama tiap sub-estimator (`lr__C`, `dt__max_depth` dibatasi misal `[4, 6, 8, 10]` agar probabilitas tidak ekstrem, `dt__min_samples_leaf`, `gnb__var_smoothing`) dengan runtime terkontrol.
  - Gunakan `GridSearchCV` atau `RandomizedSearchCV` (dengan `n_iter` & `random_state` tetap, `n_jobs=-1`) sesuai ukuran ruang pencarian.
- [ ] **5.3 Eksekusi tuning untuk ketiga model:**
  - Simpan & tampilkan `best_params_`, `best_score_` (mean ± std CV F1), waktu tuning, dan top-5 kombinasi dari `cv_results_` untuk masing-masing model.
- [ ] **5.4 Refit / peroleh `best_estimator_` & evaluasi di test set:**
  - Karena `refit=True`, `best_estimator_` sudah terlatih ulang pada seluruh `X_train`.
  - Evaluasi ketiga model tuned menggunakan `evaluate_model(...)` pada `X_test`, termasuk Confusion Matrix & perbandingan Train CV vs Test Score (deteksi overfitting).
  - **(Opsional nilai tambah — tidak mengubah tabel 9 model utama):** Lakukan *threshold tuning* (kurva Precision-Recall / F1 vs threshold) khusus untuk model terbaik yang mendukung `predict_proba`, laporkan threshold optimal secara terpisah dari metrik default `0.5`.

### Fase 6 — Notebook Section 5: Perbandingan, Analisis, & Interpretasi Model
- [ ] **6.1 Tabel Perbandingan 9 Model (Wajib: tepat 3 kategori × 3 skenario):**
  - Kolom: `Kategori`, `Model`, `Skenario` (`Direct`, `Preprocessing`, `Tuned`), `Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, `PR-AUC`, `Train F1` (atau `CV F1`).
  - Highlight model terbaik & simpan tabel ke `reports/model_comparison.csv`.
- [ ] **6.2 Visualisasi perbandingan:**
  - Grouped bar chart perbandingan `F1-Score`, `Precision`, `Recall`, `Accuracy` untuk 9 model.
  - Plot kurva ROC & Precision-Recall untuk ketiga model `Tuned` (dan/atau `Preprocessing`) pada data uji.
  - Grid Confusion Matrix (3×3) untuk ringkasan visual seluruh 9 model.
- [ ] **6.3 Analisis pengaruh preprocessing & hyperparameter tuning:**
  - Hitung delta metrik (`Preprocessing - Direct` dan `Tuned - Preprocessing`) untuk tiap kategori model.
  - **Analisis wajib yang tajam:** Jelaskan jika skor `Direct` tampak jauh lebih tinggi daripada `Preprocessing` — buktikan bahwa itu efek *data leakage* (`return_reason` & duplikat), **bukan** penurunan kualitas model.
  - *(Opsional bernilai tambah, terpisah dari tabel 9 model utama):* Jalankan 1 eksperimen *ablation* kecil (model `Preprocessing` **dengan** vs **tanpa** `return_reason`, atau **dengan** vs **tanpa** deduplikasi, atau **dengan** vs **tanpa** `survey_satisfaction_score`) untuk membuktikan hipotesis secara kuantitatif!
- [ ] **6.4 Penetapan Model Terbaik & Alasan Pemilihan:**
  - Pilih model terbaik dari skenario `Preprocessing`/`Tuned` (bukan `Direct` yang bocor!) berdasarkan `F1-Score` (pertimbangkan juga `Recall` vs `Precision` dari sudut pandang biaya bisnis: retur terlewat [FN] vs investigasi salah sasaran [FP], serta stabilitas CV dan kecepatan inferensi).
  - Tetapkan melalui logika otomatis + dukungan override `CONFIG['FORCE_BEST_MODEL']`.
- [ ] **6.5 Interpretasi Model Terbaik:**
  - Hitung **feature importance** (`feature_importances_` / koefisien absolut jika linear / **permutation importance** pada `X_test` — permutation importance direkomendasikan karena lebih objektif dan berlaku untuk `VotingClassifier`!).
  - Visualisasikan top 15–20 fitur paling berpengaruh beserta arah/penjelasan bisnisnya (misal mengapa `delivery_status=delayed`, `support_contact_count`, `customer_rating`, dsb. mendorong risiko retur).
  - Rekomendasi bisnis konkret yang dapat ditindaklanjuti perusahaan e-commerce berdasarkan temuan fitur utama.
  - Analisis error singkat: cek contoh/pola kesalahan False Positive & False Negative utama.

### Fase 7 — Notebook Section 6: Ekspor Artefak untuk Deployment
- [ ] **7.1 Export Full Pipeline Model Terbaik:**
  - Pastikan objek yang disimpan (`models/best_model.joblib`) mencakup **seluruh preprocessing stateful + estimator terbaik** dalam satu `Pipeline` (jika menggunakan `imblearn`, perhatikan `predict()` tidak menjalankan step resampling).
  - Jika menggunakan custom transformer/cleaner, pastikan modul `src/preprocessing.py` diimpor (bukan didefinisikan inline di notebook).
- [ ] **7.2 Export Metadata (`models/model_metadata.json`):**
  - Nama model, kategori, skenario, tanggal training, versi Python & `scikit-learn`/`pandas`/`numpy`/`joblib`, `random_state`.
  - Daftar kolom input mentah yang diharapkan `pipeline.predict(df)` beserta tipe data, rentang/nilai kategori valid dari `X_train` (untuk mengisi dropdown/slider Streamlit secara akurat!), dan nilai default median/modus.
  - Tabel ringkasan metrik 9 model (atau path ke `reports/model_comparison.csv`), threshold prediksi, dan top-15 feature importance untuk ditampilkan di tab visualisasi Streamlit.
- [ ] **7.3 Export ringkasan visualisasi/statistik agregat untuk Streamlit (`reports/`):**
  - Simpan ringkasan agregat kecil (tanpa membocorkan data mentah CSV): distribusi target, top missing values, perbandingan 9 model, feature importance, dan koordinat confusion matrix terbaik (atau PNG rapi di `reports/`).
- [ ] **7.4 Smoke Test Reload Pipeline:**
  - Di sel terakhir notebook, **load kembali** `models/best_model.joblib` dari disk, jalankan prediksi pada sampel `X_test` (termasuk 1 kasus fitur missing/kategori belum dikenal/`unknown`), dan pastikan hasil identik dengan model di memori.
- [ ] **7.5 Verifikasi Eksekusi Penuh Notebook:**
  - Jalankan `Restart & Run All` (atau `jupyter nbconvert --to notebook --execute --inplace ecommerce_return.ipynb`) dan pastikan 0 error serta semua output/chart tampil rapi.

### Fase 8 — Pengembangan Aplikasi Streamlit & Verifikasi Lokal
- [ ] **8.1 Bangun `app.py` (desain rapi, responsif, bahasa Indonesia):**
  - Cache pemuatan model (`@st.cache_resource`) dan metadata/ringkasan (`@st.cache_data`).
  - **Tab/Halaman Prediksi:**
    - Form input fitur **persis** sesuai fitur yang digunakan `best_model` (gunakan dropdown untuk kategorikal dari `model_metadata.json`, number_input/slider dengan batas logis untuk numerik, date_input jika fitur tanggal dipakai).
    - **Tidak** meminta input `order_id` maupun fitur leakage (`return_reason`).
    - Tombol **preset contoh** ("Contoh Risiko Rendah" & "Contoh Risiko Tinggi") agar mudah didemokan penguji/recruiter.
    - Proses prediksi menggunakan fungsi pembersihan bersama (jika ada, dari `src/preprocessing.py`) → `pipeline.predict` & `pipeline.predict_proba` (jika didukung).
    - Tampilan hasil prediksi jelas: status (`Berpotensi Retur` / `Tidak Berpotensi Retur`), probabilitas risiko + visualisasi gauge/progress bar, serta penjelasan singkat & rekomendasi tindakan bisnis.
  - **Tab/Halaman Ringkasan Model & Insight:**
    - Penjelasan fitur & tujuan proyek.
    - Tabel perbandingan 9 model & grafik dari `reports/model_comparison.csv`.
    - Confusion matrix model terbaik & top feature importance + insight bisnis.
  - Validasi input & penanganan error ramah pengguna (misal jika file model tidak ditemukan).
  - Tambahkan fitur opsional bernilai tambah bila waktu memungkinkan: upload CSV untuk **batch prediction** + download hasil prediksi.
- [ ] **8.2 Siapkan `requirements.txt`:**
  - Pin versi paket sesuai environment training (terutama `scikit-learn`, `joblib`, `pandas`, `numpy`, `imbalanced-learn` jika dipakai di pipeline) agar tidak terjadi error kompatibilitas unpickle di Streamlit Cloud.
  - Sertakan hanya paket runtime yang benar-benar dipakai `app.py` + `src/` (hindari paket berat notebook yang tidak perlu seperti `jupyter`/`nbconvert`).
- [ ] **8.3 Siapkan `README.md`:**
  - Ringkasan masalah, temuan kualitas data utama, metodologi 9 model, tabel hasil & model terbaik, cara menjalankan notebook & aplikasi Streamlit secara lokal, serta tautan aplikasi Streamlit Cloud (placeholder sampai deploy selesai).
- [ ] **8.4 Uji Lokal Menyeluruh:**
  - Jalankan `streamlit run app.py` secara lokal dan verifikasi tidak ada exception.
  - Uji prediksi manual untuk minimal: (a) kasus risiko rendah, (b) kasus risiko tinggi, (c) kasus batas/nilai ekstrem atau kategori jarang, (d) batch upload (jika diimplementasikan).

### Fase 9 — GitHub & Deployment ke Streamlit Cloud
- [ ] **9.1 Audit file sebelum commit git:**
  - Pastikan tidak ada credential/secret, tidak ada `.ipynb_checkpoints/`, dan `dataset/` tetap ter-ignore (kecuali ada alasan khusus; untuk proyek ini cukup simpan artefak kecil `models/` & `reports/`).
  - Pastikan ukuran `models/best_model.joblib` wajar untuk GitHub (< 100 MB; jika Random Forest terlalu besar karena `n_estimators`/`max_depth` tinggi, gunakan kompresi `joblib.dump(..., compress=3)` dan cek ukuran file).
  - Pastikan `src/preprocessing.py` (jika dibuat), `app.py`, `ecommerce_return.ipynb`, `models/`, `reports/`, `requirements.txt`, `README.md`, dan `.gitignore` semuanya siap di-commit.
- [ ] **9.2 Commit & push ke repositori GitHub:**
  - Buat commit yang rapi dan push ke branch `main`. *(Jika agent tidak punya akses kredensial/remote GitHub, stop dan berikan perintah tepat untuk dijalankan pengguna.)*
- [ ] **9.3 Deploy di Streamlit Cloud:**
  - Hubungkan repositori GitHub ke Streamlit Community Cloud (`share.streamlit.io`), pilih branch `main`, main file path `app.py`, dan pastikan versi Python sesuai kompatibilitas paket di `requirements.txt` (catatan: hindari Python terlalu baru seperti 3.15 jika wheel paket ML belum tersedia di Streamlit Cloud — pilih Python 3.11/3.12 di pengaturan lanjutan Streamlit Cloud bila perlu, dan selaraskan versi `scikit-learn`!).
- [ ] **9.4 Verifikasi Publik:**
  - Pastikan aplikasi publik terbuka tanpa error build/unpickle, jalankan 1–2 tes prediksi langsung di URL publik, lalu perbarui URL publik di `README.md`.

---

## 5. Daftar Poin yang Mungkin Perlu Konfirmasi Pengguna

Agent berikutnya sebaiknya tetap melanjutkan dengan default yang masuk akal, tetapi tandai poin-poin berikut agar mudah diubah pengguna di `CONFIG`:

1. **Pilihan 3 model spesifik (Sudah Ditetapkan):**
   - Konvensional: `LogisticRegression`
   - Ensemble Bagging: `RandomForestClassifier`
   - Ensemble Voting (`soft`): `VotingClassifier(LogisticRegression + DecisionTreeClassifier + GaussianNB)`
2. **Keputusan atas `survey_satisfaction_score` & `delivery_status`:** apakah keduanya diasumsikan sudah tersedia saat prediksi dilakukan di produksi, atau perlu di-drop demi skenario *pre-delivery* yang lebih realistis? (Default: evaluasi dulu korelasinya di EDA, buat flag di `CONFIG['DROP_COLS_PREPROCESS']`.)
3. **Strategi penanganan imbalance:** `class_weight='balanced'` (untuk LR & RF) vs `SMOTE` (berlaku merata termasuk untuk `GaussianNB` di dalam `VotingClassifier`) vs tanpa resampling + *threshold tuning* (default: mudah diganti di `CONFIG`; untuk `VotingClassifier` hindari mencampur `class_weight` karena `GaussianNB` tidak mendukungnya).
4. **Target metrik bisnis utama:** apakah mengutamakan `F1-Score` (seimbang), `Recall` (meminimalkan retur yang lolos), atau `Precision` (meminimalkan false alarm)? (Default: `F1-Score` sesuai penugasan.)
5. **Repo GitHub & akun Streamlit Cloud:** URL repositori tujuan dan preferensi publikasi.
6. **File `models/` besar:** jika `RandomForest` menghasilkan file `.joblib` besar (> 50–100 MB), gunakan `compress=3` atau batasi `max_depth`/`min_samples_leaf` agar aman di GitHub dan cepat dimuat Streamlit Cloud.
