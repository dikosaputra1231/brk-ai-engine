# Training dan evaluasi AI

Gunakan folder ini untuk kode preprocessing, training intent, pembuatan indeks, dan evaluasi. Simpan hasil training serta indeks lokal di `../model_assets/`. Simpan versi data, model, dan konfigurasi bersama hasil evaluasi agar percobaan bisa diulang.

1. Dengan DS, siapkan dataset pertanyaan berlabel. Periksa keseimbangan kelas dan pisahkan train, validation, dan test berdasarkan kelompok parafrasa agar variasi pertanyaan yang hampir sama berada dalam satu split. `../data/samples/intent_examples.csv` berisi satu contoh per label untuk format data dan uji coba pipeline.
2. Bandingkan TF-IDF + Logistic Regression dan TF-IDF + LinearSVC pada validation set yang sama. Fit TF-IDF hanya pada training set. Catat accuracy, macro-F1, dan alasan pemilihan. Gunakan test set tersisih untuk evaluasi model terpilih.
3. Susun pertanyaan uji katalog dan FAQ dengan `source_id` acuan. Ukur Hit@3, lalu nilai apakah jawaban relevan dan setiap fakta didukung sumber. Tambahkan skenario informasi yang tidak tersedia dan pertanyaan di luar konteks.

## Coba baseline di Windows

Dari root workspace, jalankan di PowerShell. Jika `.venv` sudah dibuat saat mencoba FastAPI, mulai dari perintah instalasi.

```powershell
py -3.13 -m venv .\ai_engine\.venv
.\ai_engine\.venv\Scripts\python.exe -m pip install -r .\ai_engine\research\requirements.txt
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.train_intent `
    --train .\ai_engine\data\samples\intent_examples.csv `
    --predict 'Ada kebaya warna biru?' `
    --output .\ai_engine\model_assets\intent_demo.joblib
```

Skrip membaca kolom `text` dan `intent`, mengubah teks menjadi fitur TF-IDF dari satu atau dua kata berurutan, lalu melatih Logistic Regression. `--predict` menampilkan satu label dan `--output` menyimpan TF-IDF serta classifier dalam satu pipeline. Dengan empat baris contoh, hasil ini hanya membuktikan mekanisme training dan prediksi.

Setelah data berlabel ditinjau, simpan data kerja terpisah, misalnya di `ai_engine/data/local/intent_train.csv` dan `ai_engine/data/local/intent_validation.csv`. Gunakan kolom `question_id,text,intent`. Kolom opsional `paraphrase_group` menyimpan ID kelompok yang ditetapkan saat meninjau pertanyaan mirip. Jika dipakai, pertahankan ID kelompok yang sama di seluruh dataset sebelum membagi data.

```powershell
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.train_intent `
    --train .\ai_engine\data\local\intent_train.csv `
    --validation .\ai_engine\data\local\intent_validation.csv `
    --output .\ai_engine\model_assets\intent_baseline.joblib
```

Laporan validasi menampilkan accuracy, macro-F1, dan hasil per label. Skrip menolak ID, teks yang sama, atau ID kelompok parafrasa yang muncul di kedua split. Tinjau kemiripan kalimat secara manual dan usahakan agar data validasi mencakup keempat label. Gunakan data validasi yang sama saat menambahkan LinearSVC. Simpan daftar sumber, versi dataset, versi Python dan dependensi, serta hasil perbandingan di [README AI Engine](../README.md).

## Baseline pada dataset sintetis v1

[Dataset intent sintetis v1](../data/intent/intent_synthetic_v1.csv) disusun secara sintetis oleh tim berdasarkan use case dan empat label di Project Plan. Gunakan satu maksud utama per contoh. Pertanyaan tentang harga, stok, atau kebijakan toko hanya melatih pengenalan maksud pengguna. Isi jawabannya tetap mengikuti data katalog dan FAQ yang tersedia. Dataset ini ditinjau bersama tim DS sebelum digabungkan menjadi data final capstone.

| Kolom | Isi |
| --- | --- |
| `question_id` | ID unik pertanyaan. |
| `text` | Kalimat pengguna dalam bahasa Indonesia. |
| `intent` | Salah satu dari `product_search`, `product_detail`, `purchase_faq`, atau `out_of_scope`. |
| `paraphrase_group` | ID kelompok contoh yang menanyakan hal serupa. Satu kelompok berada dalam satu split. |
| `split` | `train`, `validation`, atau `test`. Kolom ini diperlukan saat memakai satu CSV dengan `--dataset`. |
| `data_origin` | Penanda asal data. Seluruh baris v1 bernilai `synthetic`. |

Dataset memuat 200 pertanyaan, 50 per intent. Setiap intent memiliki 10 kelompok dengan lima pertanyaan per kelompok. Pembagian berdasarkan kelompok menghasilkan 120 pertanyaan latih, 40 validasi, dan 40 uji. Pada eksperimen ini, TF-IDF dan Logistic Regression di-fit pada data latih. Data validasi berisi delapan kelompok, dan split uji disimpan untuk evaluasi akhir setelah pemilihan model.

Jalankan dari root workspace setelah dependensi training terpasang.

```powershell
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.train_intent `
    --dataset .\ai_engine\data\intent\intent_synthetic_v1.csv `
    --predict 'Ada atasan warna marun untuk pesta?' `
    --output .\ai_engine\model_assets\intent_baseline_synthetic.joblib
```

### Hasil validasi 5 Desember 2026

| Model | Accuracy | Macro-F1 | Data validasi |
| --- | ---: | ---: | ---: |
| TF-IDF kata 1–2 + Logistic Regression | 0,700 | 0,609 | 40 |

| Intent | Precision | Recall | F1 | Terklasifikasi benar |
| --- | ---: | ---: | ---: | ---: |
| `product_search` | 0,750 | 0,900 | 0,818 | 9/10 |
| `product_detail` | 0,769 | 1,000 | 0,870 | 10/10 |
| `purchase_faq` | 0,643 | 0,900 | 0,750 | 9/10 |
| `out_of_scope` | 0,000 | 0,000 | 0,000 | 0/10 |

Dua topik di luar konteks yang disisihkan untuk validasi adalah deposito dan luas segitiga. Kesepuluh pertanyaan dari kedua topik itu diprediksi sebagai salah satu intent toko. Ini menunjukkan kegagalan baseline mengenali dua topik baru tersebut. Untuk iterasi berikutnya, tinjau keragaman label itu bersama DS dan bandingkan LinearSVC pada split validasi yang sama. Hasil di atas terbatas pada pertanyaan sintetis dan delapan kelompok validasi.

Eksperimen dijalankan dengan Python 3.13.0, scikit-learn 1.8.0, dan joblib 1.5.3. SHA-256 dataset `6a0b040ddffceb69a2b9490a25e13937c69363e7d7f247069dc5ec97841f06df`.

---

## Iterasi v2: Integrasi Dataset DS, Penanganan Imbalance, dan Perbandingan 2 Model

Pada iterasi v2, data bersih dari tim Data Science disalin ke `ai_engine/data/local/` (tanpa mengubah file asli di root workspace) dan digabungkan dengan `intent_synthetic_v1.csv` menjadi [intent_dataset_v2.csv](../data/intent/intent_dataset_v2.csv) melalui skrip [prepare_intent_data.py](prepare_intent_data.py).

### 1. Pemeriksaan Imbalance & Mapping 10 Sub-Intent DS ke 4 Intent Utama

Dataset asli DS (`intent_dataset_full_split.csv`, 100 baris: 64 train / 18 validation / 18 test) menggunakan 10 label granular dengan ketimpangan kelas tinggi (rasio 6,5 : 1, misalnya `tanya_warna` hanya memiliki 2 contoh latih dan 1 contoh validasi, sementara `spesifikasi_produk` memiliki 13 contoh latih). Agar selaras dengan alur routing chatbot di Project Plan dan kontrak API, 10 sub-intent DS dipetakan secara deterministik 1-ke-1 ke 4 intent utama:

| Sub-Intent DS | Intent Utama (Project Plan) | Alur Routing Chatbot |
| --- | --- | --- |
| `rekomendasi_produk`, `rekomendasi_acara` | `product_search` | RAG Katalog (+ FAQ acara) |
| `spesifikasi_produk`, `tanya_bahan`, `tanya_warna`, `panduan_perawatan`, `cek_ukuran` | `product_detail` | Lookup produk `BRK-xxx` / `product_id` + RAG Katalog, FAQ & Size Chart |
| `info_pemesanan`, `cek_harga` | `purchase_faq` | RAG FAQ kebijakan pembelian, PO, harga & pengiriman |
| `out_of_scope` | `out_of_scope` | Penolakan sopan langsung tanpa memanggil Gemini |

### 2. Penanganan Imbalance, Slang Chat, dan Bahasa Inggris (Anti-Leakage)

- **Sinkronisasi split DS terbaru (13 Des 2026):** `intent_dataset_full_split.csv` diperbarui DS menjadi `67 train / 17 validation / 16 test` (`size_chart` 15 baris & `FAQ-007` sinkron), sehingga `intent_dataset_v2.csv` dan `intent_model.joblib` dibangun ulang penuh agar 0% data leakage.
- **Distribusi sebelum augmentasi (DS + v1, `train = 187`):** `product_detail: 59`, `product_search: 45`, `purchase_faq: 42`, `out_of_scope: 41`.
- **Augmentasi khusus `train` (`+103` baris, `ai_aug_v2`):** ditambahkan variasi Indonesia baku, slang chat pelanggan (*"hrg brp min"*, *"bhn apa"*, *"ld 104 uk apa"*), Bahasa Inggris (menyesuaikan `TQ-086`–`TQ-100` dari DS), serta ragam topik `out_of_scope` baru. Distribusi `train` menjadi sangat seimbang (`290` baris: `product_detail: 79`, `out_of_scope: 71`, `product_search: 70`, `purchase_faq: 70` — rasio 1,13 : 1).
- **Anti-leakage terverifikasi:** `validation` (`57` baris = `17` DS murni + `40` v1) dan `test` (`56` baris = `16` DS murni + `40` v1) **tidak berisi satu pun baris augmentasi**, nol duplikasi ID/teks, dan nol tumpang tindih `paraphrase_group` antar split.
- **Preprocessing & fitur ([intent_pipeline.py](../intent_pipeline.py)):** normalisasi singkatan chat ringan (`hrg→harga`, `brp→berapa`, `bhn→bahan`, `uk→ukuran`, `ld→lingkar dada`, `po→preorder`, dll.) tanpa menghapus kata tanya kunci, dipadukan dengan `FeatureUnion` (`Word TF-IDF 1–2` + `Char_wb TF-IDF 3–5`, `sublinear_tf=True`) serta `class_weight="balanced"`.

### 3. Tabel Perbandingan Model pada Validation Set (`v2.1` — Ablasi S1 hingga S5)

Seluruh eksperimen dijalankan dengan [train_and_compare_intent.py](train_and_compare_intent.py) pada validation set yang sama (`n = 57` gabungan, dan subset `n = 17` DS murni).

| Tahap & Kandidat Model | `C` | OOS Thr | Val Gabungan (57) Acc | Val Gabungan (57) Macro-F1 | Val DS Murni (17) Acc | Val DS Murni (17) Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 — TF-IDF Word(1–2) + LogisticRegression (tanpa aug, default) | 1,00 | None | 0,6491 | 0,5591 | 0,5294 | 0,3179 |
| S1 — TF-IDF Word(1–2) + LinearSVC (tanpa aug, default) | 1,00 | None | 0,6491 | 0,5552 | 0,5882 | 0,4375 |
| S2 — + Augmentasi Train + `class_weight="balanced"` (LogReg) | 1,00 | None | 0,7193 | 0,7112 | 0,5294 | 0,5173 |
| S2 — + Augmentasi Train + `class_weight="balanced"` (LinearSVC) | 1,00 | None | 0,7719 | 0,7666 | 0,5882 | 0,5521 |
| S3 — + Slang + Word+Char TF-IDF + Tuned `C` (LogReg) | 0,50 | None | 0,8246 | 0,8223 | 0,6471 | 0,6220 |
| S3 — + Slang + Word+Char TF-IDF + Tuned `C` (LinearSVC) | 0,50 | None | 0,8246 | 0,8207 | 0,6471 | 0,6131 |
| S4 — + Domain-Signal Features + Tuned `C` (LogReg) | 4,00 | None | 0,8246 | 0,8259 | 0,8824 | 0,8810 |
| **S4 — + Domain-Signal Features + Tuned `C` (LinearSVC)** *(Terpilih)* | **2,00** | **None** | **0,8947** | **0,8964** | **0,8824** | **0,8810** |
| S5 — + OOS Confidence Threshold (LogReg) | 4,00 | None | 0,8246 | 0,8259 | 0,8824 | 0,8810 |
| S5 — + OOS Margin Threshold (LinearSVC) | 2,00 | None | 0,8947 | 0,8964 | 0,8824 | 0,8810 |

**Pengaruh teknik peningkatan kinerja (Side Quest):**
- **S1 → S2 (Augmentasi Train + `class_weight="balanced"`):** menaikkan Macro-F1 validation gabungan sebesar **+0,1521** pada LogisticRegression (`0,5591 → 0,7112`) dan **+0,2114** pada LinearSVC (`0,5552 → 0,7666`).
- **S2 → S3 (`SlangNormalizer` + `Word+Char_wb TF-IDF` + tuning `C`):** menaikkan Macro-F1 validation gabungan menjadi `0,8223` (LogReg) dan `0,8207` (LinearSVC).
- **S3 → S4 (`DomainSignalExtractor` — 10 fitur numerik sinyal domain batik/fashion/ukuran/perawatan/transaksi tanpa kata OOS test):** menaikkan Validation DS Murni Macro-F1 sebesar **+0,2679** (`0,6131 → 0,8810`) dan Validation Gabungan Macro-F1 LinearSVC menjadi **0,8964** (recall `out_of_scope` = `100%` / `12/12`).

**Alasan pemilihan model terbaik (`S4_LinearSVC_DomainSignals`, `C=2,00`):**
1. Memperoleh **Validation Gabungan Macro-F1 tertinggi** (`0,8964` vs `0,8259` LogisticRegression) dengan recall `out_of_scope` `1,000` pada validation set.
2. Mencapai **Validation DS Murni Macro-F1 = 0,8810** (`15/17` benar) dan mendukung margin score (`decision_function`) yang ditangani langsung oleh `services/chat.py`.

### 4. Evaluasi Akhir pada Test Set Tersisih (Model Terpilih)

Evaluasi test set dikunci di balik flag `--evaluate-test` dan hanya dijalankan pada model pemenang yang sudah dibekukan (`ai_engine/model_assets/intent_model.joblib`).

| Split Test Tersisih | Jumlah | Accuracy | Macro-F1 | Weighted-F1 | Target (`≥ 0,80`) |
| --- | ---: | ---: | ---: | ---: | :---: |
| **Test Gabungan (DS + v1)** | 56 | **0,9464 (53/56)** | **0,9459** | **0,9458** | **Tercapai** |
| **Test DS Murni (`intent_test.csv`)** | 16 | **0,8750 (14/16)** | **0,8162** | **0,8646** | **Tercapai** |

**Rincian per kelas — Test Gabungan (`n = 56`):**

| Intent | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| `product_search` | 1,000 | 0,846 | **0,917** | 13 |
| `product_detail` | 0,900 | 1,000 | **0,947** | 18 |
| `purchase_faq` | 0,929 | 1,000 | **0,963** | 13 |
| `out_of_scope` | 1,000 | 0,917 | **0,957** | 12 |

**Confusion Matrix — Test Gabungan (`n = 56`, baris = label aktual, kolom = prediksi):**

| Aktual \ Prediksi | `product_search` | `product_detail` | `purchase_faq` | `out_of_scope` |
| --- | ---: | ---: | ---: | ---: |
| `product_search` | 11 | 2 | 0 | 0 |
| `product_detail` | 0 | 18 | 0 | 0 |
| `purchase_faq` | 0 | 0 | 13 | 0 |
| `out_of_scope` | 0 | 0 | 1 | 11 |

**Keterbatasan yang teramati:**
- Performa `out_of_scope` meningkat dari baseline v1 (`F1 = 0,000`) menjadi `F1 = 0,857` (validation) dan **`F1 = 0,957` (`11/12`)** pada test gabungan — termasuk menolak topik benar-benar baru (*jogging/wisata*) tanpa data leakage.
- Satu-satunya kasus OOS yang lolos Lapis 1 pada test (`DS-TQ-082`: *"paket jasa make-up artist pengantin bersama pembelian kebaya"*, karena menyebut kata *"pembelian"* & *"kebaya"*) tetap berhasil ditolak sopan oleh **Lapis 3 (Gemini Prompt Guardrail)** dengan `status="out_of_scope"` dan `references=[]`.

### 5. Reproduksi Eksperimen v2 (Windows PowerShell)

```powershell
# 1. Salin file bersih DS ke ai_engine/data/local/ dan bangun intent_dataset_v2.csv
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.prepare_intent_data

# 2. Latih & bandingkan 2 model pada validation (tanpa menyentuh test set)
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.train_and_compare_intent

# 3. Jalankan evaluasi akhir model pemenang pada test set tersisih
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.train_and_compare_intent --evaluate-test
```

Lingkungan: Python `3.13.0`, scikit-learn `1.9.1`, joblib `1.6.0`. SHA-256 `intent_dataset_v2.csv`: `b3faf16e4deec00e6af6e7621adbf6f8f058b0ede7663d080ec1348eae58510e`. Laporan lengkap tersimpan di `ai_engine/model_assets/intent_comparison_report.json`.

---

## Indeks ChromaDB & Evaluasi Retrieval RAG (`Hit@3`)

Pipeline retrieval dibangun menggunakan [rag_retriever.py](../rag_retriever.py) dan [build_index.py](build_index.py) dengan arsitektur berikut:

- **Embedding model:** mendukung dua backend melalui `EMBEDDING_BACKEND`:
  - **Produksi (`gemini` — default deploy):** `gemini-embedding-001` (`google-genai`, 768-dim, hemat memori **~212 MB RAM** tanpa PyTorch, auto-build indeks ~2 detik saat startup container, dilengkapi fallback leksikal otomatis bila API embedding tidak terjangkau).
  - **Riset lokal (`local` — opsional):** `paraphrase-multilingual-MiniLM-L12-v2` (Sentence Transformers, cosine space, 100% lokal, ~1.191 MB RAM) untuk menjembatani query Bahasa Indonesia baku, slang chat, dan Bahasa Inggris terhadap katalog berbahasa Inggris.
- **Struktur ChromaDB (`ai_engine/model_assets/chroma/`):** 2 koleksi terpisah:
  - `products` (**44 dokumen**, `BRK-001`–`BRK-044`): berasal dari `katalog_produk_clean.json` yang diperkaya sinonim domain ID–EN terverifikasi (mis. *Silk/sutra, Cotton/katun, Dress/gaun, Shawl/syal/selendang*) serta metadata harga, bahan, kategori, dan status Pre-Order.
  - `faqs` (**32 dokumen**, `FAQ-001`–`FAQ-032`): berasal dari `faq_clean.json`, dengan tabel **Size Chart lengkap** (12 baris `size_chart_clean.json` + `Women 3L` & `All Size` dari Excel asli) digabungkan ke dalam konteks `FAQ-007` sehingga `source_id` tetap konsisten dengan `rag_golden_eval` dan kontrak API FS.
- **Hybrid Intent-Aware Retrieval:** menggabungkan normalisasi slang (`normalize_chat_text`), exact lookup untuk `product_id` / kode `BRK-\d+` dalam pesan, pencarian multi-source pada kedua koleksi (`products` + `faqs`) dengan prioritas ringan sesuai intent, serta bonus overlap leksikal ringan.

### Hasil Evaluasi Retrieval (`evaluate_retrieval.py`)

Dievaluasi terhadap [rag_golden_eval_full.json](../data/local/rag_golden_eval_full.json) (**85 in-scope + 15 OOS**) dan [rag_golden_eval_test.json](../data/local/rag_golden_eval_test.json) (**14 in-scope + 2 OOS**) menggunakan model intent pemenang (`intent_model.joblib`) dan `data/knowledge/` resmi DS (`size_chart_clean.json` 15 baris + `FAQ-007` sinkron).

#### A. Backend Produksi (`gemini-embedding-001`, 768-dim)

| Dataset Uji | Metrik | Hasil | Target Project Plan | Status |
| --- | --- | ---: | :---: | :---: |
| **RAG Golden Full** (`n = 85` in-scope) | **Overall Hit@3** | **1,0000 (85/85)** | ≥ 0,85 | **Tercapai** |
| **RAG Golden Full** (`n = 85` in-scope) | Overall Hit@5 | 1,0000 (85/85) | — | — |
| **RAG Golden Full** (`n = 85` in-scope) | MRR@3 / Recall@3 | 0,9922 / 0,7461 | — | — |
| **RAG Golden Full** — Product-targeted (`n = 69`) | Product Hit@3 | 0,8696 (60/69) | — | — |
| **RAG Golden Full** — FAQ-targeted (`n = 64`) | FAQ Hit@3 | 0,9844 (63/64) | — | — |
| **RAG Golden Test (Held-Out)** (`n = 14` in-scope) | **Overall Hit@3** | **1,0000 (14/14)** | ≥ 0,85 | **Tercapai** |
| **RAG Golden Test (Held-Out)** (`n = 14` in-scope) | MRR@3 | 1,0000 | — | — |

#### B. Pembanding Mode Riset Lokal (`paraphrase-multilingual-MiniLM-L12-v2`)

| Dataset Uji | Metrik | Hasil | Target Project Plan | Status |
| --- | --- | ---: | :---: | :---: |
| **RAG Golden Full** (`n = 85` in-scope) | **Overall Hit@3** | **0,9529 (81/85)** | ≥ 0,85 | **Tercapai** |
| **RAG Golden Full** (`n = 85` in-scope) | Overall Hit@5 | 0,9765 (83/85) | — | — |
| **RAG Golden Full** (`n = 85` in-scope) | MRR@3 / Recall@3 | 0,8784 / 0,6006 | — | — |
| **RAG Golden Full** — Product-targeted (`n = 69`) | Product Hit@3 | 0,7391 (51/69) | — | — |
| **RAG Golden Full** — FAQ-targeted (`n = 64`) | FAQ Hit@3 | 0,8281 (53/64) | — | — |
| **RAG Golden Test (Held-Out)** (`n = 14` in-scope) | **Overall Hit@3** | **0,9286 (13/14)** | ≥ 0,85 | **Tercapai** |
| **RAG Golden Test (Held-Out)** (`n = 14` in-scope) | MRR@3 / Recall@3 | 0,8929 / 0,6310 | — | — |
| **RAG Golden Test** — Product-targeted (`n = 11`) | Product Hit@3 | 0,7273 (8/11) | — | — |
| **RAG Golden Test** — FAQ-targeted (`n = 9`) | FAQ Hit@3 | 0,8889 (8/9) | — | — |

### Kalibrasi Out-of-Scope (3 Lapis Pengaman)

- **Lapis 1 (Intent Classifier):** berhasil langsung menolak **14/15** pertanyaan OOS pada Golden Full dan **2/2** pada Golden Test sebelum memanggil ChromaDB/Gemini.
- **Lapis 2 (Ambang Similarity ChromaDB):** terkalibrasi per backend — `< 0,62` untuk produksi `gemini-embedding-001` (rentang in-scope `0,6580–0,8589`, 0 false reject pada 85 kueri) dan `< 0,35` untuk mode lokal `MiniLM-L12-v2` (rentang in-scope `0,3283–0,8889`, menangkap topik benar-benar asing seperti matematika/olahraga/IT).
- **Lapis 3 (Guardrail Prompt Gemini):** 1 kasus OOS yang lolos Lapis 1 & 2 (`TQ-084`: *"restoran bernuansa batik"*, similarity `0,581` karena menyebut kata *"batik"*) ditangani oleh instruksi grounding ketat pada prompt Gemini agar menolak pertanyaan di luar layanan toko.
- **Keterbatasan retrieval:** 3 dari 4 miss @3 (`TQ-062`, `TQ-067`, `TQ-069`) melibatkan filter numerik gabungan (mis. *harga di bawah Rp350 ribu / Rp4 juta* + *bahan* + *status ready stock*), karena pencarian vektor tidak melakukan kalkulasi numerik eksplisit. Metadata terstruktur (`harga_min`, `harga_max`, `is_preorder`, `bahan_utama`) sudah tersimpan di ChromaDB untuk dukungan filter metadata bila diperlukan.

### Reproduksi Indexing & Benchmark Retrieval (Windows PowerShell)

```powershell
# 1. Pasang seluruh dependensi serving & RAG
.\ai_engine\.venv\Scripts\python.exe -m pip install -r .\ai_engine\requirements.txt

# 2. Bangun ulang indeks ChromaDB persisten
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.build_index

# 3. Jalankan benchmark Hit@3 dan kalibrasi OOS
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.evaluate_retrieval
```

Lingkungan: Python `3.13.0`, `chromadb 1.5.9`, `sentence-transformers 5.7.0`, `torch 2.15.0`. Laporan JSON lengkap tersimpan di `ai_engine/model_assets/rag_retrieval_report.json`.

---

## Evaluasi End-to-End Chatbot (FastAPI + ChromaDB + Gemini API Nyata)

Pengujian end-to-end dijalankan langsung melalui `FastAPI TestClient` (`POST /api/v1/chat`, `GET /health`, `/docs`) menggunakan model generatif nyata **`gemini-3.5-flash-lite`** (`google-genai 1.75.0`, Structured JSON Output + System Prompt Few-Shot + timeout 15 detik).

### 1. Uji Kontrak API, Validasi Input & Simulasi Kegagalan (`test_api_contract.py`)

Hasil: **18/18 PASS** (laporan di `ai_engine/model_assets/api_contract_test_report.json`):
- `GET /`, `GET /health` (`status: "ok"`, `mode: "model"`, `ready: true`, `products_indexed: 44`, `faqs_indexed: 32`, `gemini_configured: true`), `/docs`, & `/openapi.json` aktif (`HTTP 200`).
- 6 skenario input tidak valid ditolak (`HTTP 422`), `BRK-999` → `status: "no_data"`, dan proteksi opsional `X-API-Key` lulus (`401`/`401`/`200`).
- Simulasi kegagalan Gemini (`GEMINI_TIMEOUT`, `GEMINI_QUOTA_EXCEEDED`, `GEMINI_PROVIDER_ERROR`) seluruhnya menghasilkan `HTTP 200`, `status: "service_degraded"`, dan fallback lokal ChromaDB.
- 10 pertanyaan `out_of_scope` ditolak sopan dengan `references: []`, dan 3 panggilan Gemini nyata lulus (`status: "ok"`).

### 2. Evaluasi End-to-End Jawaban Nyata (`evaluate_e2e_chatbot.py`)

#### A. Evaluasi Penuh 60 Skenario (`--count 40`, Produksi `gemini-embedding-001` + `gemini-3.5-flash-lite`)

Dijalankan pada **40 skenario Golden berimbang** (20 produk + 20 FAQ) dari `rag_golden_eval_full.json`, ditambah **10 skenario `no_data`** dan **10 skenario `out_of_scope`** (laporan lengkap di `ai_engine/model_assets/e2e_chatbot_report.json`):

| Kelompok Uji | Metrik | Hasil | Catatan |
| --- | --- | :---: | --- |
| **Golden Berimbang** (`n = 40`: 20 produk + 20 FAQ) | **Reference Hit Rate** | **38/40 (95,0%)** | Referensi tepat pada jawaban maupun fallback |
| **Golden Berimbang** (`n = 40`) | **Full Pass (`status="ok"` + Ref Hit)** | **34/40 (85,0%)** | Memenuhi target Project Plan ≥ 34/40; 4 kasus terkena transient 503 Free Tier (tetap aman via fallback `service_degraded` dengan Top-3 referensi tepat; auto-retry 1x untuk 5xx diterapkan) |
| **Golden Berimbang** (`n = 40`) | Hallucinated `source_id` | **0** | Seluruh `references` terverifikasi terhadap ChromaDB |
| **10 Skenario `no_data`** | Penanganan aman tanpa mengarang | **10/10 (100%)** | 8 `status="no_data"` + 2 `status="out_of_scope"` (cabang/promo) |
| **10 Skenario `out_of_scope`** | Penolakan sopan (`references=[]`) | **10/10 (100%)** | Seluruhnya **10/10 ditolak di Lapis 1** (Intent Model `4–12 ms`, **0 panggilan Gemini**) |

#### B. Evaluasi Held-Out Golden Test (`16` Skenario + 10 `no_data` + 10 OOS)

Dijalankan pada 16 skenario held-out [rag_golden_eval_test.json](../data/local/rag_golden_eval_test.json) terbaru (`14` in-scope + `2` OOS), ditambah **10 skenario `no_data`** dan **10 skenario `out_of_scope`**:

| Kelompok Uji | Metrik | Hasil | Catatan |
| --- | --- | :---: | --- |
| **Golden Test In-Scope** (`n = 14`) | **Reference Hit Rate** | **12/14 (85,71%)** | Seluruh referensi yang dikembalikan 100% terverifikasi |
| **Golden Test In-Scope** (`n = 14`) | Hallucinated `source_id` | **0** | Seluruh `references` terverifikasi terhadap ChromaDB |
| **Golden Test In-Scope** (`n = 14`) | Status `ok` | **13/14** | 1 skenario (`TQ-100`) berstatus `no_data` konservatif |
| **Golden Test OOS** (`n = 2`) | Penolakan sopan (`references=[]`) | **2/2 (100%)** | `TQ-078` ditolak Lapis 1 (8 ms); `TQ-082` (*jasa MUA*) ditolak Lapis 3 Gemini Guardrail (1426 ms) |
| **10 Skenario `no_data`** | Penanganan aman tanpa mengarang | **10/10 (100%)** | 8 `status="no_data"` + 2 `status="out_of_scope"` (cabang/promo) |
| **10 Skenario `out_of_scope`** | Penolakan sopan (`references=[]`) | **10/10 (100%)** | Seluruhnya **10/10 ditolak di Lapis 1** (Intent Model `4–6 ms`, **0 panggilan Gemini**) |
| **Performa** | Rata-rata latensi Gemini nyata | **1192 ms** | Termasuk retrieval ChromaDB + generasi JSON terstruktur |

### Reproduksi Uji Kontrak & E2E (Windows PowerShell)

```powershell
# Uji kontrak API, validasi 422, simulasi error Gemini & 3 live smoke tests
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.test_api_contract

# Uji E2E pada 18 Golden Test + 10 no_data + 10 out_of_scope
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.evaluate_e2e_chatbot --count 18 --delay 3.5

# (Opsional) Uji E2E penuh pada 40 pertanyaan beracuan (20 produk + 20 FAQ) + 10 no_data + 10 OOS
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.evaluate_e2e_chatbot --count 40 --delay 4.0
```
