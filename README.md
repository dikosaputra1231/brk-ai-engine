# AI Engine — Batik Riana Kesuma (Tim A26-CS304)

## 1. Rumusan Masalah & Pengguna Sasaran

Pelanggan utama **Batik Riana Kesuma** adalah perempuan dewasa segmen menengah ke atas yang mencari busana batik formal atau premium, mayoritas melalui ponsel pintar. Sebelum prototipe ini, pelanggan hanya dapat menelusuri katalog dasar di website, mencari informasi secara manual di media sosial, atau menunggu balasan admin WhatsApp untuk pertanyaan mendasar seputar ketersediaan model, bahan, warna, panduan ukuran, perawatan kain, maupun ketentuan Pre-Order.

**AI Engine A26-CS304** menyediakan layanan **Product Discovery Chatbot** berbasis **Intent Classification + Hybrid ChromaDB RAG + Gemini API** yang diakses melalui **FastAPI**. Backend Full-Stack (Express.js) memanggil endpoint AI Engine dan menerima jawaban terstruktur beserta referensi `product_id` (`BRK-001`–`BRK-044`) atau `FAQ-xxx` yang dapat ditautkan langsung ke halaman katalog website.

---

## 2. Arsitektur Pipeline Chatbot (3 Lapis Pengaman)

```text
POST /api/v1/chat (message, optional product_id)
  │
  ├─► [0] Validasi Pydantic (1–1.000 karakter, extra="forbid") & cek product_id valid
  │
  ├─► [1] Model Intent Terlatih (ai_engine/model_assets/intent_model.joblib)
  │         ├─► out_of_scope ──► Penolakan sopan langsung (0 panggilan Gemini, ~7 ms)
  │         └─► product_search / product_detail / purchase_faq
  │
  ├─► [2] Hybrid ChromaDB Retriever (ai_engine/rag_retriever.py)
  │         ├─► Normalisasi slang chat + Exact Lookup kode BRK-xxx / product_id
  │         ├─► Pencarian multi-source pada koleksi `products` (44) & `faqs` (32 + Size Chart lengkap di FAQ-007)
  │         └─► Ambang similarity terkalibrasi (< 0,62 produksi `gemini-embedding-001`; < 0,35 mode lokal) ──► Tolak / no_data tanpa Gemini
  │
  └─► [3] Gemini API Structured Output (gemini-3.5-flash-lite, timeout 15s, 1x auto-retry 5xx)
            ├─► Grounding ketat + anti-halusinasi source_id + bahasa adaptif (ID / EN)
            └─► Jika timeout / kuota habis (429) / error ──► status="service_degraded" + fallback fakta lokal ChromaDB
```

---

## 3. Ringkasan Hasil Evaluasi

### A. Perbandingan 2 Model Intent (`TF-IDF + LogisticRegression` vs `TF-IDF + LinearSVC`)
Dilatih pada [intent_dataset_v2.csv](data/intent/intent_dataset_v2.csv) (`290 train`, `57 validation`, `56 test` anti-leakage, sinkron dengan split DS 13 Des `67/17/16`) dengan mapping deterministik 10 sub-intent DS → 4 intent utama (`product_search`, `product_detail`, `purchase_faq`, `out_of_scope`).

| Kandidat Model (Validation Set yang Sama) | Val Gabungan (`n=57`) Acc / Macro-F1 | Val DS Murni (`n=17`) Acc / Macro-F1 |
| --- | :---: | :---: |
| S1 — TF-IDF Word(1–2) + LogisticRegression (tanpa aug, default) | 0,6491 / 0,5591 | 0,5294 / 0,3179 |
| S1 — TF-IDF Word(1–2) + LinearSVC (tanpa aug, default) | 0,6491 / 0,5552 | 0,5882 / 0,4375 |
| S2 — + Augmentasi Train + `class_weight="balanced"` (LogReg) | 0,7193 / 0,7112 | 0,5294 / 0,5173 |
| S2 — + Augmentasi Train + `class_weight="balanced"` (LinearSVC) | 0,7719 / 0,7666 | 0,5882 / 0,5521 |
| S3 — + Slang + Word+Char TF-IDF + Tuned `C=0,50` (LogReg) | 0,8246 / 0,8223 | 0,6471 / 0,6220 |
| S3 — + Slang + Word+Char TF-IDF + Tuned `C=0,50` (LinearSVC) | 0,8246 / 0,8207 | 0,6471 / 0,6131 |
| S4 — + Domain-Signal Features + Tuned `C=4,00` (LogReg) | 0,8246 / 0,8259 | 0,8824 / 0,8810 |
| **S4 — + Domain-Signal Features + Tuned `C=2,00` (LinearSVC)** *(Terpilih)* | **0,8947 / 0,8964** | **0,8824 / 0,8810** |

- **Alasan pemilihan:** `LinearSVC` (`C=2,00`, `class_weight="balanced"`, `SlangNormalizer` + `Word(1–2)` + `Char_wb(3–5)` + 10 fitur numerik `DomainSignalExtractor`) unggul jauh pada Validation Gabungan (**Macro-F1 0,8964** vs `0,8259` LogReg, dengan recall `out_of_scope` **100%** di validation) sekaligus mempertahankan **Val DS Murni Macro-F1 = 0,8810**.
- **Evaluasi Test Set Tersisih (model terpilih):**
  - **Test Gabungan (`n = 56`):** Accuracy = **0,9464 (53/56)**, **Macro-F1 = 0,9459** *(Target ≥ 0,80 terlampaui jauh)*
  - **Test DS Murni (`n = 16`):** Accuracy = **0,8750 (14/16)**, **Macro-F1 = 0,8162** *(Target ≥ 0,80 tercapai)*

### B. Evaluasi Retrieval RAG ChromaDB (`Hit@3`)
- **Produksi (`EMBEDDING_BACKEND=gemini`, `gemini-embedding-001`, 768-dim, ~212 MB RAM):**
  - **RAG Golden Full (`n = 85` in-scope):** **Hit@3 = 1,0000 (85/85)**, Hit@5 = 1,0000 (85/85), MRR@3 = 0,9922 *(Target ≥ 0,85 terlampaui sempurna)*
  - **RAG Golden Test (`n = 14` in-scope):** **Hit@3 = 1,0000 (14/14)**, MRR@3 = 1,0000 *(Target ≥ 0,85 terlampaui sempurna)*
- **Mode Riset Lokal Opsional (`EMBEDDING_BACKEND=local`, `paraphrase-multilingual-MiniLM-L12-v2`):**
  - **RAG Golden Full (`n = 85` in-scope):** **Hit@3 = 0,9529 (81/85)**, Hit@5 = 0,9765 (83/85), MRR@3 = 0,8784 *(Target ≥ 0,85 tercapai)*
  - **RAG Golden Test (`n = 14` in-scope):** **Hit@3 = 0,9286 (13/14)**, MRR@3 = 0,8929 *(Target ≥ 0,85 tercapai)*

### C. Evaluasi End-to-End Chatbot (Gemini Nyata `gemini-3.5-flash-lite` + Uji Kontrak)
- **Contract & Error Simulation Tests ([test_api_contract.py](research/test_api_contract.py)):** **18/18 PASS** (`GET /`, `GET /health`, Swagger `/docs`, validasi HTTP 422, `product_id` tidak dikenal, proteksi opsional `X-API-Key`, simulasi `GEMINI_TIMEOUT`, `GEMINI_QUOTA_EXCEEDED`, `GEMINI_PROVIDER_ERROR` dengan graceful degradation, 10 OOS, dan 3 panggilan Gemini nyata).
- **End-to-End Penuh 60 Skenario (`--count 40`: 40 Golden berimbang 20 produk + 20 FAQ + 10 `no_data` + 10 `out_of_scope`):**
  - **Reference Hit Rate = 95,0% (38/40)**, **Full Pass = 34/40**, **0 ID halusinasi** (4 permintaan terkena transient error 503 Free Tier dan tetap aman via fallback lokal `service_degraded` dengan Top-3 referensi tepat; auto-retry 1x untuk error 5xx telah diterapkan).
  - **10 Skenario Informasi Tidak Tersedia (`no_data`):** **10/10** ditangani aman tanpa mengarang fakta (8 `status="no_data"` + 2 `status="out_of_scope"` untuk cabang/promo).
  - **10 Skenario Di Luar Konteks (`out_of_scope`):** **10/10** ditolak sopan dengan `references=[]` seluruhnya di Lapis 1 (Intent Model, **4–12 ms**, **0 panggilan Gemini**).
- **End-to-End Held-Out Golden Test (`16` skenario):** **Reference Hit = 12/14 (85,71%)**, **0 ID halusinasi**, Golden OOS = **2/2** (`TQ-078` di Lapis 1 8 ms, `TQ-082` di Lapis 3 Gemini Guardrail).
- **Live Deployment (Railway Docker):** `https://brk-ai-engine-production.up.railway.app` (Swagger `/docs`, Health `/health`) — **10/10 live checks PASS**.

Detail lengkap eksperimen, confusion matrix, dan analisis error tersedia di [research/README.md](research/README.md).

---

## 4. Daftar Sumber Data, Model & Library

| Komponen | Sumber / Versi | Penanda Asal |
| --- | --- | --- |
| Katalog Produk (`44` item, `BRK-001`–`BRK-044`) | Kurasi & cleaning tim DS dari katalog publik `batikrianakesuma.com` (`data/local/katalog_produk_clean.json`) | Publik (hasil scraping & cleaning DS) |
| FAQ (`32` item, `FAQ-001`–`FAQ-032`) | Kurasi tim DS (`data/local/faq_clean.json`) | Publik / kurasi tim DS |
| Size Chart (`15` baris: `Men S–5L`, `Women XS–3L`, `All Size`) | `data/knowledge/size_chart_clean.json` resmi tim DS (`SZ-001`–`SZ-015`, sinkron 100% dengan `FAQ-007`) | Publik (digabung ke `FAQ-007`) |
| Dataset Intent (`403` baris) | Gabungan `intent_dataset_full_split.csv` DS 13 Des (`67/17/16`) + `intent_synthetic_v1.csv` (`200`) + augmentasi train-only `ai_aug_v2` (`103`) → [intent_dataset_v2.csv](data/intent/intent_dataset_v2.csv) | Sintetis & augmentasi (berlabel `data_origin`) |
| Dataset Evaluasi RAG | `data/local/rag_golden_eval_full.json` (`100`) & `rag_golden_eval_test.json` (`16`) dari tim DS | Sintetis / Golden QA DS |
| Model Utama (Main Quest) | `scikit-learn 1.9.1` (`TF-IDF` + `LogisticRegression` vs `LinearSVC`, dilatih sendiri dari data proyek) | Dilatih tim AI Engineer |
| Model Embedding (Side Quest RAG) | Produksi: `gemini-embedding-001` (`google-genai`, 768-dim); Opsional lokal: `sentence-transformers 5.7.0` — `paraphrase-multilingual-MiniLM-L12-v2` | Pretrained pendukung RAG |
| Vector Database (Side Quest RAG) | `chromadb 1.5.9` (persistent cosine HNSW di `model_assets/chroma/`) | Open-source lokal |
| Generative AI API (Main Quest) | Google Gemini API (`google-genai 1.75.0`, model `gemini-3.5-flash-lite`) | Proprietary API |
| Inference Server | `fastapi 0.167.0`, `pydantic 2.14.4`, `uvicorn 0.56.0`, `python-dotenv 1.2.4` (Python `3.13.0`) | Open-source |

---

## 5. Struktur Folder

```text
ai_engine/
├── app.py                   # Entrypoint FastAPI, lifespan eager-load, CORS, /health
├── intents.py               # Definisi 4 label intent resmi
├── intent_pipeline.py       # SlangNormalizer, FeatureUnion TF-IDF, ThresholdedIntentClassifier
├── rag_retriever.py         # Hybrid intent-aware ChromaDB retriever + Size Chart enrichment
├── routers/chat.py          # Endpoint POST /api/v1/chat
├── schemas/chat.py          # Kontrak Pydantic ChatRequest & ChatResponse
├── services/
│   ├── chat.py              # Orkestrasi ChatbotService (model & mock mode + fallback lokal)
│   └── gemini_generator.py  # Gemini Structured Output, system prompt few-shot, timeout 15s
├── data/
│   ├── intent/              # Dataset intent v1 & v2 (ter-track Git)
│   ├── knowledge/           # Bundle data pengetahuan bersih DS untuk deploy (~108 KB)
│   ├── local/               # Paket data bersih DS lengkap (di-ignore Git, dibangun via prepare_intent_data)
│   └── samples/             # Data contoh untuk AI_ENGINE_MODE=mock
├── model_assets/            # intent_model.joblib, chroma/, laporan JSON evaluasi (dibangun lokal/saat build)
├── research/                # Skrip persiapan data, training/perbandingan, indexing & evaluasi
├── API_CONTRACT.md          # Kontrak integrasi lengkap untuk Backend Express FS
├── DEPLOY.md                # Panduan deployment Docker ke Railway
├── Dockerfile               # Image Docker ringan (~212 MB RAM, auto-train saat build)
├── railway.toml             # Konfigurasi healthcheck & App Sleeping Railway
├── requirements-deploy.txt  # Dependensi minimal produksi (tanpa PyTorch)
└── requirements.txt         # Seluruh dependensi serving & RAG lokal
```

---

## 6. Panduan Menjalankan Layanan (Windows PowerShell)

Dari root workspace (`d:\ASAH_CAPSTONE`):

```powershell
# 1. Buat virtual environment & pasang seluruh dependensi
py -3.13 -m venv .\ai_engine\.venv
.\ai_engine\.venv\Scripts\python.exe -m pip install -r .\ai_engine\requirements.txt

# 2. Siapkan .env (salin dari .env.example lalu isi GEMINI_API_KEY)
Copy-Item .\ai_engine\.env.example .\ai_engine\.env

# 3. Siapkan data lokal & bangun artefak model intent + indeks ChromaDB
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.prepare_intent_data
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.train_and_compare_intent --evaluate-test
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.build_index

# 4. Jalankan server FastAPI (Swagger tersedia di http://127.0.0.1:8000/docs)
.\ai_engine\.venv\Scripts\python.exe -m uvicorn ai_engine.app:app --reload
```

Uji cepat dari terminal kedua:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/chat `
    -ContentType 'application/json' `
    -Body (@{message = 'bhnnya apa sm harganya brp min?'; product_id = 'BRK-004'} | ConvertTo-Json)
```

Jalankan rangkaian uji otomatis:

```powershell
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.test_api_contract
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.evaluate_e2e_chatbot --count 18 --delay 3.5
# Untuk uji 40 pertanyaan beracuan penuh (20 produk + 20 FAQ):
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.evaluate_e2e_chatbot --count 40 --delay 4.0
```

---

## 7. Keterbatasan Solusi (Prototype)
- **Data prototipe:** Katalog merupakan hasil scraping publik (`44` produk) dan FAQ hasil kurasi tim DS (`32` entri). Chatbot tidak terhubung ke inventori/ERP/stok real-time, ongkir dinamis, atau data transaksi aktual Batik Riana Kesuma; pertanyaan semacam itu dijawab jujur sebagai `no_data`.
- **Filter numerik kompleks:** Pencarian vektor semantik dapat kurang presisi pada kombinasi filter harga angka + beberapa atribut sekaligus (mis. *"katun di bawah 350 ribu"*), meskipun metadata harga telah disimpan di ChromaDB untuk pengembangan filter lanjutan.
- **Ketergantungan kuota Gemini API:** Free tier Google AI Studio memiliki batas permintaan per menit/hari (RPM/RPD). Sistem meredamnya dengan memotong pertanyaan `out_of_scope` sebelum LLM serta menerapkan *graceful degradation* (`status: "service_degraded"`) dengan ringkasan lokal ChromaDB bila kuota tercapai atau terjadi timeout.
- **Tinjauan manual:** Keluaran generatif tetap merupakan hasil prototipe dan perlu verifikasi sebelum dijadikan informasi resmi mitra.

Lihat [API_CONTRACT.md](API_CONTRACT.md) untuk kontrak integrasi Express FS, [DEPLOY.md](DEPLOY.md) untuk panduan deploy ke Railway (Docker), dan [research/README.md](research/README.md) untuk rincian eksperimen, confusion matrix, dan laporan evaluasi lengkap.
