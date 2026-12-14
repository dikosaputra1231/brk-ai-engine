# HANDOFF — AI Engine Tim A26-CS304 (Batik Riana Kesuma)

> **Tanggal Snapshot:** 14 Desember 2026 (sinkron dengan update DS 13 Des: `size_chart_clean.json` 15 baris, `FAQ-007` sinkron, split `67/17/16`)
> **Lingkup:** Next-Gen AI Engineer (`ai_engine/`) — Product Discovery Chatbot (Intent Classification + Hybrid ChromaDB RAG + Gemini API + FastAPI + Docker HF Spaces)  
> **Tujuan Dokumen:** Memungkinkan kelanjutan pekerjaan tanpa kehilangan konteks di sesi chat baru, atau serah terima ke rekan sesama AI Engineer / koordinasi lintas divisi (Full-Stack & Data Science).

---

## 1. Status Progres Keseluruhan

| Komponen | Status | Ringkasan Bukti |
| --- | :---: | --- |
| Penataan paket data DS (`data/local/` & `data/knowledge/`) | **DONE** | 14 file DS terbaru disalin ke `data/local/`; bundle self-contained (~108 KB) di `data/knowledge/` memakai `size_chart_clean.json` (15 baris resmi DS) & `faq_clean.json` sinkron. |
| Dataset Intent v2 anti-leakage (`intent_dataset_v2.csv`) | **DONE** | 403 baris (`290 train / 57 val / 56 test`, sinkron split DS `67/17/16`), 0 duplikasi, 0 kebocoran `paraphrase_group`, 0 baris augmentasi di val/test. |
| Perbandingan 2 Model Intent (`LogReg` vs `LinearSVC`, `v2.1`) | **DONE** | Pemenang: `S4_LinearSVC_DomainSignals` (`C=2,00`) → Val57 Macro-F1 **0,8964**, Val DS17 **0,8810**, Test56 Acc/Macro-F1 **0,9464 / 0,9459 (53/56)**, Test DS16 **0,8750 / 0,8162** (target ≥ 0,80 terlampaui jauh). |
| Indeks ChromaDB + Benchmark `Hit@3` (`gemini-embedding-001` / `MiniLM-L12-v2`) | **DONE** | Produksi memakai `EMBEDDING_BACKEND=gemini` (`gemini-embedding-001`, 768-dim, RAM turun **1.191 MB → 212 MB**): Golden Full Hit@3 **1,0000 (85/85, `MRR 0,9922`)**, Golden Test Hit@3 **1,0000 (14/14, `MRR 1,0000`)** (target ≥ 0,85 terlampaui sempurna; mode `local` `MiniLM-L12-v2` tetap didukung dengan Hit@3 `0,9529 / 0,9286`). |
| Integrasi FastAPI + Gemini API (`gemini-3.5-flash-lite`) + Fallback | **DONE** | `mode: "model"`, Structured JSON Output, timeout 15s, graceful degradation (`service_degraded`), `GET /`, `GET /health`, opsional `X-API-Key`, margin-aware confidence check. |
| Uji Kontrak API, Simulasi Error & E2E Chatbot Nyata | **DONE** | Contract tests **18/18 PASS**; E2E 16 Golden Test **Ref Hit 12/14 (85,7%)**, **0 ID halusinasi**, **2/2 Golden OOS**, **10/10 `no_data`**, **10/10 `out_of_scope` (semua 4–6 ms, 0 LLM)**, latensi ~1192 ms. |
| Paket Deploy Docker Ringan (`Dockerfile`, `requirements-deploy.txt`, `railway.toml`) | **DONE** | 100% self-contained (~212 MB RAM, tanpa PyTorch), build-time training `intent_model.joblib`, auto-build ChromaDB ~2 detik saat startup, `sleepApplication = true` (App Sleeping). |
| **Inisialisasi Git & Push ke GitHub** | **DONE** | Repo aktif di `https://github.com/dikosaputra1231/brk-ai-engine` (branch `main`, *secret scan* bersih — `.env`, `.venv/`, `data/local/`, `model_assets/*` ter-ignore). |
| **Live Deploy ke Railway & Verifikasi URL Publik** | **DONE** | URL publik aktif: **`https://brk-ai-engine-production.up.railway.app`** (Swagger: **`/docs`**). **10/10 live checks PASS** (`/`, `/health`, `/docs`, CORS, validasi 422, `BRK-999`, OOS Layer 1, dan 3 live chat ID/slang/EN). |
| **Integrasi Online dengan Express FS & `04_rag_evaluation.ipynb` DS** | **PENDING** | URL publik Railway sudah siap dibagikan ke tim FS & DS untuk integrasi backend dan evaluasi notebook. |
| **Evaluasi Penuh 40 Pertanyaan (`--count 40`)** | **DONE** | 60 skenario (`40` Golden berimbang 20 produk + 20 FAQ + `10 no_data` + `10 OOS`) di `e2e_chatbot_report.json`: **Ref Hit 38/40 (95,0%)**, **Full Pass 34/40**, **0 ID halusinasi**, **10/10 `no_data` aman** (8 `no_data` + 2 `out_of_scope`), **10/10 OOS** (10–12 ms, 0 LLM), 4 Golden terkena transient 503 Free Tier (tetap aman `service_degraded` dengan Top-3 referensi tepat). |

---

## 2. Keputusan Desain & Arsitektur yang Sudah Dikunci

1. **4 Intent Utama (Mapping Deterministik 1-ke-1 dari 10 Sub-Intent DS):**
   - `rekomendasi_produk`, `rekomendasi_acara` → `product_search`
   - `spesifikasi_produk`, `tanya_bahan`, `tanya_warna`, `panduan_perawatan`, `cek_ukuran` → `product_detail`
   - `info_pemesanan`, `cek_harga` → `purchase_faq`
   - `out_of_scope` → `out_of_scope`
   - *Alasan:* Dataset asli DS hanya 64 train untuk 10 kelas (`tanya_warna` cuma 2 train / 1 val), sedangkan 4 intent selaras dengan Project Plan, kontrak API, dan alur routing nyata.
2. **Model Intent Reusable & Decoupled (`intent_pipeline.py` → `intent_model.joblib`):**
   - `SlangNormalizer` (kamus singkatan chat seperti `hrg`, `brp`, `bhn`, `uk`, `ld`, `po`, `item`, `cewek/cowok`) + `FeatureUnion` (`Word TF-IDF 1–2` + `Char_wb TF-IDF 3–5` + 10 fitur numerik `DomainSignalExtractor`, `sublinear_tf=True`) + `LinearSVC(C=2.0, class_weight="balanced")`.
   - `services/chat.py` mendukung pengecekan low-confidence yang sadar tipe skor (`margin < 0,15` untuk `LinearSVC`, `proba < 0,45` untuk `LogisticRegression`).
3. **Hybrid Multi-Source ChromaDB (`rag_retriever.py`):**
   - 2 koleksi cosine (`products`: 44, `faqs`: 32) mendukung 2 backend embedding via `EMBEDDING_BACKEND`: default produksi **`gemini`** (`gemini-embedding-001`, 768-dim, hemat RAM ~212 MB, fallback leksikal otomatis bila API embedding tidak terjangkau) dan opsional riset lokal **`local`** (`paraphrase-multilingual-MiniLM-L12-v2`).
   - Tidak memfilter keras 1 koleksi karena **56% pertanyaan DS (48/85)** membutuhkan `BRK + FAQ` sekaligus; dilengkapi exact lookup `product_id` & regex `BRK-\d+`, pengayaan sinonim ID–EN ringan, dan bonus overlap leksikal.
   - **Size Chart lengkap (15 baris: 12 DS + `Women 3L` + `All Size Armhole 120 cm` + `All Size Arm Sleeves 130 cm`)** digabungkan ke dokumen `FAQ-007` agar `source_id` tetap `"FAQ-007"` (cocok 100% dengan `rag_golden_eval` & skema FS).
4. **3 Lapis Pengaman OOS & Grounding + Graceful Degradation:**
   - **Lapis 1:** `intent_model.joblib` menolak OOS langsung (~7 ms, 0 panggilan Gemini).
   - **Lapis 2:** Ambang cosine similarity ChromaDB terkalibrasi per backend (`< 0,62` untuk `gemini`, `< 0,35` untuk `local`, tanpa exact ID) menolak query asing tanpa Gemini.
   - **Lapis 3:** Gemini API (`gemini-3.5-flash-lite`, Free Tier \$0, timeout 15s) memakai Structured JSON Output (`answer`, `status`, `used_source_ids`) + filter anti-halusinasi ID + bahasa adaptif (ID/EN).
   - **Kegagalan Gemini (timeout / 429 quota / provider error):** HTTP 200 dengan `status: "service_degraded"`, `detail` kode error, serta ringkasan fakta lokal + `references` dari ChromaDB.
5. **Catatan Penting Model Gemini:**
   - `gemini-2.5-flash` mengembalikan `404 NOT_FOUND` untuk API key baru Google AI Studio dan diarahkan ke **`gemini-3.5-flash-lite`** (gratis di Free Tier, latensi rata-rata ~930 ms). Jangan ubah kembali ke `gemini-2.5-flash`.

---

## 3. Peta File Penting di `ai_engine/`

### Kode Aplikasi & Deploy (Wajib masuk Git & HF Spaces)
- `app.py` — Entrypoint FastAPI, `lifespan` eager-load, CORS, `GET /`, `GET /health`.
- `intents.py` — Konstanta 4 label intent.
- `intent_pipeline.py` — `SlangNormalizer`, `build_feature_pipeline`, `ThresholdedIntentClassifier`.
- `rag_retriever.py` — `BatikRagRetriever` + helper pengayaan produk & Size Chart.
- `routers/chat.py` — `POST /api/v1/chat` + dependency opsional `verify_optional_api_key` (`X-API-Key`).
- `schemas/chat.py` — `ChatRequest`, `ChatResponse` (termasuk `service_degraded` & `detail`), `SourceReference`.
- `services/chat.py` — `ChatbotService` (`model` & `mock` mode) + `_build_local_fallback_answer`.
- `services/gemini_generator.py` — SDK `google-genai`, `SYSTEM_PROMPT` few-shot, Structured Output, timeout 15s.
- `Dockerfile`, `.dockerignore`, `railway.toml`, `requirements-deploy.txt`, `DEPLOY.md`, `requirements.txt`, `.env.example`, `API_CONTRACT.md`, `README.md`.

### Data & Skrip Research
- `data/knowledge/` *(ter-track Git, ~108 KB)*: `katalog_produk_clean.json`, `faq_clean.json`, `size_chart_clean.json` (15 baris resmi DS).
- `data/intent/` *(ter-track Git)*: `intent_synthetic_v1.csv`, `intent_dataset_v2.csv` (SHA-256 `b3faf16e4deec00e6af6e7621adbf6f8f058b0ede7663d080ec1348eae58510e`).
- `data/local/` *(di-ignore Git)*: 14 salinan file DS lengkap (termasuk `rag_golden_eval_full.json` & `rag_golden_eval_test.json`).
- `research/prepare_intent_data.py`, `research/train_and_compare_intent.py`, `research/build_index.py`, `research/evaluate_retrieval.py`, `research/test_api_contract.py`, `research/evaluate_e2e_chatbot.py`, `research/README.md`.

### Artefak Lokal & Rahasia (JANGAN Commit / Upload!)
- `.env` — berisi `GEMINI_API_KEY` lokal (di-ignore oleh `.gitignore` & `.dockerignore`).
- `.venv/` — Python `3.13.0` dengan seluruh dependensi terpasang.
- `model_assets/` *(di-ignore Git)* — berisi `intent_model.joblib`, `chroma/`, `intent_comparison_report.json`, `rag_retrieval_report.json`, `api_contract_test_report.json`, `e2e_chatbot_report.json`.

---

## 4. Titik Sinkronisasi dengan Divisi Lain

### URL Publik Live (Siap Pakai untuk FS, DS & Mentor)
- **Base URL:** `https://brk-ai-engine-production.up.railway.app`
- **Health Check:** `https://brk-ai-engine-production.up.railway.app/health`
- **Chat Endpoint:** `POST https://brk-ai-engine-production.up.railway.app/api/v1/chat`
- **Swagger UI:** `https://brk-ai-engine-production.up.railway.app/docs`
- **GitHub Repo AI Engine:** `https://github.com/dikosaputra1231/brk-ai-engine`
- *Catatan App Sleeping:* Setelah ~10 menit tanpa traffic, container masuk mode tidur (hemat kredit Railway) dan otomatis bangun pada request pertama dalam ~15–20 detik; request berikutnya ~0,3–2 detik.

### Full-Stack (FS)
- **Status FS terakhir:** Storefront mobile-first, Express API, Joi validation, dan integrasi rekomendasi DS sudah selesai; tersisa integrasi chatbot via Backend Express, penyimpanan `chat_logs`, penanganan error AI di UI, dan deploy online.
- **Yang perlu dikonfirmasi ke FS:**
  1. Konfirmasi `product_id` di PostgreSQL FS memakai `BRK-001`–`BRK-044`.
  2. Tangani `status: "service_degraded"` (+ `detail`) di Express/Frontend sesuai `API_CONTRACT.md`.
  3. Konfirmasi apakah perlu field tambahan pada response untuk penyimpanan `chat_logs`.

### Data Science (DS)
- **Status DS terakhir:** Cleaning (`Dataset/Clean/`), split intent, `rag_golden_eval`, dan sistem rekomendasi sudah selesai; tersisa EDA, dasbor Streamlit, dan menjalankan `04_rag_evaluation.ipynb` terhadap endpoint AI.
- **Yang perlu dikonfirmasi ke DS:**
  1. Endpoint AI mengembalikan 4 intent utama (bukan 10 sub-intent) dan `references[*].source_id` (`BRK-xxx` / `FAQ-xxx`).
  2. Catatan data *(RESOLVED 13 Des)*: `size_chart_clean.json` resmi DS sudah lengkap 15 baris (`SZ-001`–`SZ-015`) dan `FAQ-007` sudah sinkron 100%; split DS bergeser ke `67/17/16` sehingga `intent_model.joblib` sudah diretrain ulang agar 0% data leakage.

---

## 5. Perintah Cepat Reproduksi & Verifikasi (Windows PowerShell)

Jalankan dari root workspace (`d:\ASAH_CAPSTONE`):

```powershell
# Jalankan server lokal (Swagger: http://127.0.0.1:8000/docs)
.\ai_engine\.venv\Scripts\python.exe -m uvicorn ai_engine.app:app --reload

# Verifikasi kontrak API + simulasi error + 3 live Gemini (target: 18/18 PASS)
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.test_api_contract

# Uji E2E 40 pertanyaan penuh (20 produk + 20 FAQ) + 10 no_data + 10 OOS
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.evaluate_e2e_chatbot --count 40 --delay 4.0

# Rebuild artefak dari nol (mis. setelah ubah data/model)
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.train_and_compare_intent --evaluate-test
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.build_index
.\ai_engine\.venv\Scripts\python.exe -m ai_engine.research.evaluate_retrieval
```

---

## 6. Template Prompt untuk Melanjutkan di Sesi Chat Baru

Salin prompt ini di percakapan baru bila ingin melanjutkan tanpa mengulang penjelasan:

```text
Baca @ai_engine/HANDOFF.md, @ai_engine/DEPLOY.md, dan @ai_engine/API_CONTRACT.md.
Lanjutkan progres AI Engine A26-CS304 dari checklist yang masih PENDING.
Tugas saya sekarang adalah: [isi tugas, mis. "verifikasi hasil deploy HF Spaces", "jalankan evaluasi 40 pertanyaan", atau "sesuaikan API dengan permintaan terbaru tim FS"].
```
