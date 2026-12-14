# Kontrak API AI Engine (v1.0.0 — Model Mode)

Kontrak ini menjadi acuan integrasi antara backend **Express.js (Full-Stack)** dan layanan **FastAPI (AI Engine)**.
- **URL Publik Produksi (Railway):** `https://brk-ai-engine-production.up.railway.app` (Swagger: `/docs`, OpenAPI: `/openapi.json`)
- **URL Lokal (Development):** `http://127.0.0.1:8000`

| Metode & Path | Fungsi |
| --- | --- |
| `GET /` | Informasi layanan, status kesiapan, dan daftar endpoint (`/health`, `/api/v1/chat`, `/docs`). |
| `GET /health` | Melaporkan kesiapan model intent, jumlah dokumen ChromaDB (`44 products`, `32 faqs`), dan status konfigurasi Gemini API. |
| `POST /api/v1/chat` | Menjalankan pipeline **Intent Classifier (`intent_model.joblib`) → Hybrid ChromaDB RAG → Gemini API** dan mengembalikan jawaban terstruktur beserta referensi sumber terverifikasi. |

---

## 1. `GET /health`

### Response contoh (`mode: model`)

```json
{
  "status": "ok",
  "mode": "model",
  "ready": true,
  "products_indexed": 44,
  "faqs_indexed": 32,
  "embedding_backend": "gemini",
  "embedding_model": "gemini-embedding-001",
  "gemini_configured": true,
  "gemini_model": "gemini-3.5-flash-lite",
  "startup_error": null
}
```

---

## 2. `POST /api/v1/chat`

### Request

```json
{
  "message": "bhnnya apa sm harganya brp min?",
  "product_id": "BRK-004"
}
```

- `message` *(wajib)*: string, panjang **1–1.000 karakter** setelah spasi tepi dipangkas.
- `product_id` *(opsional)*: string (`BRK-001`–`BRK-044`), dapat dikirim dari halaman detail produk storefront.
- Field tambahan di luar `message` dan `product_id` ditolak otomatis (`HTTP 422`, `extra="forbid"`).

### Response sukses (`status: "ok"`)

```json
{
  "answer": "Kebaya Janggan Puspa & Sarong Set (BRK-004) terbuat dari bahan Silk berwarna Ungu dan Biru. Produk ini berstatus Pre-Order sehingga nominal harganya belum dicantumkan langsung di katalog.",
  "status": "ok",
  "intent": "product_detail",
  "references": [
    {
      "source_id": "BRK-004",
      "source_type": "product",
      "product_id": "BRK-004"
    },
    {
      "source_id": "FAQ-024",
      "source_type": "faq",
      "product_id": null
    }
  ],
  "mode": "model",
  "detail": null
}
```

### Aturan `references` untuk Frontend/Backend FS
- Referensi produk memiliki `source_type: "product"` dan `product_id: "BRK-xxx"` (sinkron dengan database PostgreSQL FS) sehingga frontend dapat membuat tautan langsung ke halaman detail produk.
- Referensi FAQ & Size Chart memiliki `source_type: "faq"`, `source_id: "FAQ-xxx"`, dan `product_id: null`.
- Seluruh `source_id` yang dikembalikan dijamin merupakan subset hasil retrieval ChromaDB (anti-halusinasi ID).

---

## 3. Matriks Status & Penanganan Kegagalan (Graceful Degradation)

| Skenario | HTTP | `status` | `detail` | `references` | Perilaku di UI FS |
| --- | :---: | --- | --- | --- | --- |
| Pertanyaan produk/FAQ terjawab dari konteks | `200` | `ok` | `null` | Terisi (`BRK-xxx` / `FAQ-xxx`) | Tampilkan jawaban + kartu/tautan referensi produk |
| Pertanyaan terlalu samar | `200` | `clarify` | `null` | Opsional | Tampilkan jawaban klarifikasi |
| Atribut tidak tersedia (stok real-time, ongkir pasti) atau `product_id` tidak dikenal | `200` | `no_data` | `null` / `UNKNOWN_PRODUCT_ID` | Kosong atau FAQ terkait | Tampilkan pesan jujur + arahkan ke admin/CS |
| Pertanyaan di luar cakupan usaha (matematika, cuaca, restoran, produk non-batik) | `200` | `out_of_scope` | `null` / `LOW_RETRIEVAL_SIMILARITY` | `[]` | Tampilkan penolakan sopan |
| Gemini timeout (>15s), kuota habis (429), atau gangguan provider | `200` | `service_degraded` | `GEMINI_TIMEOUT` / `GEMINI_QUOTA_EXCEEDED` / `GEMINI_PROVIDER_ERROR` / `GEMINI_NOT_CONFIGURED` | Terisi (Top-3 lokal ChromaDB) | Tampilkan ringkasan lokal + badge bahwa AI sedang terbatas (tidak crash) |
| Model belum siap saat startup | `200` | `service_degraded` | `MODEL_NOT_READY` | `[]` | Tampilkan pesan tunggu sebentar |
| Pesan kosong, field ekstra, tipe salah, atau >1.000 karakter | `422` | — | FastAPI validation `detail` | — | Validasi input sebelum/saat kirim di Express FS |

### Contoh Response Graceful Degradation (`status: "service_degraded"`)

```json
{
  "answer": "Layanan AI generatif sedang mencapai batas kuota sementara. Berikut informasi paling relevan dari katalog & FAQ lokal kami:\n- [BRK-024] Silk Batik Dress (Bahan: Silk, Warna: Cokelat dan Krem, Harga: Pre-Order)",
  "status": "service_degraded",
  "intent": "product_search",
  "references": [
    {
      "source_id": "BRK-024",
      "source_type": "product",
      "product_id": "BRK-024"
    }
  ],
  "mode": "model",
  "detail": "GEMINI_QUOTA_EXCEEDED"
}
```

### Mode Mock & Proteksi Opsional `X-API-Key`
- Set variabel lingkungan `AI_ENGINE_MODE=mock` bila ingin menjalankan kontrak contoh lama (`DEMO-001`, `mode: "mock"`) tanpa memuat model atau memanggil Gemini API.
- Secara default (`AI_ENGINE_API_KEY` kosong), `POST /api/v1/chat` terbuka agar tim FS, DS (`04_rag_evaluation.ipynb`), dan mentor dapat langsung menguji melalui Swagger `/docs`. Jika `AI_ENGINE_API_KEY` diisi di environment/Secrets, setiap request ke `POST /api/v1/chat` wajib menyertakan header `X-API-Key: <nilai_secret>` (jika salah/kosong → `HTTP 401`).
