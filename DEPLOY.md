# Panduan Deployment AI Engine ke Railway (Docker — Gratis \$0)

Folder `ai_engine/` sudah **100% self-contained** dan dioptimalkan agar sangat ringan (**~210 MB RAM**, tanpa PyTorch):
- Seluruh data pengetahuan bersih (`data/knowledge/` — ~108 KB) dan dataset intent (`data/intent/intent_dataset_v2.csv`) sudah dibundel.
- `Dockerfile` memakai `requirements-deploy.txt` dan otomatis melatih `intent_model.joblib` saat *image build* (~45–90 detik total build).
- Saat container startup, `ChatbotService` otomatis membangun indeks ChromaDB (`44 products` + `32 faqs`) memakai `gemini-embedding-001` dalam **~2 detik** (`Hit@3 = 100%` pada 85 kueri Golden Full & 14 Golden Test).
- `railway.toml` mengaktifkan `sleepApplication = true` (*App Sleeping / Serverless*), sehingga container otomatis tidur saat idle (~10 menit) dan kredit trial \$5 (maupun Free Plan \$1/bulan setelahnya) sangat awet.

> **Catatan tentang Hugging Face Spaces:** Mulai 2026, Hugging Face membatasi SDK Docker & Gradio untuk pengguna paket PRO berbayar (hanya Static HTML/JS yang gratis), sehingga deployment resmi AI Engine dipindahkan ke **Railway** (dengan **Render Free 512 MB** sebagai cadangan kompatibel penuh).

---

## 1. Push Folder `ai_engine/` ke GitHub

Pastikan `.env`, `.venv/`, `data/local/`, dan `model_assets/*` **tidak** ikut ter-commit (sudah dicegah oleh `.gitignore` dan `.dockerignore`).

Jika seluruh monorepo tim (`d:\ASAH_CAPSTONE`) atau khusus `ai_engine/` sudah berada di GitHub, Railway bisa langsung terhubung ke repository tersebut.

---

## 2. Deploy di Railway (Gratis — Kredit Trial \$5, Tanpa Kartu Kredit)

1. Login ke [Railway](https://railway.com/) menggunakan akun GitHub Anda.
2. Klik **New Project** → **Deploy from GitHub Repo** → pilih repository yang berisi `ai_engine/`.
3. **Jika memakai monorepo** (mis. `ai_engine/` ada di subfolder):
   - Buka service yang baru dibuat → tab **Settings** → bagian **Source** → isi **Root Directory** = `ai_engine`.
   - *(Jika repository khusus hanya berisi isi `ai_engine/` di root, biarkan Root Directory kosong.)*
4. Buka tab **Variables** → klik **New Variable** dan tambahkan:
   - `GEMINI_API_KEY` = *(tempel API key dari Google AI Studio — JANGAN pernah commit file `.env`!)*
   - *(Opsional)* `CORS_ALLOW_ORIGINS` = `*` *(atau URL frontend/backend FS, mis. `https://batik-storefront.vercel.app`)*
   - *(Opsional)* `AI_ENGINE_API_KEY` = *(kosongkan agar Express FS, notebook DS, & Swagger `/docs` langsung bisa menguji)*
5. Pastikan di tab **Settings → Deploy**:
   - **Healthcheck Path:** `/health` *(otomatis terbaca dari `railway.toml`)*
   - **Serverless / App Sleeping:** aktif (`sleepApplication = true` di `railway.toml`)
6. Buka tab **Settings → Networking → Public Networking** → klik **Generate Domain** dan masukkan target port **`8080`** *(sesuai `PORT=8080` yang disuntikkan otomatis oleh Railway)* untuk mendapatkan URL HTTPS publik.

**Deployment Publik Aktif Saat Ini:**
- **Base URL:** `https://brk-ai-engine-production.up.railway.app`
- **Swagger UI:** `https://brk-ai-engine-production.up.railway.app/docs`
- **Health Check:** `https://brk-ai-engine-production.up.railway.app/health`
- **GitHub Repo:** `https://github.com/dikosaputra1231/brk-ai-engine`

---

## 3. Verifikasi Setelah Status `Active`

Setelah build & deploy selesai (biasanya **1–2 menit**), uji URL publik Railway Anda dari PowerShell:

```powershell
$BASE = "https://brk-ai-engine-production.up.railway.app"

# 1. Cek root & health (pastikan ready=true, products_indexed=44, faqs_indexed=32)
Invoke-RestMethod "$BASE/"
Invoke-RestMethod "$BASE/health"

# 2. Cek Swagger UI di browser:
# $BASE/docs

# 3. Uji chat nyata
Invoke-RestMethod -Method Post -Uri "$BASE/api/v1/chat" `
    -ContentType 'application/json' `
    -Body (@{message = 'bhnnya apa sm harganya brp min?'; product_id = 'BRK-004'} | ConvertTo-Json)
```

---

## 4. Alternatif Cadangan: Render Free Tier (\$0, 512 MB RAM, Tanpa Kartu Kredit)

Karena paket baru ini hanya memakai **~210 MB RAM**, `Dockerfile` yang sama persis juga bisa di-deploy gratis ke [Render](https://render.com/) (**New → Web Service → Runtime: Docker**, Root Directory `ai_engine`, Environment Variable `GEMINI_API_KEY`, Health Check Path `/health`).

---

## 5. (Opsional) Uji Build Docker Secara Lokal

Jika Docker Desktop di komputer Anda aktif:

```powershell
cd D:\ASAH_CAPSTONE\ai_engine
docker build -t brk-ai-engine .
docker run --rm -p 8000:8000 --env-file .env brk-ai-engine
# Lalu uji http://127.0.0.1:8000/health dan http://127.0.0.1:8000/docs
```
