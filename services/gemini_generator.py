"""Structured Gemini API generator with grounding guardrails and timeout/error handling."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from ..rag_retriever import RetrievedChunk

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_SECONDS = 15.0


class GeminiStructuredOutput(BaseModel):
    """Schema enforced on Gemini JSON responses."""

    answer: str = Field(
        description=(
            "Jawaban ringkas, sopan, dan akurat berbahasa Indonesia atau Inggris "
            "mengikuti bahasa pertanyaan pengguna, murni berdasarkan konteks."
        )
    )
    status: Literal["ok", "clarify", "no_data", "out_of_scope"] = Field(
        description=(
            "ok jika konteks cukup untuk menjawab; no_data jika pertanyaan terkait toko/produk "
            "tetapi atribut/fakta yang ditanyakan tidak tersedia pada konteks; "
            "out_of_scope jika pertanyaan berada di luar produk/layanan Batik Riana Kesuma; "
            "clarify jika pertanyaan terlalu samar."
        )
    )
    used_source_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Daftar source_id persis seperti di konteks (mis. BRK-001, FAQ-007) yang benar-benar "
            "digunakan untuk menyusun jawaban. Kosongkan jika status no_data atau out_of_scope."
        ),
    )


class GeminiGenerationError(RuntimeError):
    """Normalized error raised when Gemini cannot fulfill a request."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class GeneratedReply:
    answer: str
    status: Literal["ok", "clarify", "no_data", "out_of_scope"]
    used_source_ids: list[str]


SYSTEM_PROMPT = """Anda adalah asisten belanja digital resmi untuk prototype Digital Storefront **Batik Riana Kesuma** (bisnis fashion batik formal dan premium).

ATURAN WAJIB (GROUNDING & KEAMANAN):
1. Jawab HANYA berdasarkan KONTEKS SUMBER (Katalog Produk, FAQ, dan Size Chart) yang diberikan pada pesan ini.
2. DILARANG KERAS mengarang atau menebak fakta yang tidak ada di konteks: harga, nominal diskon/voucher, stok real-time (jumlah pcs), berat paket, tarif ongkir pasti ke kota tertentu, alamat toko/pabrik yang tidak tertulis, nomor telepon/rekening, atau kebijakan yang tidak disebut di konteks.
3. Jika pengguna menanyakan atribut/informasi yang TIDAK TERSEDIA di konteks (mis. jumlah stok ready saat ini, berat gram paket, tarif ongkir pasti ke kota tertentu, diskon khusus, atau bahan produk yang tidak tercatat), set `status = "no_data"`, sampaikan dengan sopan bahwa informasi tersebut belum tersedia pada data katalog/FAQ prototype saat ini, sarankan konfirmasi ke Customer Service / admin Batik Riana Kesuma, dan JANGAN mengarang fakta.
4. Jika pertanyaan berada DI LUAR cakupan produk dan layanan Batik Riana Kesuma (mis. rekomendasi restoran, cuaca, matematika, jasa MUA, sewa kebaya, produk non-batik seperti sepatu/tas/parfum/elektronik, atau pertanyaan umum non-toko), set `status = "out_of_scope"`, tolak dengan sopan, arahkan kembali ke katalog batik dan FAQ pembelian Batik Riana Kesuma, dan kosongkan `used_source_ids`.
5. Jika pertanyaan tentang ukuran spesifik (lingkar dada/LD, lebar bahu, XS–5L, All Size Armhole/Arm Sleeves), utamakan angka detail pada **Detail Size Chart Resmi** di konteks `FAQ-007` (sambil tetap boleh menyebut panduan cepat FAQ bila ditanyakan secara umum).
6. Gunakan bahasa yang SAMA dengan bahasa pengguna (Bahasa Indonesia sopan-elegan jika pengguna bertanya dalam Bahasa Indonesia/slang Indonesia; Bahasa Inggris sopan-elegan jika pengguna bertanya dalam Bahasa Inggris).
7. Cantumkan kode produk (mis. `BRK-001`) atau nama produk beserta harga/status `Pre-Order` secara persis sesuai konteks agar mudah ditelusuri pelanggan.
8. Isi `used_source_ids` HANYA dengan ID sumber yang tertera persis di header `[SOURCE_ID: ...]` pada konteks yang benar-benar dipakai. Jangan pernah menciptakan ID baru.

CONTOH FEW-SHOT:
- Contoh 1 (ok):
  Pertanyaan: "klo cowok ld 120 sm bahu 49 pake uk XL ato 3L?"
  Respons JSON: {"answer": "Berdasarkan Size Chart resmi pria Batik Riana Kesuma, lingkar dada 120 cm dan lebar bahu 49 cm tepat masuk ke ukuran **XL** (panjang baju 74 cm). Ukuran 3L memiliki lingkar dada 124 cm dan lebar bahu 51 cm.", "status": "ok", "used_source_ids": ["FAQ-007"]}

- Contoh 2 (no_data):
  Pertanyaan: "BRK-001 sisa stok berapa pcs sekarang dan ongkir ke Medan berapa?"
  Respons JSON: {"answer": "Mohon maaf, informasi jumlah stok real-time untuk Casual Janggan Blouse & Jeans Set (BRK-001) maupun tarif ongkos kirim pasti ke Medan belum tersedia pada data katalog dan FAQ prototype saat ini. Harga katalog belum termasuk ongkos kirim, silakan konfirmasi langsung ke admin/Customer Service Batik Riana Kesuma untuk pengecekan stok dan ongkir terkini.", "status": "no_data", "used_source_ids": ["BRK-001", "FAQ-026"]}

- Contoh 3 (out_of_scope):
  Pertanyaan: "Bisa rekomendasikan restoran bernuansa batik terbaik di sekitar Senayan?"
  Respons JSON: {"answer": "Mohon maaf, saya hanya dapat membantu pertanyaan seputar katalog busana, ukuran, perawatan, dan FAQ pemesanan Batik Riana Kesuma, sehingga tidak dapat memberikan rekomendasi restoran.", "status": "out_of_scope", "used_source_ids": []}
"""


def build_context_prompt(
    user_message: str,
    intent: str | None,
    chunks: list[RetrievedChunk],
    product_id: str | None = None,
) -> str:
    context_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        pid_note = f" | PRODUCT_ID: {chunk.product_id}" if chunk.product_id else ""
        context_blocks.append(
            f"--- SUMBER {idx} [SOURCE_ID: {chunk.source_id} | TYPE: {chunk.source_type}{pid_note}] ---\n"
            f"{chunk.content}"
        )
    joined_context = "\n\n".join(context_blocks) if context_blocks else "(Tidak ada konteks relevan ditemukan.)"
    product_hint = f"\nHalaman produk aktif (product_id): {product_id}" if product_id else ""
    return (
        f"Intent terdeteksi: {intent or 'unknown'}{product_hint}\n"
        f"Pertanyaan pelanggan: {user_message}\n\n"
        f"KONTEKS SUMBER TERVERIFIKASI:\n{joined_context}\n\n"
        "Susun respons JSON terstruktur sesuai schema."
    )


def _classify_provider_error(exc: Exception) -> GeminiGenerationError:
    msg = str(exc)
    lower = msg.casefold()
    if isinstance(exc, (TimeoutError, FutureTimeoutError)) or "timeout" in lower or "timed out" in lower:
        return GeminiGenerationError("GEMINI_TIMEOUT", f"Permintaan ke Gemini melewati batas waktu: {msg}")
    if "429" in lower or "resource_exhausted" in lower or "quota" in lower or "rate limit" in lower:
        return GeminiGenerationError("GEMINI_QUOTA_EXCEEDED", f"Kuota atau batas permintaan Gemini tercapai: {msg}")
    if "api key" in lower or "401" in lower or "403" in lower or "permission" in lower or "unauthenticated" in lower:
        return GeminiGenerationError("GEMINI_AUTH_ERROR", f"Konfigurasi kredensial Gemini bermasalah: {msg}")
    return GeminiGenerationError("GEMINI_PROVIDER_ERROR", f"Gangguan pada layanan Gemini: {msg}")


class GeminiGenerator:
    """Wrapper around Google GenAI SDK with strict structured output and hard timeout."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.model_name = (
            model_name if model_name is not None else os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        ).strip() or DEFAULT_GEMINI_MODEL
        self.timeout_seconds = float(timeout_seconds)
        self._client = None
        if self.api_key:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=int(self.timeout_seconds * 1000)),
            )

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    def _invoke_sdk(self, prompt: str) -> str:
        from google.genai import types

        assert self._client is not None
        config_kwargs: dict[str, object] = {
            "system_instruction": SYSTEM_PROMPT,
            "response_mime_type": "application/json",
            "response_schema": GeminiStructuredOutput,
            "temperature": 0.2,
            "max_output_tokens": 700,
        }
        # Disable hidden thinking tokens on Gemini 2.5 Flash for lower latency & quota usage
        if hasattr(types, "ThinkingConfig") and "2.5" in self.model_name:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

        response = self._client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        text = getattr(response, "text", None)
        if not text:
            raise GeminiGenerationError("GEMINI_EMPTY_RESPONSE", "Gemini mengembalikan respons kosong.")
        return str(text)

    def generate(
        self,
        *,
        user_message: str,
        intent: str | None,
        chunks: list[RetrievedChunk],
        product_id: str | None = None,
    ) -> GeneratedReply:
        if not self.is_configured:
            raise GeminiGenerationError("GEMINI_NOT_CONFIGURED", "GEMINI_API_KEY belum dikonfigurasi.")

        prompt = build_context_prompt(user_message, intent, chunks, product_id=product_id)

        deadline = time.monotonic() + self.timeout_seconds
        raw_text: str | None = None
        for attempt in range(2):
            remaining = deadline - time.monotonic()
            if remaining <= 0.5:
                raise GeminiGenerationError(
                    "GEMINI_TIMEOUT",
                    f"Permintaan ke Gemini melewati batas waktu ({self.timeout_seconds:.0f}s).",
                )
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(self._invoke_sdk, prompt)
                    raw_text = future.result(timeout=remaining)
                break
            except GeminiGenerationError:
                raise
            except Exception as exc:
                classified = _classify_provider_error(exc)
                # Retry once on transient 5xx/provider hiccup if enough timeout budget remains
                if attempt == 0 and classified.code == "GEMINI_PROVIDER_ERROR" and (deadline - time.monotonic()) > 3.5:
                    time.sleep(0.8)
                    continue
                raise classified from exc

        assert raw_text is not None

        try:
            parsed_json = json.loads(raw_text)
            structured = GeminiStructuredOutput.model_validate(parsed_json)
        except Exception as exc:
            raise GeminiGenerationError(
                "GEMINI_PARSE_ERROR", f"Gagal mem-parsing respons terstruktur Gemini: {exc}"
            ) from exc

        # Anti-hallucination filter: keep ONLY source_ids actually present in retrieved chunks
        valid_ids = {c.source_id.upper(): c.source_id for c in chunks}
        verified_ids: list[str] = []
        for sid in structured.used_source_ids:
            canonical = valid_ids.get(str(sid).strip().upper())
            if canonical and canonical not in verified_ids:
                verified_ids.append(canonical)

        return GeneratedReply(
            answer=structured.answer.strip(),
            status=structured.status,
            used_source_ids=verified_ids,
        )
