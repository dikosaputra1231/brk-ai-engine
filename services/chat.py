"""Chatbot orchestration service connecting Intent Model, ChromaDB RAG, and Gemini API."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
from dotenv import load_dotenv

from ..intents import Intent
from ..rag_retriever import (
    AI_ENGINE_DIR,
    DEFAULT_CHROMA_DIR,
    BatikRagRetriever,
    RetrievedChunk,
    extract_product_codes,
    read_embedding_meta,
    resolve_embedding_config,
)
from ..schemas.chat import ChatRequest, ChatResponse, SourceReference
from .gemini_generator import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    GeminiGenerationError,
    GeminiGenerator,
)

# Load ai_engine/.env without overriding explicit host/container env vars
load_dotenv(AI_ENGINE_DIR / ".env", override=False)

SAMPLE_DATA = AI_ENGINE_DIR / "data" / "samples"
DEFAULT_INTENT_MODEL_PATH = AI_ENGINE_DIR / "model_assets" / "intent_model.joblib"
MIN_RETRIEVAL_SIMILARITY_LOCAL = 0.35
MIN_RETRIEVAL_SIMILARITY_GEMINI = 0.62
MIN_RETRIEVAL_SIMILARITY = MIN_RETRIEVAL_SIMILARITY_LOCAL

DEMO_PRODUCT_ID = "DEMO-001"
PRODUCT = next(
    product
    for product in json.loads((SAMPLE_DATA / "catalog.json").read_text(encoding="utf-8"))
    if product["product_id"] == DEMO_PRODUCT_ID
)
FAQ = next(
    faq
    for faq in json.loads((SAMPLE_DATA / "faq.json").read_text(encoding="utf-8"))
    if faq["source_id"] == "sample-faq-checkout"
)


def reply_with_sample_data(request: ChatRequest) -> ChatResponse:
    """Deterministic mock handler kept for AI_ENGINE_MODE=mock contract testing."""
    question = request.message.casefold().rstrip("?").strip()
    if request.product_id is not None and request.product_id != DEMO_PRODUCT_ID:
        return ChatResponse(
            answer="Produk tersebut belum tersedia pada data contoh.",
            status="no_data",
            intent="product_detail",
            mode="mock",
        )

    if question == "ada batik warna marun":
        return ChatResponse(
            answer=f"Di katalog contoh ada {PRODUCT['name']} warna {PRODUCT['color']}.",
            status="ok",
            intent="product_search",
            references=[
                SourceReference(
                    source_id=PRODUCT["source_id"],
                    source_type="product",
                    product_id=DEMO_PRODUCT_ID,
                )
            ],
            mode="mock",
        )

    if question == "berapa stoknya" and request.product_id == DEMO_PRODUCT_ID:
        return ChatResponse(
            answer="Informasi stok belum tersedia untuk produk contoh ini.",
            status="no_data",
            intent="product_detail",
            mode="mock",
        )

    if question == FAQ["question"].casefold().rstrip("?"):
        return ChatResponse(
            answer=FAQ["answer"],
            status="ok",
            intent="purchase_faq",
            references=[SourceReference(source_id=FAQ["source_id"], source_type="faq")],
            mode="mock",
        )

    if question == "berapa hasil 2 + 2":
        return ChatResponse(
            answer="Saya bisa membantu pertanyaan seputar katalog batik dan FAQ pembelian.",
            status="out_of_scope",
            intent="out_of_scope",
            mode="mock",
        )

    return ChatResponse(
        answer='Coba tanyakan "Ada batik warna marun?" untuk menguji katalog contoh.',
        status="clarify",
        mode="mock",
    )


def _chunks_to_references(chunks: list[RetrievedChunk]) -> list[SourceReference]:
    refs: list[SourceReference] = []
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.source_id in seen:
            continue
        seen.add(chunk.source_id)
        refs.append(
            SourceReference(
                source_id=chunk.source_id,
                source_type="product" if chunk.source_type == "product" else "faq",
                product_id=chunk.product_id if chunk.source_type == "product" else None,
            )
        )
    return refs


def _build_local_fallback_answer(error_code: str, chunks: list[RetrievedChunk]) -> str:
    reason_map = {
        "GEMINI_TIMEOUT": "Layanan AI generatif sedang membutuhkan waktu terlalu lama untuk merespons.",
        "GEMINI_QUOTA_EXCEEDED": "Layanan AI generatif sedang mencapai batas kuota sementara.",
        "GEMINI_NOT_CONFIGURED": "Layanan AI generatif belum diaktifkan pada server ini.",
        "GEMINI_AUTH_ERROR": "Layanan AI generatif mengalami kendala autentikasi sementara.",
    }
    prefix = reason_map.get(
        error_code,
        "Layanan AI generatif sedang mengalami gangguan sementara.",
    )
    if not chunks:
        return (
            f"{prefix} Silakan coba beberapa saat lagi atau hubungi Customer Service "
            "Batik Riana Kesuma untuk bantuan langsung."
        )

    lines = [f"{prefix} Berikut informasi paling relevan dari katalog & FAQ lokal kami:"]
    for chunk in chunks[:3]:
        if chunk.source_type == "product":
            meta = chunk.metadata
            harga = meta.get("harga_display", "-")
            bahan = meta.get("bahan_utama", "-")
            warna = meta.get("warna", "-")
            lines.append(
                f"- [{chunk.source_id}] {chunk.title} (Bahan: {bahan}, Warna: {warna}, Harga: {harga})"
            )
        else:
            # Extract concise FAQ answer preview
            preview = chunk.content
            marker = "Jawaban:"
            if marker in preview:
                preview = preview.split(marker, 1)[1].split("|", 1)[0].strip()
            if len(preview) > 220:
                preview = preview[:217].rstrip() + "..."
            lines.append(f"- [{chunk.source_id}] {chunk.title}: {preview}")
    return "\n".join(lines)


class ChatbotService:
    """Production RAG chatbot service (Intent Classifier -> ChromaDB -> Gemini)."""

    def __init__(
        self,
        *,
        mode: str | None = None,
        intent_model_path: Path = DEFAULT_INTENT_MODEL_PATH,
        chroma_dir: Path = DEFAULT_CHROMA_DIR,
        embedding_backend: str | None = None,
        embedding_model_name: str | None = None,
        gemini_timeout_seconds: float | None = None,
    ) -> None:
        self.mode: str = (mode or os.getenv("AI_ENGINE_MODE", "model")).strip().lower()
        if self.mode not in {"model", "mock"}:
            self.mode = "model"
        self.intent_model_path = Path(intent_model_path)
        self.chroma_dir = Path(chroma_dir)
        self.embedding_backend = embedding_backend
        self.embedding_model_name = embedding_model_name
        self.gemini_timeout_seconds = float(
            gemini_timeout_seconds
            if gemini_timeout_seconds is not None
            else os.getenv("GEMINI_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)
        )

        self.intent_model: Any = None
        self.retriever: BatikRagRetriever | None = None
        self.generator: GeminiGenerator | None = None
        self.ready: bool = False
        self.startup_error: str | None = None

    def _ensure_chroma_index(self, backend: str, model_name: str) -> None:
        meta = read_embedding_meta(self.chroma_dir)
        index_matches = (
            self.chroma_dir.exists()
            and meta is not None
            and meta.get("backend") == backend
            and meta.get("model") == model_name
        )
        # Backward compatibility: legacy local MiniLM index without embedding_meta.json
        if self.chroma_dir.exists() and meta is None and backend == "local":
            return
        if index_matches:
            return
        if backend == "gemini":
            from ..research.build_index import build_chroma_index

            build_chroma_index(
                chroma_dir=self.chroma_dir,
                embedding_backend=backend,
                embedding_model_name=model_name,
            )
            return
        raise FileNotFoundError(
            f"Indeks ChromaDB tidak ditemukan atau tidak cocok di {self.chroma_dir}. "
            "Jalankan build_index terlebih dahulu."
        )

    def load(self) -> None:
        """Eagerly load intent classifier, ChromaDB retriever, and Gemini client."""
        if self.mode == "mock":
            self.ready = True
            return
        try:
            if not self.intent_model_path.exists():
                raise FileNotFoundError(
                    f"Model intent tidak ditemukan di {self.intent_model_path}. "
                    "Jalankan train_and_compare_intent terlebih dahulu."
                )
            resolved_backend, resolved_model = resolve_embedding_config(
                embedding_backend=self.embedding_backend,
                embedding_model_name=self.embedding_model_name,
                chroma_dir=self.chroma_dir,
            )
            self._ensure_chroma_index(resolved_backend, resolved_model)
            self.intent_model = joblib.load(self.intent_model_path)
            self.retriever = BatikRagRetriever(
                chroma_dir=self.chroma_dir,
                embedding_backend=resolved_backend,
                embedding_model_name=resolved_model,
            )
            self.generator = GeminiGenerator(
                model_name=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
                timeout_seconds=self.gemini_timeout_seconds,
            )
            self.ready = True
            self.startup_error = None
        except Exception as exc:
            self.ready = False
            self.startup_error = str(exc)
            raise

    def health_info(self) -> dict[str, Any]:
        if self.mode == "mock":
            return {"status": "ok", "mode": "mock", "ready": True}
        return {
            "status": "ok" if self.ready else "degraded",
            "mode": "model",
            "ready": self.ready,
            "products_indexed": self.retriever.products_col.count() if self.retriever else 0,
            "faqs_indexed": self.retriever.faqs_col.count() if self.retriever else 0,
            "embedding_backend": self.retriever.embedding_backend if self.retriever else None,
            "embedding_model": self.retriever.embedding_model_name if self.retriever else None,
            "gemini_configured": bool(self.generator and self.generator.is_configured),
            "gemini_model": self.generator.model_name if self.generator else None,
            "startup_error": self.startup_error,
        }

    def reply(self, request: ChatRequest) -> ChatResponse:
        if self.mode == "mock":
            return reply_with_sample_data(request)

        if not self.ready or self.intent_model is None or self.retriever is None or self.generator is None:
            return ChatResponse(
                answer=(
                    "Layanan AI chatbot sedang menyiapkan model dan indeks data. "
                    "Silakan coba kembali beberapa saat lagi."
                ),
                status="service_degraded",
                intent=None,
                references=[],
                mode="model",
                detail="MODEL_NOT_READY",
            )

        # 1. Validate explicit product_id before intent/LLM
        explicit_pid = request.product_id.strip().upper() if request.product_id else None
        if explicit_pid and explicit_pid not in self.retriever._products_by_id:
            return ChatResponse(
                answer=(
                    f"Mohon maaf, produk dengan ID {explicit_pid} belum ditemukan pada katalog "
                    "Batik Riana Kesuma saat ini. Silakan periksa kembali kode produk atau "
                    "jelajahi halaman katalog."
                ),
                status="no_data",
                intent="product_detail",
                references=[],
                mode="model",
                detail="UNKNOWN_PRODUCT_ID",
            )

        # 2. Layer 1: Predict intent using trained scikit-learn classifier
        pred_info = self.intent_model.predict_with_scores([request.message])[0]
        predicted_intent: Intent = pred_info["intent"]
        intent_score = float(pred_info["score"])
        score_type = str(pred_info.get("score_type", "proba"))
        is_low_confidence = (
            (intent_score < 0.45) if score_type == "proba" else (intent_score < 0.15)
        )
        mentioned_codes = [
            code
            for code in extract_product_codes(request.message)
            if code in self.retriever._products_by_id
        ]

        # If user asks from a valid product page or mentions a valid BRK-xxx code, keep in-scope
        if predicted_intent == "out_of_scope" and (explicit_pid or mentioned_codes):
            predicted_intent = "product_detail"

        if predicted_intent == "out_of_scope":
            return ChatResponse(
                answer=(
                    "Mohon maaf, saya adalah asisten digital Batik Riana Kesuma yang khusus membantu "
                    "pertanyaan seputar katalog produk batik, detail bahan, warna, ukuran, perawatan, "
                    "dan FAQ pemesanan. Silakan tanyakan kebutuhan busana batik Anda."
                ),
                status="out_of_scope",
                intent="out_of_scope",
                references=[],
                mode="model",
            )

        # 3. Layer 2: Hybrid Intent-Aware ChromaDB Retrieval
        retrieval = self.retriever.retrieve(
            request.message,
            intent=predicted_intent,
            product_id=explicit_pid,
            top_k=5,
        )

        used_lexical_fallback = bool(
            retrieval.chunks and retrieval.chunks[0].match_type == "lexical_fallback"
        )
        min_sim = (
            0.15
            if used_lexical_fallback
            else (
                MIN_RETRIEVAL_SIMILARITY_GEMINI
                if self.retriever.embedding_backend == "gemini"
                else MIN_RETRIEVAL_SIMILARITY_LOCAL
            )
        )

        if not retrieval.exact_ids_found and retrieval.top_similarity < min_sim:
            if is_low_confidence:
                return ChatResponse(
                    answer=(
                        "Mohon maaf, pertanyaan tersebut tampaknya berada di luar cakupan katalog "
                        "produk dan FAQ Batik Riana Kesuma. Saya dapat membantu pencarian busana batik, "
                        "panduan ukuran, perawatan kain, maupun informasi pemesanan."
                    ),
                    status="out_of_scope",
                    intent="out_of_scope",
                    references=[],
                    mode="model",
                    detail="LOW_RETRIEVAL_SIMILARITY",
                )
            return ChatResponse(
                answer=(
                    "Mohon maaf, informasi yang Anda tanyakan belum tersedia pada data katalog "
                    "maupun FAQ Batik Riana Kesuma saat ini. Silakan perjelas pertanyaan Anda atau "
                    "hubungi Customer Service kami untuk bantuan lebih lanjut."
                ),
                status="no_data",
                intent=predicted_intent,
                references=[],
                mode="model",
                detail="LOW_RETRIEVAL_SIMILARITY",
            )

        # 4. Layer 3: Structured Gemini Generation with Graceful Degradation
        try:
            generated = self.generator.generate(
                user_message=request.message,
                intent=predicted_intent,
                chunks=retrieval.chunks,
                product_id=explicit_pid,
            )
        except GeminiGenerationError as err:
            fallback_chunks = retrieval.chunks[:3]
            return ChatResponse(
                answer=_build_local_fallback_answer(err.code, fallback_chunks),
                status="service_degraded",
                intent=predicted_intent,
                references=_chunks_to_references(fallback_chunks),
                mode="model",
                detail=err.code,
            )

        if generated.status == "out_of_scope":
            return ChatResponse(
                answer=generated.answer,
                status="out_of_scope",
                intent="out_of_scope",
                references=[],
                mode="model",
            )

        chunk_map = {c.source_id: c for c in retrieval.chunks}
        used_chunks = [chunk_map[sid] for sid in generated.used_source_ids if sid in chunk_map]
        if generated.status == "ok" and not used_chunks:
            used_chunks = retrieval.chunks[:3]

        return ChatResponse(
            answer=generated.answer,
            status=generated.status,
            intent=predicted_intent,
            references=_chunks_to_references(used_chunks),
            mode="model",
        )


_default_service: ChatbotService | None = None


def get_chatbot_service() -> ChatbotService:
    global _default_service
    if _default_service is None:
        _default_service = ChatbotService()
        _default_service.load()
    return _default_service


def set_chatbot_service(service: ChatbotService | None) -> None:
    global _default_service
    _default_service = service
