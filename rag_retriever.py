"""Reusable ChromaDB hybrid retriever for Batik Riana Kesuma.

Shared by offline indexing/evaluation scripts (ai_engine/research/) and FastAPI
serving (ai_engine/services/). Supports two embedding backends:
  - ``gemini`` (default for lightweight cloud deploy, ~150 MB RAM): Gemini Embedding API
    (``gemini-embedding-001``, 768-dim, cosine-normalized) via ``google-genai``.
  - ``local`` (offline research mode): local SentenceTransformers
    (``paraphrase-multilingual-MiniLM-L12-v2``).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from functools import lru_cache
import json
import math
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from .intent_pipeline import normalize_chat_text

AI_ENGINE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DATA_DIR = AI_ENGINE_DIR / "data" / "knowledge"
LOCAL_DATA_DIR = AI_ENGINE_DIR / "data" / "local"
DEFAULT_CHROMA_DIR = AI_ENGINE_DIR / "model_assets" / "chroma"
DEFAULT_EMBEDDING_BACKEND = "gemini"
GEMINI_EMBEDDING_MODEL_NAME = "gemini-embedding-001"
GEMINI_EMBEDDING_DIM = 768
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_META_FILENAME = "embedding_meta.json"
PRODUCTS_COLLECTION = "products"
FAQS_COLLECTION = "faqs"

_BRK_CODE_RE = re.compile(r"\b(BRK-\d{3})\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS_LIGHT = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "atau", "ini", "itu",
    "apa", "apakah", "ada", "saja", "ya", "kak", "min", "admin", "the", "is",
    "are", "a", "an", "of", "for", "in", "to", "do", "you", "and", "or",
    "with", "can", "i", "any", "it", "they", "be", "my",
}

# Strictly grounded Indonesian-English domain aliases (added only when the
# corresponding term already exists in the product's attributes).
_MATERIAL_ALIASES: dict[str, str] = {
    "silk": "sutra silk",
    "cotton": "katun cotton",
    "viscose": "viskosa viscose",
    "lace": "brokat renda lace",
    "organdy": "organdi organdy",
    "crepe": "crep crepe",
    "crep": "crepe crep",
    "bamboo": "bambu bamboo",
}

_APPAREL_ALIASES: dict[str, str] = {
    "dress": "gaun dress",
    "gown": "gaun panjang gown",
    "blouse": "blus atasan blouse",
    "shirt": "kemeja pria shirt",
    "shawl": "syal selendang shawl",
    "stole": "selendang syal stole",
    "scarf": "syal scarf",
    "outer": "outer luaran blazer jaket",
    "blazer": "blazer outer jas",
    "jacket": "jaket bomber outer",
    "kebaya": "kebaya tradisional",
    "janggan": "kebaya janggan",
    "fabric": "kain batik lembaran belum dijahit",
    "skirt": "rok bawahan",
    "pants": "celana setelan",
    "jeans": "celana jeans kasual",
    "sarong": "sarung kain lilit",
    "sogan": "motif sogan klasik",
    "encim": "batik encim",
    "hokokai": "batik hokokai",
    "gold": "gold foil emas",
    "indigo": "pewarna alami indigo",
    "natural-dyed": "pewarna alami natural dye",
    "monochrome": "monokrom hitam putih",
    "women": "wanita perempuan",
    "men": "pria laki-laki",
    "ifw": "indonesia fashion week 2026 ifw 2026",
    "fashion week": "ifw 2026 indonesia fashion week",
}


@dataclass(frozen=True)
class RetrievedChunk:
    source_id: str
    source_type: str  # "product" | "faq"
    product_id: str | None
    title: str
    content: str
    similarity: float
    hybrid_score: float
    match_type: str  # "exact_id" | "semantic_hybrid"
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    normalized_query: str
    intent: str | None
    chunks: list[RetrievedChunk]
    top_similarity: float
    top_product_similarity: float
    top_faq_similarity: float
    exact_ids_found: list[str]
    unknown_product_id: bool = False


def extract_product_codes(text: str) -> list[str]:
    """Extract unique BRK-xxx product codes mentioned in text (order preserved)."""
    seen: set[str] = set()
    codes: list[str] = []
    for match in _BRK_CODE_RE.finditer(text or ""):
        code = match.group(1).upper()
        if code not in seen:
            seen.add(code)
            codes.append(code)
    return codes


def enrich_product_text(product: dict[str, Any]) -> str:
    """Enrich DS product text_for_embedding with strictly grounded ID-EN aliases."""
    base = str(product.get("text_for_embedding", "")).strip()
    haystack = " ".join(
        str(product.get(k, "") or "")
        for k in ("nama_produk", "kategori", "sub_kategori", "bahan_utama", "bahan_detail", "warna", "deskripsi")
    ).casefold()

    aliases: list[str] = []
    for key, alias in _MATERIAL_ALIASES.items():
        if key in haystack:
            aliases.append(alias)
    for key, alias in _APPAREL_ALIASES.items():
        if key in haystack:
            aliases.append(alias)

    status_note = (
        "Status: Pre-Order (PO, custom/made-to-order)"
        if product.get("is_preorder")
        else "Status: Ready Stock (tersedia langsung)"
    )
    segmen = product.get("segmen_harga") or ""
    extra_parts = [status_note]
    if segmen:
        extra_parts.append(f"Segmen Harga: {segmen}")
    if aliases:
        # Deduplicate tokens while keeping order
        alias_words = list(dict.fromkeys(" ".join(aliases).split()))
        extra_parts.append("Kata Kunci: " + ", ".join(alias_words))

    return f"{base} | {' | '.join(extra_parts)}"


def _parse_extra_size_chart_from_excel(excel_path: Path) -> list[str]:
    """Read Women 3L and All Size entries from the original Excel Size Chart sheet if present."""
    if not excel_path.exists():
        return []
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    extras: list[str] = []
    try:
        with zipfile.ZipFile(excel_path) as zf:
            shared: list[str] = []
            if "xl/sharedStrings.xml" in zf.namelist():
                root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in root.findall("m:si", ns):
                    shared.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
            wb = ET.fromstring(zf.read("xl/workbook.xml"))
            rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
            target = None
            for sheet in wb.findall(".//m:sheet", ns):
                if sheet.attrib.get("name") == "Size Chart":
                    rid = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
                    target = "xl/" + rel_map[rid].lstrip("/")
                    break
            if not target:
                return []
            sroot = ET.fromstring(zf.read(target))
            rows: list[dict[str, str]] = []
            for row in sroot.findall(".//m:sheetData/m:row", ns):
                vals: dict[str, str] = {}
                for cell in row.findall("m:c", ns):
                    col = "".join(ch for ch in cell.attrib["r"] if ch.isalpha())
                    ctype = cell.attrib.get("t")
                    v = cell.find("m:v", ns)
                    is_el = cell.find("m:is", ns)
                    if ctype == "s" and v is not None:
                        val = shared[int(v.text)]
                    elif ctype == "inlineStr" and is_el is not None:
                        val = "".join(x.text or "" for x in is_el.findall(".//m:t", ns))
                    elif v is not None:
                        val = v.text or ""
                    else:
                        val = ""
                    vals[col] = val.strip()
                if any(vals.values()):
                    rows.append(vals)

            in_women = False
            for r in rows:
                a_val = r.get("A", "")
                if a_val == "Women":
                    in_women = True
                elif in_women and a_val == "3L":
                    extras.append(
                        f"Women 3L: Lingkar Dada (Chest Size) {r.get('F','112').rstrip('.0')} cm, "
                        f"Lebar Bahu (Shoulder Width) {r.get('B','44').rstrip('.0')} cm, "
                        f"Lingkar Pinggang {r.get('G','100').rstrip('.0')} cm, "
                        f"Lingkar Panggul {r.get('H','114').rstrip('.0')} cm, "
                        f"Lingkar Ketiak {r.get('E','26').rstrip('.0')} cm, "
                        f"Panjang Baju {r.get('I','73').rstrip('.0')} cm, "
                        f"Panjang Tangan 7/8 {r.get('D','52').rstrip('.0')} cm, "
                        f"Panjang Tangan Panjang {r.get('C','58').rstrip('.0')} cm."
                    )
                elif "All Size Armhole" in a_val:
                    extras.append(
                        "Women All Size Armhole (Kerung Lengan): Lingkar Dada (Chest Size) 120 cm, "
                        "Lebar Bahu (Shoulder Width) 44 cm, Panjang Tangan 52 cm, Panjang Baju 70-77 cm."
                    )
                    extras.append(
                        "Women All Size Arm Sleeves (Tangan Langsung): Lingkar Dada (Chest Size) 130 cm, "
                        "Panjang Tangan 52 cm (dari bahu), Panjang Baju 70-77 cm."
                    )
    except Exception:
        return []
    return extras


def build_complete_size_chart_text(
    size_chart_rows: list[dict[str, Any]],
    excel_path: Path | None = None,
) -> str:
    """Format size chart JSON (complete 15 rows or 12 DS rows + Excel fallback) into reference text."""
    lines: list[str] = ["Detail Size Chart Resmi Batik Riana Kesuma (satuan cm):"]
    has_women_3l = False
    has_all_size = False
    for row in size_chart_rows:
        gender = str(row["gender"])
        size = str(row["size"])
        if gender == "Women" and size == "3L":
            has_women_3l = True
        if "All Size" in size:
            has_all_size = True
        parts = [f"Lingkar Dada (Chest Size) {row['lingkar_dada_cm']} cm"]
        if row.get("lebar_bahu_cm") is not None:
            parts.append(f"Lebar Bahu (Shoulder Width) {row['lebar_bahu_cm']} cm")
        if row.get("panjang_baju_cm") is not None:
            parts.append(f"Panjang Baju {row['panjang_baju_cm']} cm")
        if row.get("lingkar_pinggang_cm") is not None:
            parts.append(f"Lingkar Pinggang {row['lingkar_pinggang_cm']} cm")
        if row.get("lingkar_panggul_cm") is not None:
            parts.append(f"Lingkar Panggul {row['lingkar_panggul_cm']} cm")
        if row.get("lingkar_ketiak_cm") is not None:
            parts.append(f"Lingkar Ketiak {row['lingkar_ketiak_cm']} cm")
        if row.get("panjang_tangan_pendek_cm") is not None:
            parts.append(f"Panjang Tangan Pendek {row['panjang_tangan_pendek_cm']} cm")
        if row.get("panjang_tangan_7_8_cm") is not None:
            parts.append(f"Panjang Tangan 7/8 {row['panjang_tangan_7_8_cm']} cm")
        if row.get("panjang_tangan_panjang_cm") is not None:
            parts.append(f"Panjang Tangan Panjang {row['panjang_tangan_panjang_cm']} cm")
        lines.append(f"- {gender} {size} ({row['size_id']}): " + ", ".join(parts) + ".")

    if excel_path is not None and not (has_women_3l and has_all_size):
        for extra in _parse_extra_size_chart_from_excel(excel_path):
            if ("Women 3L" in extra and has_women_3l) or ("All Size" in extra and has_all_size):
                continue
            lines.append(f"- {extra}")

    return "\n".join(lines)


def enrich_faq_text(faq: dict[str, Any], size_chart_text: str) -> str:
    """Enrich FAQ text_for_embedding; attach complete Size Chart details to FAQ-007."""
    base = str(faq.get("text_for_embedding", "")).strip()
    if faq.get("faq_id") == "FAQ-007" and size_chart_text:
        return (
            f"{base}\n{size_chart_text}\n"
            "Kata Kunci Ukuran: size chart, chest size, shoulder width, lingkar dada, ld, "
            "lebar bahu, all size, armhole, arm sleeves, men's size chart, women's size chart, XS, S, M, L, XL, 3L, 4L, 5L."
        )
    return base


def _tokenize_for_overlap(text: str) -> set[str]:
    norm = normalize_chat_text(text)
    return {tok for tok in _TOKEN_RE.findall(norm) if len(tok) >= 2 and tok not in _STOPWORDS_LIGHT}


def _lexical_overlap_score(query_tokens: set[str], doc_text: str) -> float:
    if not query_tokens:
        return 0.0
    doc_tokens = _tokenize_for_overlap(doc_text)
    if not doc_tokens:
        return 0.0
    overlap = len(query_tokens & doc_tokens)
    return overlap / len(query_tokens)


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return list(vec)
    return [v / norm for v in vec]


def read_embedding_meta(chroma_dir: Path) -> dict[str, Any] | None:
    meta_path = Path(chroma_dir) / EMBEDDING_META_FILENAME
    if not meta_path.exists():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def resolve_embedding_config(
    embedding_backend: str | None = None,
    embedding_model_name: str | None = None,
    chroma_dir: Path | None = None,
) -> tuple[str, str]:
    """Resolve (backend, model_name) from explicit args -> env vars -> chroma metadata -> default."""
    meta = read_embedding_meta(chroma_dir) if chroma_dir is not None else None
    backend = (
        embedding_backend
        or os.getenv("EMBEDDING_BACKEND")
        or (str(meta.get("backend")) if meta and meta.get("backend") else None)
        or DEFAULT_EMBEDDING_BACKEND
    ).strip().lower()
    if backend not in {"gemini", "local"}:
        backend = DEFAULT_EMBEDDING_BACKEND

    if embedding_model_name:
        model = embedding_model_name.strip()
    elif backend == "gemini":
        model = os.getenv("GEMINI_EMBEDDING_MODEL", GEMINI_EMBEDDING_MODEL_NAME).strip()
    else:
        model = os.getenv("LOCAL_EMBEDDING_MODEL", EMBEDDING_MODEL_NAME).strip()
    return backend, model


class TextEmbedder(Protocol):
    backend: str
    model_name: str

    def encode_documents(self, texts: list[str]) -> list[list[float]]: ...

    def encode_query(self, text: str) -> list[float]: ...


class LocalSentenceTransformerEmbedder:
    """Offline SentenceTransformers embedder (uses local PyTorch weights)."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        from sentence_transformers import SentenceTransformer

        self.backend = "local"
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._model.encode(texts, normalize_embeddings=True).tolist()

    def encode_query(self, text: str) -> list[float]:
        return self._model.encode(text, normalize_embeddings=True).tolist()


class GeminiApiEmbedder:
    """Lightweight Gemini Embedding API embedder (zero PyTorch RAM overhead)."""

    def __init__(
        self,
        model_name: str = GEMINI_EMBEDDING_MODEL_NAME,
        output_dimensionality: int = GEMINI_EMBEDDING_DIM,
        api_key: str | None = None,
        timeout_seconds: float = 12.0,
    ) -> None:
        from google import genai
        from google.genai import types

        self.backend = "gemini"
        self.model_name = model_name
        self.output_dimensionality = output_dimensionality
        self.timeout_seconds = timeout_seconds
        self._types = types

        resolved_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if not resolved_key:
            raise RuntimeError(
                "GEMINI_API_KEY belum dikonfigurasi untuk EMBEDDING_BACKEND=gemini."
            )
        self._client = genai.Client(api_key=resolved_key)
        self._cached_query_embed = lru_cache(maxsize=256)(self._encode_query_uncached)

    def _call_embed(self, contents: list[str], task_type: str) -> list[list[float]]:
        def _invoke():
            return self._client.models.embed_content(
                model=self.model_name,
                contents=contents,
                config=self._types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.output_dimensionality,
                ),
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_invoke)
            try:
                resp = future.result(timeout=self.timeout_seconds)
            except FutureTimeoutError as exc:
                raise TimeoutError(
                    f"Gemini embedding timeout (> {self.timeout_seconds:.0f}s)"
                ) from exc

        return [_l2_normalize(list(emb.values)) for emb in resp.embeddings]

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        batch_size = 50
        for idx in range(0, len(texts), batch_size):
            batch = texts[idx : idx + batch_size]
            vectors.extend(self._call_embed(batch, task_type="RETRIEVAL_DOCUMENT"))
        return vectors

    def _encode_query_uncached(self, text: str) -> tuple[float, ...]:
        vec = self._call_embed([text], task_type="RETRIEVAL_QUERY")[0]
        return tuple(vec)

    def encode_query(self, text: str) -> list[float]:
        return list(self._cached_query_embed(text))


def create_embedder(
    backend: str = DEFAULT_EMBEDDING_BACKEND,
    model_name: str | None = None,
) -> TextEmbedder:
    resolved_backend, resolved_model = resolve_embedding_config(backend, model_name)
    if resolved_backend == "gemini":
        return GeminiApiEmbedder(model_name=resolved_model)
    return LocalSentenceTransformerEmbedder(model_name=resolved_model)


class BatikRagRetriever:
    """Hybrid ChromaDB retriever supporting intent-aware multi-source search and exact ID lookup."""

    def __init__(
        self,
        chroma_dir: Path = DEFAULT_CHROMA_DIR,
        embedding_model_name: str | None = None,
        embedding_backend: str | None = None,
    ) -> None:
        import chromadb

        self.chroma_dir = Path(chroma_dir)
        self.embedding_backend, self.embedding_model_name = resolve_embedding_config(
            embedding_backend=embedding_backend,
            embedding_model_name=embedding_model_name,
            chroma_dir=self.chroma_dir,
        )
        self.embedder = create_embedder(
            backend=self.embedding_backend,
            model_name=self.embedding_model_name,
        )
        self.client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self.products_col = self.client.get_collection(PRODUCTS_COLLECTION)
        self.faqs_col = self.client.get_collection(FAQS_COLLECTION)

        # Build fast O(1) exact lookup map for products and FAQs (also powers lexical fallback)
        all_products = self.products_col.get(include=["documents", "metadatas"])
        self._products_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
        for pid, doc, meta in zip(
            all_products["ids"], all_products["documents"], all_products["metadatas"], strict=True
        ):
            self._products_by_id[str(pid).upper()] = (str(doc), dict(meta))

        all_faqs = self.faqs_col.get(include=["documents", "metadatas"])
        self._faqs_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
        for fid, doc, meta in zip(
            all_faqs["ids"], all_faqs["documents"], all_faqs["metadatas"], strict=True
        ):
            self._faqs_by_id[str(fid).upper()] = (str(doc), dict(meta))

    def _lexical_fallback_chunks(
        self,
        store: dict[str, tuple[str, dict[str, Any]]],
        query_tokens: set[str],
        n_results: int,
        source_boost: float = 0.0,
    ) -> list[RetrievedChunk]:
        scored: list[RetrievedChunk] = []
        for doc_id, (doc_text, meta) in store.items():
            lex = _lexical_overlap_score(query_tokens, doc_text)
            if lex <= 0.0:
                continue
            scored.append(
                RetrievedChunk(
                    source_id=str(meta["source_id"]),
                    source_type=str(meta["source_type"]),
                    product_id=meta.get("product_id") or None,
                    title=str(meta.get("title", doc_id)),
                    content=str(doc_text),
                    similarity=round(min(1.0, lex), 4),
                    hybrid_score=round(min(1.0, lex) + source_boost, 4),
                    match_type="lexical_fallback",
                    metadata=dict(meta),
                )
            )
        scored.sort(key=lambda c: (c.hybrid_score, c.similarity), reverse=True)
        return scored[:n_results]

    def _query_collection(
        self,
        collection: Any,
        query_embedding: list[float],
        n_results: int,
        query_tokens: set[str],
        source_boost: float = 0.0,
    ) -> list[RetrievedChunk]:
        count = collection.count()
        if count == 0 or n_results <= 0:
            return []
        res = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, count),
            include=["documents", "metadatas", "distances"],
        )
        chunks: list[RetrievedChunk] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        for doc_id, doc_text, meta, dist in zip(ids, docs, metas, dists, strict=True):
            # Chroma cosine distance = 1 - cosine_similarity
            cosine_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            lex = _lexical_overlap_score(query_tokens, doc_text)
            hybrid = round(cosine_sim + 0.14 * lex + source_boost, 4)
            chunks.append(
                RetrievedChunk(
                    source_id=str(meta["source_id"]),
                    source_type=str(meta["source_type"]),
                    product_id=meta.get("product_id") or None,
                    title=str(meta.get("title", doc_id)),
                    content=str(doc_text),
                    similarity=round(cosine_sim, 4),
                    hybrid_score=hybrid,
                    match_type="semantic_hybrid",
                    metadata=dict(meta),
                )
            )
        return chunks

    def retrieve(
        self,
        query: str,
        *,
        intent: str | None = None,
        product_id: str | None = None,
        top_k: int = 5,
        per_source_k: int = 6,
    ) -> RetrievalResult:
        normalized_query = normalize_chat_text(query)
        query_tokens = _tokenize_for_overlap(query)

        # 1. Exact ID detection (explicit product_id parameter + BRK-xxx in query text)
        requested_codes: list[str] = []
        unknown_product_id = False
        if product_id:
            code = product_id.strip().upper()
            if code in self._products_by_id:
                requested_codes.append(code)
            else:
                unknown_product_id = True

        for code in extract_product_codes(query):
            if code in self._products_by_id and code not in requested_codes:
                requested_codes.append(code)

        exact_chunks: list[RetrievedChunk] = []
        for code in requested_codes:
            doc_text, meta = self._products_by_id[code]
            exact_chunks.append(
                RetrievedChunk(
                    source_id=str(meta["source_id"]),
                    source_type="product",
                    product_id=code,
                    title=str(meta.get("title", code)),
                    content=doc_text,
                    similarity=1.0,
                    hybrid_score=1.25,
                    match_type="exact_id",
                    metadata=dict(meta),
                )
            )

        # 2. Semantic + lexical retrieval on BOTH collections (multi-source)
        # Subtle intent-aware boost so primary source leads without hiding secondary source
        prod_boost = 0.03 if intent == "product_search" else 0.0
        faq_boost = 0.04 if intent == "purchase_faq" else 0.0

        try:
            query_emb = self.embedder.encode_query(normalized_query)
            prod_chunks = self._query_collection(
                self.products_col, query_emb, per_source_k, query_tokens, source_boost=prod_boost
            )
            faq_chunks = self._query_collection(
                self.faqs_col, query_emb, per_source_k, query_tokens, source_boost=faq_boost
            )
        except Exception:
            # Graceful lexical fallback if embedding API is temporarily unreachable
            prod_chunks = self._lexical_fallback_chunks(
                self._products_by_id, query_tokens, per_source_k, source_boost=prod_boost
            )
            faq_chunks = self._lexical_fallback_chunks(
                self._faqs_by_id, query_tokens, per_source_k, source_boost=faq_boost
            )

        top_prod_sim = max((c.similarity for c in prod_chunks), default=0.0)
        top_faq_sim = max((c.similarity for c in faq_chunks), default=0.0)
        top_sim = max(top_prod_sim, top_faq_sim)

        # 3. Merge, deduplicate by source_id, and rank by hybrid_score
        merged_by_id: dict[str, RetrievedChunk] = {}
        for chunk in exact_chunks + prod_chunks + faq_chunks:
            existing = merged_by_id.get(chunk.source_id)
            if existing is None or chunk.hybrid_score > existing.hybrid_score:
                merged_by_id[chunk.source_id] = chunk

        ranked = sorted(
            merged_by_id.values(),
            key=lambda c: (c.hybrid_score, c.similarity),
            reverse=True,
        )

        # Guarantee multi-source representation when top_k >= 3 and both sources are strong
        selected = ranked[:top_k]
        if top_k >= 3:
            has_prod = any(c.source_type == "product" for c in selected)
            has_faq = any(c.source_type == "faq" for c in selected)
            if not has_faq and faq_chunks and faq_chunks[0].similarity >= 0.45:
                selected = selected[:-1] + [faq_chunks[0]]
            elif not has_prod and prod_chunks and prod_chunks[0].similarity >= 0.45:
                selected = selected[:-1] + [prod_chunks[0]]

        return RetrievalResult(
            query=query,
            normalized_query=normalized_query,
            intent=intent,
            chunks=selected,
            top_similarity=round(top_sim, 4),
            top_product_similarity=round(top_prod_sim, 4),
            top_faq_similarity=round(top_faq_sim, 4),
            exact_ids_found=requested_codes,
            unknown_product_id=unknown_product_id,
        )
