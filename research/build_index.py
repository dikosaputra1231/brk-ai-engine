"""Build persistent ChromaDB index from cleaned DS catalog, FAQ, and Size Chart.

Populates two cosine-space collections in ai_engine/model_assets/chroma/:
  - products (44 items: BRK-001..BRK-044)
  - faqs     (32 items: FAQ-001..FAQ-032, with complete Size Chart embedded in FAQ-007)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from dotenv import load_dotenv

from ..rag_retriever import (
    AI_ENGINE_DIR,
    DEFAULT_CHROMA_DIR,
    EMBEDDING_META_FILENAME,
    FAQS_COLLECTION,
    KNOWLEDGE_DATA_DIR,
    LOCAL_DATA_DIR,
    PRODUCTS_COLLECTION,
    build_complete_size_chart_text,
    create_embedder,
    enrich_faq_text,
    enrich_product_text,
    resolve_embedding_config,
)

load_dotenv(AI_ENGINE_DIR / ".env", override=False)

WORKSPACE_ROOT = AI_ENGINE_DIR.parent


def _resolve_default_data_dir() -> Path:
    if (KNOWLEDGE_DATA_DIR / "katalog_produk_clean.json").exists():
        return KNOWLEDGE_DATA_DIR
    return LOCAL_DATA_DIR


def build_chroma_index(
    data_dir: Path | None = None,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    embedding_model_name: str | None = None,
    excel_fallback_path: Path | None = WORKSPACE_ROOT / "katalog_produk_brk.xlsx",
    embedding_backend: str | None = None,
) -> dict[str, int | str]:
    import chromadb

    resolved_backend, resolved_model = resolve_embedding_config(
        embedding_backend=embedding_backend,
        embedding_model_name=embedding_model_name,
    )
    resolved_dir = data_dir if data_dir is not None else _resolve_default_data_dir()
    katalog_path = resolved_dir / "katalog_produk_clean.json"
    faq_path = resolved_dir / "faq_clean.json"
    size_chart_path = (
        resolved_dir / "size_chart_complete.json"
        if (resolved_dir / "size_chart_complete.json").exists()
        else resolved_dir / "size_chart_clean.json"
    )

    for required in (katalog_path, faq_path, size_chart_path):
        if not required.exists():
            raise FileNotFoundError(
                f"File data tidak ditemukan: {required}. Pastikan ai_engine/data/knowledge/ "
                "atau ai_engine/data/local/ tersedia."
            )

    products = json.loads(katalog_path.read_text(encoding="utf-8"))
    faqs = json.loads(faq_path.read_text(encoding="utf-8"))
    size_chart = json.loads(size_chart_path.read_text(encoding="utf-8"))

    size_chart_text = build_complete_size_chart_text(size_chart, excel_fallback_path)

    print(f"Memuat embedder [{resolved_backend}]: {resolved_model} ...")
    embedder = create_embedder(backend=resolved_backend, model_name=resolved_model)

    if chroma_dir.exists():
        shutil.rmtree(chroma_dir)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(chroma_dir))
    products_col = client.create_collection(
        name=PRODUCTS_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    faqs_col = client.create_collection(
        name=FAQS_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    # 1. Index 44 products
    prod_ids: list[str] = []
    prod_docs: list[str] = []
    prod_metas: list[dict[str, object]] = []
    for item in products:
        pid = str(item["product_id"]).strip().upper()
        prod_ids.append(pid)
        prod_docs.append(enrich_product_text(item))
        prod_metas.append(
            {
                "source_id": pid,
                "source_type": "product",
                "product_id": pid,
                "title": str(item["nama_produk"]),
                "kategori": str(item["kategori"]),
                "sub_kategori": str(item.get("sub_kategori") or ""),
                "bahan_utama": str(item["bahan_utama"]),
                "warna": str(item["warna"]),
                "harga_display": str(item["harga_display"]),
                "harga_min": int(item["harga_min"]) if item.get("harga_min") is not None else -1,
                "harga_max": int(item["harga_max"]) if item.get("harga_max") is not None else -1,
                "is_preorder": bool(item["is_preorder"]),
                "link_produk": str(item.get("link_produk") or ""),
                "data_origin": "ds_scraped_clean",
            }
        )

    prod_embeddings = embedder.encode_documents(prod_docs)
    products_col.add(
        ids=prod_ids,
        documents=prod_docs,
        metadatas=prod_metas,
        embeddings=prod_embeddings,
    )

    # 2. Index 32 FAQs (with full Size Chart merged into FAQ-007)
    faq_ids: list[str] = []
    faq_docs: list[str] = []
    faq_metas: list[dict[str, object]] = []
    for item in faqs:
        fid = str(item["faq_id"]).strip().upper()
        faq_ids.append(fid)
        faq_docs.append(enrich_faq_text(item, size_chart_text))
        faq_metas.append(
            {
                "source_id": fid,
                "source_type": "faq",
                "product_id": "",
                "title": str(item["pertanyaan"]),
                "topik": str(item["topik"]),
                "produk_terkait": str(item.get("produk_terkait") or ""),
                "status_faq": str(item.get("status_faq") or "Aktif"),
                "data_origin": "ds_curated_faq",
            }
        )

    faq_embeddings = embedder.encode_documents(faq_docs)
    faqs_col.add(
        ids=faq_ids,
        documents=faq_docs,
        metadatas=faq_metas,
        embeddings=faq_embeddings,
    )

    embed_dim = len(prod_embeddings[0]) if prod_embeddings else 0
    meta_payload = {
        "backend": resolved_backend,
        "model": resolved_model,
        "dimension": embed_dim,
        "products_indexed": products_col.count(),
        "faqs_indexed": faqs_col.count(),
    }
    (chroma_dir / EMBEDDING_META_FILENAME).write_text(
        json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "chroma_dir": str(chroma_dir),
        "embedding_backend": resolved_backend,
        "embedding_model": resolved_model,
        "embedding_dim": embed_dim,
        "products_indexed": products_col.count(),
        "faqs_indexed": faqs_col.count(),
        "size_chart_rows_merged_into_faq007": len(size_chart),
        "size_chart_has_women_3l": "Women 3L" in size_chart_text,
        "size_chart_has_all_size": "All Size Armhole" in size_chart_text,
    }
    print("Indeks ChromaDB berhasil dibangun:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Bangun indeks ChromaDB untuk katalog dan FAQ.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--embedding-backend", type=str, choices=["gemini", "local"], default=None)
    parser.add_argument("--embedding-model", type=str, default=None)
    args = parser.parse_args()
    build_chroma_index(
        data_dir=args.data_dir,
        chroma_dir=args.chroma_dir,
        embedding_model_name=args.embedding_model,
        embedding_backend=args.embedding_backend,
    )


if __name__ == "__main__":
    main()
