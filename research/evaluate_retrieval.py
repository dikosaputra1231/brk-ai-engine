"""Evaluate ChromaDB RAG retrieval Hit@3, Recall@3, MRR, and OOS similarity calibration.

Evaluates against DS rag_golden_eval_full.json (85 in-scope + 15 OOS) and
rag_golden_eval_test.json (16 in-scope + 2 OOS), including Product-targeted vs
FAQ-targeted breakdowns and end-to-end Intent + Retrieval routing evaluation.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from dotenv import load_dotenv

from ..rag_retriever import (
    AI_ENGINE_DIR,
    DEFAULT_CHROMA_DIR,
    LOCAL_DATA_DIR,
    BatikRagRetriever,
)

load_dotenv(AI_ENGINE_DIR / ".env", override=False)

DEFAULT_INTENT_MODEL = AI_ENGINE_DIR / "model_assets" / "intent_model.joblib"
DEFAULT_REPORT_PATH = AI_ENGINE_DIR / "model_assets" / "rag_retrieval_report.json"


def _compute_metrics(records: list[dict[str, Any]], k: int = 3) -> dict[str, Any]:
    if not records:
        return {"n": 0, "hit_at_k": 0.0, "recall_at_k": 0.0, "mrr_at_k": 0.0}

    hits = 0
    recalls: list[float] = []
    rrs: list[float] = []
    for rec in records:
        expected = set(rec["expected_ids"])
        retrieved = rec["retrieved_ids"][:k]
        matched = [rid for rid in retrieved if rid in expected]
        if matched:
            hits += 1
        recalls.append(len(set(matched)) / len(expected))
        rr = 0.0
        for rank, rid in enumerate(retrieved, start=1):
            if rid in expected:
                rr = 1.0 / rank
                break
        rrs.append(rr)

    n = len(records)
    return {
        "n": n,
        "hits": hits,
        "hit_at_k": round(hits / n, 4),
        "recall_at_k": round(sum(recalls) / n, 4),
        "mrr_at_k": round(sum(rrs) / n, 4),
    }


def evaluate_eval_file(
    retriever: BatikRagRetriever,
    intent_model: Any,
    eval_path: Path,
    top_k: int = 5,
) -> dict[str, Any]:
    items = json.loads(eval_path.read_text(encoding="utf-8"))
    in_scope_records: list[dict[str, Any]] = []
    product_targeted_records: list[dict[str, Any]] = []
    faq_targeted_records: list[dict[str, Any]] = []
    oos_records: list[dict[str, Any]] = []

    for item in items:
        query = item["user_query"]
        pred_info = intent_model.predict_with_scores([query])[0]
        pred_intent = str(pred_info["intent"])
        pred_score = float(pred_info["score"])

        # Always run retrieval to measure both retrieval quality and OOS similarity calibration
        res = retriever.retrieve(
            query,
            intent=pred_intent if pred_intent != "out_of_scope" else None,
            top_k=top_k,
        )
        retrieved_all_ids = [c.source_id for c in res.chunks]
        retrieved_prod_ids = [c.source_id for c in res.chunks if c.source_type == "product"]
        retrieved_faq_ids = [c.source_id for c in res.chunks if c.source_type == "faq"]

        if item["is_out_of_scope"]:
            oos_records.append(
                {
                    "qa_id": item["qa_id"],
                    "query": query,
                    "predicted_intent": pred_intent,
                    "intent_score": pred_score,
                    "top_similarity": res.top_similarity,
                    "top_3_ids": retrieved_all_ids[:3],
                }
            )
            continue

        target_prods = [str(x).upper() for x in item.get("target_product_ids", [])]
        target_faqs = [str(x).upper() for x in item.get("target_faq_ids", [])]
        expected_union = list(dict.fromkeys(target_prods + target_faqs))

        rec = {
            "qa_id": item["qa_id"],
            "split": item["split"],
            "query": query,
            "predicted_intent": pred_intent,
            "intent_score": pred_score,
            "expected_ids": expected_union,
            "retrieved_ids": retrieved_all_ids,
            "top_similarity": res.top_similarity,
            "exact_ids_found": res.exact_ids_found,
        }
        in_scope_records.append(rec)

        if target_prods:
            # Query products-only top-3 for clean Product-targeted Hit@3
            prod_only = retriever.retrieve(query, intent="product_search", top_k=top_k)
            prod_only_ids = [c.source_id for c in prod_only.chunks if c.source_type == "product"]
            product_targeted_records.append(
                {
                    "qa_id": item["qa_id"],
                    "query": query,
                    "expected_ids": target_prods,
                    "retrieved_ids": prod_only_ids,
                    "combined_retrieved_ids": retrieved_all_ids,
                }
            )
        if target_faqs:
            faq_only = retriever.retrieve(query, intent="purchase_faq", top_k=top_k)
            faq_only_ids = [c.source_id for c in faq_only.chunks if c.source_type == "faq"]
            faq_targeted_records.append(
                {
                    "qa_id": item["qa_id"],
                    "query": query,
                    "expected_ids": target_faqs,
                    "retrieved_ids": faq_only_ids,
                    "combined_retrieved_ids": retrieved_all_ids,
                }
            )

    overall_hit3 = _compute_metrics(in_scope_records, k=3)
    overall_hit5 = _compute_metrics(in_scope_records, k=5)
    product_hit3 = _compute_metrics(product_targeted_records, k=3)
    faq_hit3 = _compute_metrics(faq_targeted_records, k=3)

    misses_at_3 = [
        {
            "qa_id": r["qa_id"],
            "query": r["query"],
            "predicted_intent": r["predicted_intent"],
            "expected_ids": r["expected_ids"],
            "top_3_retrieved": r["retrieved_ids"][:3],
            "top_similarity": r["top_similarity"],
        }
        for r in in_scope_records
        if not (set(r["expected_ids"]) & set(r["retrieved_ids"][:3]))
    ]

    # Calibrate OOS similarity guardrails (comparing pure semantic top_similarity distribution)
    in_sims = [r["top_similarity"] for r in in_scope_records]
    oos_sims = [r["top_similarity"] for r in oos_records]
    oos_rejected_by_intent = sum(1 for r in oos_records if r["predicted_intent"] == "out_of_scope")
    threshold_sweep = []
    for thr in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        oos_caught = sum(
            1
            for r in oos_records
            if r["predicted_intent"] == "out_of_scope" or r["top_similarity"] < thr
        )
        in_false_reject = sum(1 for r in in_scope_records if r["top_similarity"] < thr)
        threshold_sweep.append(
            {
                "similarity_threshold": thr,
                "oos_caught": oos_caught,
                "oos_total": len(oos_records),
                "oos_recall": round(oos_caught / len(oos_records), 4) if oos_records else 0.0,
                "in_scope_false_reject": in_false_reject,
                "in_scope_total": len(in_scope_records),
            }
        )

    return {
        "eval_file": eval_path.name,
        "total_queries": len(items),
        "in_scope_overall_at_3": overall_hit3,
        "in_scope_overall_at_5": overall_hit5,
        "product_targeted_at_3": product_hit3,
        "faq_targeted_at_3": faq_hit3,
        "misses_at_3_count": len(misses_at_3),
        "misses_at_3": misses_at_3,
        "oos_analysis": {
            "total_oos": len(oos_records),
            "rejected_by_intent_model": oos_rejected_by_intent,
            "in_scope_sim_min_avg_max": [
                round(min(in_sims), 4),
                round(sum(in_sims) / len(in_sims), 4),
                round(max(in_sims), 4),
            ]
            if in_sims
            else [],
            "oos_sim_min_avg_max": [
                round(min(oos_sims), 4),
                round(sum(oos_sims) / len(oos_sims), 4),
                round(max(oos_sims), 4),
            ]
            if oos_sims
            else [],
            "threshold_sweep": threshold_sweep,
            "oos_details": oos_records,
        },
    }


def _print_summary(title: str, result: dict[str, Any]) -> None:
    ov3 = result["in_scope_overall_at_3"]
    ov5 = result["in_scope_overall_at_5"]
    pr3 = result["product_targeted_at_3"]
    fq3 = result["faq_targeted_at_3"]
    oos = result["oos_analysis"]
    print(f"\n=== {title} ({result['eval_file']}) ===")
    print(
        f"  Overall In-Scope Hit@3 : {ov3['hits']}/{ov3['n']} = {ov3['hit_at_k']:.4f} "
        f"(Recall@3={ov3['recall_at_k']:.4f}, MRR@3={ov3['mrr_at_k']:.4f})"
    )
    print(
        f"  Overall In-Scope Hit@5 : {ov5['hits']}/{ov5['n']} = {ov5['hit_at_k']:.4f} "
        f"(Recall@5={ov5['recall_at_k']:.4f})"
    )
    print(
        f"  Product-Targeted Hit@3 : {pr3['hits']}/{pr3['n']} = {pr3['hit_at_k']:.4f} "
        f"(MRR@3={pr3['mrr_at_k']:.4f})"
    )
    print(
        f"  FAQ-Targeted Hit@3     : {fq3['hits']}/{fq3['n']} = {fq3['hit_at_k']:.4f} "
        f"(MRR@3={fq3['mrr_at_k']:.4f})"
    )
    print(
        f"  OOS ({oos['total_oos']}): tertolak oleh intent model={oos['rejected_by_intent_model']}/{oos['total_oos']} | "
        f"in_scope sim min/avg/max={oos['in_scope_sim_min_avg_max']} | "
        f"oos sim min/avg/max={oos['oos_sim_min_avg_max']}"
    )
    if result["misses_at_3"]:
        print(f"  Misses @3 ({len(result['misses_at_3'])}):")
        for m in result["misses_at_3"][:10]:
            print(
                f"    [{m['qa_id']}] expected={m['expected_ids']} | got={m['top_3_retrieved']} | {m['query']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi Hit@3 RAG ChromaDB.")
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--intent-model", type=Path, default=DEFAULT_INTENT_MODEL)
    parser.add_argument("--data-dir", type=Path, default=LOCAL_DATA_DIR)
    parser.add_argument("--output-report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--embedding-backend", type=str, choices=["gemini", "local"], default=None)
    parser.add_argument("--embedding-model", type=str, default=None)
    args = parser.parse_args()

    retriever = BatikRagRetriever(
        chroma_dir=args.chroma_dir,
        embedding_backend=args.embedding_backend,
        embedding_model_name=args.embedding_model,
    )
    intent_model = joblib.load(args.intent_model)

    full_res = evaluate_eval_file(
        retriever, intent_model, args.data_dir / "rag_golden_eval_full.json", top_k=5
    )
    test_res = evaluate_eval_file(
        retriever, intent_model, args.data_dir / "rag_golden_eval_test.json", top_k=5
    )

    _print_summary("RAG GOLDEN FULL", full_res)
    _print_summary("RAG GOLDEN TEST (HELD-OUT)", test_res)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_backend": retriever.embedding_backend,
        "embedding_model": retriever.embedding_model_name,
        "chroma_dir": str(args.chroma_dir.relative_to(AI_ENGINE_DIR.parent)).replace("\\", "/"),
        "full_eval": full_res,
        "test_eval": test_res,
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nLaporan evaluasi retrieval tersimpan di: {args.output_report}")


if __name__ == "__main__":
    main()
