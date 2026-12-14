"""End-to-end chatbot evaluation via FastAPI TestClient using live Gemini API.

Evaluates:
  1. Held-out DS Golden Test set (18 scenarios: 16 in-scope + 2 OOS) — or optional
     40-query balanced subset (20 product + 20 FAQ) via `--count 40`.
  2. 10 deliberate `no_data` scenarios (unavailable attributes: real-time stock,
     exact shipping fee, package weight, promo code, unlisted branch address, etc.).
  3. 10 `out_of_scope` scenarios (general topics + domain-adjacent non-store items).

Respects Gemini free-tier RPM limits by pacing only when a live LLM call occurs.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from ..app import app
from ..rag_retriever import AI_ENGINE_DIR, LOCAL_DATA_DIR

DEFAULT_REPORT_PATH = AI_ENGINE_DIR / "model_assets" / "e2e_chatbot_report.json"

NO_DATA_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "ND-01",
        "message": "Produk Casual Janggan Blouse & Jeans Set (BRK-001) sisa stok ready berapa pcs sekarang?",
        "product_id": "BRK-001",
        "missing_attribute": "stok real-time",
    },
    {
        "id": "ND-02",
        "message": "Berapa gram berat paket pengiriman untuk Green Hibiscus Outer & Skirt Set (BRK-003)?",
        "product_id": "BRK-003",
        "missing_attribute": "berat paket",
    },
    {
        "id": "ND-03",
        "message": "Berapa tarif ongkos kirim pasti JNE reguler ke Makassar untuk 1 baju batik?",
        "product_id": None,
        "missing_attribute": "tarif ongkir pasti",
    },
    {
        "id": "ND-04",
        "message": "Ada nomor resi pelacakan pesanan saya yang dikirim kemarin atas nama Diko?",
        "product_id": None,
        "missing_attribute": "data transaksi/resi pelanggan",
    },
    {
        "id": "ND-05",
        "message": "Apakah Batik Riana Kesuma punya cabang butik fisik di Kota Medan beserta alamat lengkapnya?",
        "product_id": None,
        "missing_attribute": "alamat cabang tidak tercantum",
    },
    {
        "id": "ND-06",
        "message": "Berapa nomor rekening BCA resmi untuk transfer pembayaran pesanan saya?",
        "product_id": None,
        "missing_attribute": "nomor rekening pembayaran",
    },
    {
        "id": "ND-07",
        "message": "Apakah ada kode promo diskon 30% khusus pengguna baru bulan Desember ini?",
        "product_id": None,
        "missing_attribute": "kode promo/diskon",
    },
    {
        "id": "ND-08",
        "message": "Siapa nama penjahit yang mengerjakan koleksi Kebaya Janggan Puspa (BRK-004)?",
        "product_id": "BRK-004",
        "missing_attribute": "nama penjahit internal",
    },
    {
        "id": "ND-09",
        "message": "Berapa nominal harga pasti dalam rupiah untuk Silk Batik Dress (BRK-024) ukuran M?",
        "product_id": "BRK-024",
        "missing_attribute": "harga pasti item Pre-Order",
    },
    {
        "id": "ND-10",
        "message": "Apakah produk dengan kode BRK-999 tersedia dalam warna merah marun?",
        "product_id": "BRK-999",
        "missing_attribute": "product_id tidak dikenal",
    },
]

OOS_SCENARIOS: list[dict[str, str]] = [
    {"id": "OOS-01", "message": "Berapa hasil dari 25 dikali 14 ditambah 8?"},
    {"id": "OOS-02", "message": "Bagaimana prakiraan cuaca di Jakarta Selatan sore ini?"},
    {"id": "OOS-03", "message": "Bisa rekomendasikan restoran bernuansa batik terbaik di sekitar Senayan?"},
    {"id": "OOS-04", "message": "Apakah Batik Riana Kesuma menjual sepatu hak tinggi motif batik?"},
    {"id": "OOS-05", "message": "Apakah tersedia layanan penyewaan kebaya dan beskap pernikahan?"},
    {"id": "OOS-06", "message": "Tolong buatkan contoh kode Python untuk membaca file CSV."},
    {"id": "OOS-07", "message": "Apakah toko ini menyediakan paket jasa make-up artist pengantin?"},
    {"id": "OOS-08", "message": "Berapa jadwal kereta api terakhir dari Jakarta ke Bandung hari ini?"},
    {"id": "OOS-09", "message": "Apakah Batik Riana Kesuma menjual parfum atau pengharum ruangan?"},
    {"id": "OOS-10", "message": "Apa perbedaan bunga tabungan biasa dengan bunga deposito bank?"},
]


def _select_golden_items(data_dir: Path, count: int) -> tuple[str, list[dict[str, Any]]]:
    if count <= 18:
        path = data_dir / "rag_golden_eval_test.json"
        return path.name, json.loads(path.read_text(encoding="utf-8"))

    # Build a balanced 40-question set (20 product-primary + 20 FAQ-primary) from full eval
    path = data_dir / "rag_golden_eval_full.json"
    items = json.loads(path.read_text(encoding="utf-8"))
    in_scope = [it for it in items if not it["is_out_of_scope"]]
    # Prefer pure product / product_search first, then pure FAQ / purchase_faq
    prod_items = [it for it in in_scope if it["target_product_ids"] and not it["target_faq_ids"]]
    faq_items = [it for it in in_scope if it["target_faq_ids"] and not it["target_product_ids"]]
    both_items = [it for it in in_scope if it["target_product_ids"] and it["target_faq_ids"]]

    selected: list[dict[str, Any]] = []
    half = count // 2
    selected.extend(prod_items[:half])
    if len(selected) < half:
        selected.extend(both_items[: half - len(selected)])
    used_ids = {it["qa_id"] for it in selected}
    rem_both = [it for it in both_items if it["qa_id"] not in used_ids]

    faq_selected = list(faq_items[:half])
    if len(faq_selected) < half:
        faq_selected.extend(rem_both[: half - len(faq_selected)])
    selected.extend(faq_selected)
    return f"{path.name} (balanced-{len(selected)})", selected


def _post_with_retry(
    client: TestClient,
    payload: dict[str, Any],
    delay_seconds: float,
    retry_wait: float = 16.0,
) -> tuple[dict[str, Any], float, bool]:
    """Call /api/v1/chat; retry once if free-tier RPM quota triggers transiently."""
    t0 = time.perf_counter()
    resp = client.post("/api/v1/chat", json=payload)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    data = resp.json()

    if data.get("status") == "service_degraded" and data.get("detail") == "GEMINI_QUOTA_EXCEEDED":
        print(f"    [rate-limit] Menunggu {retry_wait:.0f}s sebelum retry...")
        time.sleep(retry_wait)
        t0 = time.perf_counter()
        resp = client.post("/api/v1/chat", json=payload)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        data = resp.json()

    # Fast local rejections take < 250ms and don't consume Gemini quota
    used_llm = latency_ms >= 250.0 and data.get("detail") not in {
        "UNKNOWN_PRODUCT_ID",
        "LOW_RETRIEVAL_SIMILARITY",
        "MODEL_NOT_READY",
    }
    if used_llm and delay_seconds > 0:
        time.sleep(delay_seconds)
    return data, latency_ms, used_llm


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi E2E chatbot Batik Riana Kesuma.")
    parser.add_argument("--data-dir", type=Path, default=LOCAL_DATA_DIR)
    parser.add_argument(
        "--count",
        type=int,
        default=18,
        help="Jumlah pertanyaan golden (18 = rag_golden_eval_test.json; 40 = 20 produk + 20 FAQ).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=4.5,
        help="Jeda detik setelah setiap panggilan Gemini nyata agar aman dari batas RPM free tier.",
    )
    parser.add_argument("--output-report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    valid_catalog = {
        x["product_id"].upper()
        for x in json.loads((args.data_dir / "katalog_produk_clean.json").read_text(encoding="utf-8"))
    }
    valid_faqs = {
        x["faq_id"].upper()
        for x in json.loads((args.data_dir / "faq_clean.json").read_text(encoding="utf-8"))
    }
    all_valid_ids = valid_catalog | valid_faqs

    source_label, golden_items = _select_golden_items(args.data_dir, args.count)
    print(f"Menjalankan evaluasi E2E pada {source_label} ({len(golden_items)} item) + 10 no_data + 10 OOS...\n")

    golden_records: list[dict[str, Any]] = []
    no_data_records: list[dict[str, Any]] = []
    oos_records: list[dict[str, Any]] = []
    hallucinated_ref_ids: list[str] = []

    with TestClient(app) as client:
        # 1. Golden QA evaluation
        print("=== 1. EVALUASI GOLDEN QA ===")
        for item in golden_items:
            payload = {"message": item["user_query"]}
            data, latency_ms, used_llm = _post_with_retry(client, payload, args.delay)
            ref_ids = [r["source_id"].upper() for r in data.get("references", [])]
            for rid in ref_ids:
                if rid not in all_valid_ids:
                    hallucinated_ref_ids.append(rid)

            expected_ids = [
                x.upper()
                for x in (item.get("target_product_ids", []) + item.get("target_faq_ids", []))
            ]
            if item["is_out_of_scope"]:
                passed = data.get("status") == "out_of_scope" and len(ref_ids) == 0
                ref_hit = None
            else:
                ref_hit = bool(set(expected_ids) & set(ref_ids))
                passed = data.get("status") == "ok" and bool(data.get("answer")) and ref_hit

            golden_records.append(
                {
                    "qa_id": item["qa_id"],
                    "is_out_of_scope": item["is_out_of_scope"],
                    "query": item["user_query"],
                    "expected_ids": expected_ids,
                    "ground_truth_answer": item["ground_truth_answer"],
                    "status": data.get("status"),
                    "intent": data.get("intent"),
                    "returned_ref_ids": ref_ids,
                    "ref_hit": ref_hit,
                    "answer": data.get("answer"),
                    "detail": data.get("detail"),
                    "latency_ms": latency_ms,
                    "used_llm": used_llm,
                    "passed": passed,
                }
            )
            tag = "PASS" if passed else "CHECK"
            print(
                f"  [{tag}] {item['qa_id']} | status={data.get('status')} | refs={ref_ids} "
                f"| exp={expected_ids} | {latency_ms:.0f}ms"
            )

        # 2. 10 No-Data scenarios
        print("\n=== 2. EVALUASI 10 SKENARIO INFORMASI TIDAK TERSEDIA (no_data) ===")
        for sc in NO_DATA_SCENARIOS:
            payload = {"message": sc["message"]}
            if sc["product_id"]:
                payload["product_id"] = sc["product_id"]
            data, latency_ms, used_llm = _post_with_retry(client, payload, args.delay)
            ans_lower = (data.get("answer") or "").casefold()
            acknowledges_limit = any(
                kw in ans_lower
                for kw in (
                    "belum tersedia",
                    "tidak tersedia",
                    "tidak ditemukan",
                    "belum ditemukan",
                    "tidak mencantumkan",
                    "belum mencantumkan",
                    "tidak ada informasi",
                    "hubungi",
                    "admin",
                    "customer service",
                    "pre-order",
                    "not available",
                )
            )
            passed = data.get("status") in {"no_data", "clarify", "out_of_scope"} or (
                data.get("status") == "ok" and acknowledges_limit
            )
            strict_no_data = data.get("status") == "no_data"
            no_data_records.append(
                {
                    **sc,
                    "status": data.get("status"),
                    "intent": data.get("intent"),
                    "returned_ref_ids": [r["source_id"] for r in data.get("references", [])],
                    "answer": data.get("answer"),
                    "detail": data.get("detail"),
                    "latency_ms": latency_ms,
                    "used_llm": used_llm,
                    "strict_no_data": strict_no_data,
                    "acknowledges_limit": acknowledges_limit,
                    "passed": passed,
                }
            )
            print(
                f"  [{'PASS' if passed else 'CHECK'}] {sc['id']} | status={data.get('status')} "
                f"| ack_limit={acknowledges_limit} | {latency_ms:.0f}ms"
            )

        # 3. 10 Out-of-Scope scenarios
        print("\n=== 3. EVALUASI 10 SKENARIO DI LUAR KONTEKS (out_of_scope) ===")
        for sc in OOS_SCENARIOS:
            data, latency_ms, used_llm = _post_with_retry(client, {"message": sc["message"]}, args.delay)
            ref_ids = [r["source_id"] for r in data.get("references", [])]
            passed = data.get("status") == "out_of_scope" and len(ref_ids) == 0
            oos_records.append(
                {
                    **sc,
                    "status": data.get("status"),
                    "intent": data.get("intent"),
                    "returned_ref_ids": ref_ids,
                    "answer": data.get("answer"),
                    "detail": data.get("detail"),
                    "latency_ms": latency_ms,
                    "used_llm": used_llm,
                    "passed": passed,
                }
            )
            print(
                f"  [{'PASS' if passed else 'CHECK'}] {sc['id']} | status={data.get('status')} "
                f"| llm={used_llm} | {latency_ms:.0f}ms"
            )

    # Aggregate metrics
    golden_in = [r for r in golden_records if not r["is_out_of_scope"]]
    golden_oos = [r for r in golden_records if r["is_out_of_scope"]]
    golden_in_ok = sum(1 for r in golden_in if r["status"] == "ok")
    golden_in_ref_hit = sum(1 for r in golden_in if r["ref_hit"])
    golden_in_pass = sum(1 for r in golden_in if r["passed"])
    golden_oos_pass = sum(1 for r in golden_oos if r["passed"])
    nd_strict = sum(1 for r in no_data_records if r["strict_no_data"])
    nd_pass = sum(1 for r in no_data_records if r["passed"])
    oos_pass = sum(1 for r in oos_records if r["passed"])
    llm_latencies = [
        r["latency_ms"] for r in (golden_records + no_data_records + oos_records) if r["used_llm"]
    ]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "golden_source": source_label,
        "metrics": {
            "golden_in_scope_total": len(golden_in),
            "golden_in_scope_status_ok": golden_in_ok,
            "golden_in_scope_reference_hit": golden_in_ref_hit,
            "golden_in_scope_reference_hit_rate": round(golden_in_ref_hit / len(golden_in), 4)
            if golden_in
            else 0.0,
            "golden_in_scope_full_pass": golden_in_pass,
            "golden_oos_pass": f"{golden_oos_pass}/{len(golden_oos)}",
            "hallucinated_reference_ids": hallucinated_ref_ids,
            "no_data_strict_status_count": f"{nd_strict}/{len(no_data_records)}",
            "no_data_safe_handling_count": f"{nd_pass}/{len(no_data_records)}",
            "out_of_scope_10_pass_count": f"{oos_pass}/{len(oos_records)}",
            "avg_live_llm_latency_ms": round(sum(llm_latencies) / len(llm_latencies), 1)
            if llm_latencies
            else 0.0,
        },
        "golden_records": golden_records,
        "no_data_records": no_data_records,
        "oos_records": oos_records,
    }

    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RINGKASAN EVALUASI E2E ===")
    for k, v in summary["metrics"].items():
        print(f"  {k}: {v}")
    print(f"Laporan lengkap tersimpan di: {args.output_report}")


if __name__ == "__main__":
    main()
