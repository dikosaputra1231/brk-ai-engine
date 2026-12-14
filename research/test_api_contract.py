"""Automated API contract, input validation, error simulation, OOS, and live Gemini tests.

Uses FastAPI TestClient to exercise the full HTTP + Pydantic + lifespan + RAG stack.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from ..app import app
from ..services.chat import get_chatbot_service
from ..services.gemini_generator import GeminiGenerationError

AI_ENGINE_DIR = Path(__file__).resolve().parents[1]
REPORT_PATH = AI_ENGINE_DIR / "model_assets" / "api_contract_test_report.json"


class _FailingGenerator:
    """Stub generator simulating Gemini timeout, quota 429, or provider outages."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        self.is_configured = True
        self.model_name = "stub-failing-model"

    def generate(self, **kwargs):  # noqa: ANN003
        raise GeminiGenerationError(self.code, self.message)


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


def run_tests() -> dict[str, Any]:
    results: list[CheckResult] = []
    live_samples: list[dict[str, Any]] = []

    def record(name: str, condition: bool, detail: str) -> None:
        results.append(CheckResult(name=name, passed=bool(condition), detail=detail))
        mark = "PASS" if condition else "FAIL"
        print(f"[{mark}] {name}: {detail}")

    with TestClient(app) as client:
        # 1. Root, Health & OpenAPI/Swagger
        r_root = client.get("/")
        root_data = r_root.json()
        record(
            "root_endpoint",
            r_root.status_code == 200
            and root_data.get("endpoints", {}).get("chat") == "/api/v1/chat"
            and root_data.get("endpoints", {}).get("docs") == "/docs",
            f"HTTP {r_root.status_code} | service={root_data.get('service')}",
        )

        r_health = client.get("/health")
        hdata = r_health.json()
        record(
            "health_endpoint",
            r_health.status_code == 200
            and hdata.get("status") == "ok"
            and hdata.get("mode") == "model"
            and hdata.get("ready") is True
            and hdata.get("products_indexed") == 44
            and hdata.get("faqs_indexed") == 32,
            f"HTTP {r_health.status_code} | {hdata}",
        )

        r_docs = client.get("/docs")
        r_openapi = client.get("/openapi.json")
        record(
            "swagger_openapi_docs",
            r_docs.status_code == 200 and r_openapi.status_code == 200,
            f"/docs={r_docs.status_code}, /openapi.json={r_openapi.status_code}",
        )

        # 2. Invalid input validation (HTTP 422)
        invalid_payloads = [
            ("empty_message", {"message": ""}),
            ("whitespace_message", {"message": "   "}),
            ("missing_message", {}),
            ("extra_field", {"message": "Halo", "unexpected": True}),
            ("wrong_type_message", {"message": 12345}),
            ("too_long_message", {"message": "a" * 1001}),
        ]
        for label, payload in invalid_payloads:
            resp = client.post("/api/v1/chat", json=payload)
            record(
                f"validation_422_{label}",
                resp.status_code == 422,
                f"HTTP {resp.status_code}",
            )

        # 3. Unknown product_id -> HTTP 200, status=no_data, 0 references
        resp_unk = client.post(
            "/api/v1/chat",
            json={"message": "Bahannya apa ya?", "product_id": "BRK-999"},
        )
        unk_data = resp_unk.json()
        record(
            "unknown_product_id",
            resp_unk.status_code == 200
            and unk_data.get("status") == "no_data"
            and unk_data.get("references") == []
            and unk_data.get("mode") == "model",
            f"status={unk_data.get('status')}, detail={unk_data.get('detail')}",
        )

        # 3b. Optional X-API-Key protection (enforced ONLY when AI_ENGINE_API_KEY env is set)
        prev_key = os.environ.get("AI_ENGINE_API_KEY")
        try:
            os.environ["AI_ENGINE_API_KEY"] = "test-secret-key-123"
            r_no_key = client.post("/api/v1/chat", json={"message": "Berapa 2 + 2?"})
            r_bad_key = client.post(
                "/api/v1/chat",
                json={"message": "Berapa 2 + 2?"},
                headers={"X-API-Key": "wrong-key"},
            )
            r_ok_key = client.post(
                "/api/v1/chat",
                json={"message": "Berapa tiket kereta ke Bandung hari ini?"},
                headers={"X-API-Key": "test-secret-key-123"},
            )
            record(
                "optional_api_key_guard",
                r_no_key.status_code == 401
                and r_bad_key.status_code == 401
                and r_ok_key.status_code == 200,
                f"no_key={r_no_key.status_code}, bad_key={r_bad_key.status_code}, ok_key={r_ok_key.status_code}",
            )
        finally:
            if prev_key is None:
                os.environ.pop("AI_ENGINE_API_KEY", None)
            else:
                os.environ["AI_ENGINE_API_KEY"] = prev_key

        # 4. Simulated Gemini failures (timeout, quota 429, provider outage)
        service = get_chatbot_service()
        real_generator = service.generator
        try:
            for code, msg in [
                ("GEMINI_TIMEOUT", "Simulated 15s timeout"),
                ("GEMINI_QUOTA_EXCEEDED", "Simulated HTTP 429 RESOURCE_EXHAUSTED"),
                ("GEMINI_PROVIDER_ERROR", "Simulated upstream 503 outage"),
            ]:
                service.generator = _FailingGenerator(code, msg)
                resp_err = client.post(
                    "/api/v1/chat",
                    json={"message": "Ada dress batik sutra warna biru?"},
                )
                edata = resp_err.json()
                record(
                    f"graceful_degradation_{code.lower()}",
                    resp_err.status_code == 200
                    and edata.get("status") == "service_degraded"
                    and edata.get("detail") == code
                    and len(edata.get("references", [])) > 0
                    and bool(edata.get("answer")),
                    f"status={edata.get('status')}, detail={edata.get('detail')}, refs={[r['source_id'] for r in edata.get('references', [])]}",
                )
        finally:
            service.generator = real_generator

        # 5. 10 Out-of-scope checks (fast, mostly 0 Gemini calls)
        oos_queries = [
            "Berapa tiket kereta ke Bandung hari ini?",
            "Bagaimana prakiraan cuaca di Jakarta Selatan hari ini?",
            "Ada jual sepatu hak tinggi motif batik gak?",
            "Apakah tersedia layanan penyewaan kebaya pengantin?",
            "Apakah Batik Riana Kesuma menjual parfum atau pengharum ruangan?",
            "Bagaimana cara memasak nasi goreng sederhana?",
            "Tolong buatkan contoh kode Python untuk sorting array.",
            "Apakah tersedia jasa make-up artist pengantin?",
            "Berapa nilai tukar dolar Amerika hari ini?",
            "Apakah toko ini menjual laptop gaming atau smartphone?",
        ]
        oos_passed = 0
        for q in oos_queries:
            resp_oos = client.post("/api/v1/chat", json={"message": q})
            odata = resp_oos.json()
            if resp_oos.status_code == 200 and odata.get("status") == "out_of_scope" and odata.get("references") == []:
                oos_passed += 1
        record(
            "out_of_scope_10_queries",
            oos_passed == len(oos_queries),
            f"{oos_passed}/{len(oos_queries)} ditolak sopan dengan status=out_of_scope & references=[]",
        )

        # 6. 3 Live Gemini API calls via FastAPI endpoint
        live_tests = [
            (
                "live_product_search_id",
                {"message": "Ada rekomendasi busana batik sutra untuk acara formal resepsi pernikahan?"},
                {"ok"},
            ),
            (
                "live_product_detail_explicit_id",
                {"message": "bhnnya apa sm harganya brp min?", "product_id": "BRK-004"},
                {"ok"},
            ),
            (
                "live_size_chart_en",
                {"message": "According to the Men's Size Chart, what are the chest size and shoulder width for size L?"},
                {"ok"},
            ),
        ]
        for idx, (label, payload, expected_statuses) in enumerate(live_tests):
            if idx > 0:
                time.sleep(2.0)
            t0 = time.perf_counter()
            resp_live = client.post("/api/v1/chat", json=payload)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            ldata = resp_live.json()
            ok = (
                resp_live.status_code == 200
                and ldata.get("status") in expected_statuses
                and ldata.get("mode") == "model"
                and len(ldata.get("references", [])) > 0
                and bool(ldata.get("answer"))
            )
            record(
                label,
                ok,
                f"status={ldata.get('status')}, intent={ldata.get('intent')}, "
                f"refs={[r['source_id'] for r in ldata.get('references', [])]}, latency={elapsed_ms}ms",
            )
            live_samples.append(
                {
                    "test": label,
                    "request": payload,
                    "response": ldata,
                    "latency_ms": elapsed_ms,
                }
            )

    passed_count = sum(1 for r in results if r.passed)
    summary = {
        "passed": passed_count,
        "total": len(results),
        "all_passed": passed_count == len(results),
        "checks": [r.__dict__ for r in results],
        "live_samples": live_samples,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRingkasan Contract Test: {passed_count}/{len(results)} PASS | Laporan: {REPORT_PATH}")
    if passed_count != len(results):
        raise SystemExit(1)
    return summary


if __name__ == "__main__":
    run_tests()
