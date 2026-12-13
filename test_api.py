"""Pengujian unit & kontrak API Model A (tanpa panggilan jaringan ke Gemini)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema
import pytest
from fastapi.testclient import TestClient

MODEL_DIR = Path(__file__).resolve().parent
REPO_DIR = MODEL_DIR.parents[1]
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

import genai_insight  # noqa: E402
import main as api_main  # noqa: E402
import sentra_features as sf  # noqa: E402


# Repo deploy menyimpan salinan kontrak di ./kontrak_api; monorepo sentra-kas di data/handoff/.
_LOCAL_CONTRACT = MODEL_DIR / "kontrak_api"
CONTRACT_DIR = (
    _LOCAL_CONTRACT
    if _LOCAL_CONTRACT.is_dir()
    else REPO_DIR / "data" / "handoff" / "02_brief_model" / "kontrak_api"
)
RESPONSE_SCHEMA = json.loads(
    (CONTRACT_DIR / "model_a_response.schema.json").read_text(encoding="utf-8")
)


def _dummy_bundle() -> dict:
    return {
        "model_tag": "lgbm-poisson-v1-test",
        "model": None,
        "use_model": {"laris": False, "sedang": False, "jarang": False},
        "ratio": {"laris": 1.0, "sedang": 1.0, "jarang": 1.0},
        "q": sf.MA7_Q,
    }


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api_main, "bundle", _dummy_bundle())
    monkeypatch.delenv("MODEL_A_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    return TestClient(api_main.app)


@pytest.mark.parametrize("point,lower,upper", [
    (0.0, 0.0, 0.0),
    (0.03, 0.0, 0.03),
    (0.04, 0.0, 0.04),
    (0.04, 0.04, 0.04),
    (10.71, 2.15, 28.13),
    (100.01, 50.0, 150.05),
])
def test_allocate_daily_invariants(point, lower, upper):
    days = sf.allocate_daily(point, lower, upper, horizon=7)
    assert len(days) == 7
    assert round(sum(p for p, _, _ in days), 2) == round(point, 2)
    assert round(sum(lo for _, lo, _ in days), 2) == round(lower, 2)
    assert round(sum(hi for _, _, hi in days), 2) == round(upper, 2)
    for p, lo, hi in days:
        assert 0.0 <= lo <= p <= hi


def test_v1_forecast_matches_response_json_schema(client):
    payload = {
        "request_id": "req-schema-001",
        "as_of_date": "2026-10-05",
        "timezone": "Asia/Makassar",
        "horizon_days": 7,
        "target": "quantity",
        "series": [
            {
                "product_id": "11111111-1111-4111-8111-111111111111",
                "history": [0, 0, 0, 0, 0, 0, 0.04],
                "first_sale_date": "2025-11-01",
                "category": "Barang",
                "demand_group": "sedang",
            },
            {
                "product_id": "22222222-2222-4222-8222-222222222222",
                "history": [-1, 2],  # tidak valid -> harus masuk errors[] berformat kontrak
            },
        ],
    }
    resp = client.post("/v1/forecast", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    jsonschema.validate(instance=body, schema=RESPONSE_SCHEMA)
    assert len(body["predictions"]) == 1
    assert len(body["errors"]) == 1
    assert body["errors"][0]["code"] == "INVALID_HISTORY"
    assert "message" in body["errors"][0]
    for day in body["predictions"][0]["daily"]:
        assert 0.0 <= day["lower"] <= day["point"] <= day["upper"]


def test_predict_model_a_alias_works(client):
    payload = {
        "request_id": "req-alias-001",
        "as_of_date": "2026-10-05",
        "horizon_days": 7,
        "series": [{"product_id": "11111111-1111-4111-8111-111111111111", "history": [1, 2, 3]}],
    }
    assert client.post("/predict/model_a", json=payload).status_code == 200
    assert client.post("/predict", json=payload).status_code == 200


def test_api_key_auth_enforced_when_configured(client, monkeypatch):
    token = "k" * 24
    monkeypatch.setenv("MODEL_A_API_KEY", token)
    payload = {
        "request_id": "req-auth-001",
        "as_of_date": "2026-10-05",
        "horizon_days": 7,
        "series": [{"product_id": "11111111-1111-4111-8111-111111111111", "history": [1, 2]}],
    }
    assert client.get("/health").status_code == 200
    assert client.post("/v1/forecast", json=payload).status_code == 401
    assert client.post("/v1/forecast", json=payload, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/v1/forecast", json=payload, headers={"X-API-Key": token}).status_code == 200


def test_public_docs_closed_by_default(client):
    # Bentuk API tidak dipamerkan di produksi; versi dicek lewat /health.
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404
    health = client.get("/health").json()
    assert health["version"] == api_main.API_VERSION


def test_public_docs_flag(monkeypatch):
    monkeypatch.delenv("MODEL_A_PUBLIC_DOCS", raising=False)
    assert api_main._public_docs_enabled() is False
    for value in ("1", "true", "YES"):
        monkeypatch.setenv("MODEL_A_PUBLIC_DOCS", value)
        assert api_main._public_docs_enabled() is True
    monkeypatch.setenv("MODEL_A_PUBLIC_DOCS", "0")
    assert api_main._public_docs_enabled() is False


def test_insight_skips_gemini_when_all_items_invalid(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g" * 24)

    def _must_not_call(*_args, **_kwargs):
        raise AssertionError("Gemini tidak boleh dipanggil saat prediksi kosong")

    monkeypatch.setattr(genai_insight.requests, "post", _must_not_call)
    payload = {
        "request_id": "req-empty-001",
        "as_of_date": "2026-10-05",
        "horizon_days": 7,
        "series": [{"product_id": "bad-item", "history": [-5]}],
    }
    resp = client.post("/insight/model_a", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["insight_source"] == "template"
    assert body["predictions"] == []
    assert body["errors"][0]["code"] == "INVALID_HISTORY"


def test_genai_uses_gemini_25_flash_lite_without_temperature_and_skips_thought(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g" * 24)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    captured = {}

    class _FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "candidates": [{
                    "content": {
                        "parts": [
                            {"text": "ringkasan berpikir internal", "thought": True},
                            {"text": "Prioritaskan stok Pakan Kucing minggu depan."},
                        ]
                    }
                }]
            }

    def _fake_post(url, *, headers, json, timeout):
        captured["url"] = url
        captured["json"] = json
        return _FakeResp()

    monkeypatch.setattr(genai_insight.requests, "post", _fake_post)
    out = genai_insight.generate_insight(
        [{"name": "Pakan Kucing", "point": 12.0, "lower": 8.0, "upper": 18.0, "method": "model", "warnings": []}],
        store_name="Bugis Petshop",
    )
    assert out["source"] == "llm"
    assert out["model"] == "gemini-2.5-flash-lite"
    assert "gemini-2.5-flash-lite:generateContent" in captured["url"]
    assert "temperature" not in captured["json"]["generationConfig"]
    assert out["insight"] == "Prioritaskan stok Pakan Kucing minggu depan."


def test_genai_falls_back_to_35_flash_lite_when_default_model_unavailable(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g" * 24)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    urls = []

    class _Resp:
        def __init__(self, status):
            self.status_code = status

        def raise_for_status(self):
            if self.status_code >= 400:
                raise genai_insight.requests.HTTPError(f"HTTP {self.status_code}")

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "Stok aman."}]}}]}

    def _fake_post(url, *, headers, json, timeout):
        urls.append(url)
        return _Resp(404 if "gemini-2.5-flash-lite" in url else 200)

    monkeypatch.setattr(genai_insight.requests, "post", _fake_post)
    out = genai_insight.generate_insight(
        [{"name": "Pakan Kucing", "point": 12.0, "lower": 8.0, "upper": 18.0, "method": "model", "warnings": []}]
    )
    assert out == {"insight": "Stok aman.", "source": "llm", "model": "gemini-3.5-flash-lite", "note": None}
    assert len(urls) == 2

    # GEMINI_MODEL eksplisit dihormati: tanpa fallback
    urls.clear()
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    out = genai_insight.generate_insight(
        [{"name": "Pakan Kucing", "point": 12.0, "lower": 8.0, "upper": 18.0, "method": "model", "warnings": []}]
    )
    assert out["source"] == "template"
    assert len(urls) == 1


def test_genai_model_list_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", " gemini-3.5-flash-lite , bad model,gemini-3.5-flash-lite,gemini-x ")
    assert genai_insight._model_candidates() == ["gemini-3.5-flash-lite", "gemini-x"]
    monkeypatch.setenv("GEMINI_MODEL", "m1,m2,m3,m4")
    assert len(genai_insight._model_candidates()) == genai_insight.MAX_GEMINI_MODELS
    monkeypatch.setenv("GEMINI_MODEL", " , ")
    assert genai_insight._model_candidates() == [genai_insight.DEFAULT_GEMINI_MODEL,
                                                 genai_insight.GEMINI_FALLBACK_MODEL]



@pytest.mark.parametrize("value", [1e308, sf.MAX_DAILY_QTY + 1])
def test_extreme_history_value_is_item_error_not_500(client, value):
    payload = {
        "request_id": "req-extreme-001",
        "as_of_date": "2026-10-05",
        "horizon_days": 7,
        "series": [
            {"product_id": "11111111-1111-4111-8111-111111111111", "history": [value] * 30},
            {"product_id": "22222222-2222-4222-8222-222222222222", "history": [1, 2, 3]},
        ],
    }
    resp = client.post("/v1/forecast", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    jsonschema.validate(body, RESPONSE_SCHEMA)
    assert [e["product_id"] for e in body["errors"]] == ["11111111-1111-4111-8111-111111111111"]
    assert body["errors"][0]["code"] == "INVALID_HISTORY"
    assert len(body["predictions"]) == 1


def test_history_value_at_cap_is_accepted(client):
    payload = {
        "request_id": "req-cap-001",
        "as_of_date": "2026-10-05",
        "horizon_days": 7,
        "series": [{"product_id": "11111111-1111-4111-8111-111111111111", "history": [sf.MAX_DAILY_QTY] * 90}],
    }
    resp = client.post("/v1/forecast", json=payload)
    assert resp.status_code == 200
    assert resp.json()["errors"] == []


@pytest.mark.parametrize("path,patch", [
    ("/v1/forecast", {"request_id": "r" * 65}),
    ("/v1/forecast", {"series": [{"product_id": "p" * 65, "history": [1]}]}),
    ("/v1/forecast", {"series": [{"product_id": "a", "history": [1], "category": "c" * 33}]}),
    ("/insight/model_a", {"store_name": "s" * 121}),
    ("/insight/model_a", {"series": [{"product_id": "a", "product_name": "n" * 121, "history": [1]}]}),
])
def test_oversized_text_fields_are_rejected(client, path, patch):
    payload = {
        "request_id": "req-len-001",
        "as_of_date": "2026-10-05",
        "horizon_days": 7,
        "series": [{"product_id": "11111111-1111-4111-8111-111111111111", "history": [1]}],
        **patch,
    }
    resp = client.post(path, json=payload)
    assert resp.status_code == 422
    assert len(resp.content) < 1000, "422 tidak boleh memantulkan input"
