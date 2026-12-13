# ============================================================
# Endpoint inferensi Model A: menerima history qty harian per produk,
# fitur dihitung oleh modul yang SAMA dengan pelatihan (sentra_features.py), tanpa akses database.
#   POST /v1/forecast      -> kontrak API resmi (alias: /predict/model_a, /predict)
#   POST /insight/model_a  -> prediksi + rekomendasi stok berbahasa Indonesia (GenAI)
# ============================================================
from contextlib import asynccontextmanager
import datetime as dt
import hmac
import logging
import math
import os
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import sentra_features as sf
from genai_insight import generate_insight

logger = logging.getLogger("sentra_kas.model_a")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))

DEFAULT_BUNDLE_PATH = Path(__file__).resolve().parent / "deployed_models_a" / "model_a_bundle.pkl"
bundle = None


def load_bundle(path: Optional[str] = None):
    target = path or os.environ.get("MODEL_A_BUNDLE") or str(DEFAULT_BUNDLE_PATH)
    loaded = joblib.load(target)
    logger.info("Model A berhasil dimuat: %s", loaded.get("model_tag"))
    return loaded


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global bundle
    if bundle is None:
        try:
            bundle = load_bundle()
        except Exception as exc:
            logger.error("Gagal memuat bundle model: %s", type(exc).__name__)
    if not os.environ.get("MODEL_A_API_KEY"):
        logger.warning("MODEL_A_API_KEY belum diatur; endpoint inferensi berjalan tanpa autentikasi.")
    yield


API_VERSION = "2.3.0"


def _public_docs_enabled() -> bool:
    """/docs, /redoc dan /openapi.json hanya aktif bila MODEL_A_PUBLIC_DOCS=1 (mis. saat pengembangan lokal)."""
    return os.environ.get("MODEL_A_PUBLIC_DOCS", "").strip().lower() in {"1", "true", "yes"}


_DOCS = _public_docs_enabled()
app = FastAPI(
    title="Sentra Kas Forecasting API (Model A)",
    description="Prediksi total unit terjual per produk 7 hari ke depan + rentang 80% + rekomendasi stok GenAI",
    version=API_VERSION,
    lifespan=lifespan,
    docs_url="/docs" if _DOCS else None,
    redoc_url="/redoc" if _DOCS else None,
    openapi_url="/openapi.json" if _DOCS else None,
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request, exc: RequestValidationError):
    """422 tanpa memantulkan nilai input (bawaan FastAPI menyalin `input`, bisa ratusan KB)."""
    detail = [{"loc": e.get("loc"), "type": e.get("type"), "msg": e.get("msg")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    """Wajibkan header X-API-Key bila env MODEL_A_API_KEY dikonfigurasi (server-to-server)."""
    expected = os.environ.get("MODEL_A_API_KEY")
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="API key tidak valid atau tidak disertakan")


# Batas panjang teks mengikuti kontrak (model_a_request.schema.json: request_id <= 64, product_id = UUID).
# Teks bebas yang masuk ke prompt GenAI dibatasi agar request tidak bisa membengkakkan prompt/respons.
ID_MAX_LEN = 64
NAME_MAX_LEN = 120
SHORT_MAX_LEN = 32


class SeriesItem(BaseModel):
    product_id: str = Field(min_length=1, max_length=ID_MAX_LEN)
    product_name: Optional[str] = Field(default=None, max_length=NAME_MAX_LEN)  # hanya untuk teks insight
    history: List[Optional[float]]
    first_sale_date: Optional[str] = Field(default=None, max_length=SHORT_MAX_LEN)
    category: Optional[str] = Field(default=None, max_length=SHORT_MAX_LEN)
    demand_group: Optional[str] = Field(default=None, max_length=SHORT_MAX_LEN)


class PredictRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=ID_MAX_LEN)
    as_of_date: str = Field(max_length=SHORT_MAX_LEN)
    horizon_days: int = 7
    timezone: Optional[str] = Field(default="Asia/Makassar", max_length=SHORT_MAX_LEN)
    target: Optional[str] = Field(default="quantity", max_length=SHORT_MAX_LEN)
    series: List[SeriesItem]


class InsightRequest(PredictRequest):
    store_name: Optional[str] = Field(default=None, max_length=NAME_MAX_LEN)


@app.get("/")
def index():
    return {"status": "ok", "version": API_VERSION}


@app.get("/health")
def health():
    if bundle is None:
        return JSONResponse(status_code=503, content={"status": "loading", "model_tag": None, "version": API_VERSION})
    return {"status": "ok", "model_tag": bundle["model_tag"], "version": API_VERSION}


def _ok(point: float, lower: float, upper: float) -> bool:
    v = (point, lower, upper)
    return all(math.isfinite(x) for x in v) and 0 <= lower <= point <= upper


def _item_error(product_id: str, message: str, code: str = "INVALID_HISTORY") -> dict:
    return {"product_id": product_id, "code": code, "message": message}


def _forecast(req: PredictRequest):
    """Validasi input, hitung fitur, prediksi. Mengembalikan (results, errors)."""
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model belum termuat")
    try:
        as_of = dt.date.fromisoformat(req.as_of_date)
    except ValueError:
        raise HTTPException(status_code=422, detail="as_of_date harus YYYY-MM-DD")
    if req.horizon_days != sf.H:
        raise HTTPException(status_code=422, detail=f"horizon_days yang didukung saat ini: {sf.H}")
    if len(req.series) == 0 or len(req.series) > 500:
        raise HTTPException(status_code=422, detail="series harus berisi 1-500 produk")

    errors, valid_items, hists, ages, jasa, groups = [], [], [], [], [], []
    for it in req.series:
        h = it.history
        if not (1 <= len(h) <= sf.MAX_HIST) or any(
            x is None or not math.isfinite(x) or x < 0 or x > sf.MAX_DAILY_QTY for x in h
        ):
            errors.append(_item_error(
                it.product_id, f"history harus 1-{sf.MAX_HIST} angka 0..{sf.MAX_DAILY_QTY:,.0f} (tanpa null/NaN)"
            ))
            continue
        age = float("nan")
        if it.first_sale_date:
            try:
                age = float((as_of - dt.date.fromisoformat(it.first_sale_date)).days)
            except ValueError:
                errors.append(_item_error(it.product_id, "first_sale_date harus YYYY-MM-DD atau null"))
                continue
            if age < 0:
                errors.append(_item_error(it.product_id, "first_sale_date setelah as_of_date"))
                continue
        valid_items.append(it)
        hists.append(h)
        ages.append(age)
        jasa.append(1 if (it.category or "").lower() == "jasa" else 0)
        groups.append(it.demand_group or "sedang")

    results = []
    if valid_items:
        Hm = sf.history_matrix(hists)
        F = sf.compute_features(Hm, np.array(ages), np.array(jasa))
        P = sf.predict_bundle(bundle, F, groups)
        days = [(as_of + dt.timedelta(days=i + 1)).isoformat() for i in range(sf.H)]
        for i, it in enumerate(valid_items):
            point, lower, upper = float(P.point[i]), float(P.lower[i]), float(P.upper[i])
            method, warnings = str(P.method[i]), []
            if not _ok(point, lower, upper):       # respons tidak valid -> MA7 murni
                point = round(float(F.qty_7d[i]), 2)
                lower, upper = round(max(0.0, point - 1), 2), round(point + 1, 2)
                method = "ma7_fallback"
            if len(it.history) < 28 or bool(P.insufficient[i]):
                warnings.append("INSUFFICIENT_HISTORY")
            if bool(P.clipped[i]):
                warnings.append("CLIPPED")
            daily_bands = sf.allocate_daily(point, lower, upper, sf.H)
            daily = [
                {"date": d, "point": p_d, "lower": lo_d, "upper": hi_d}
                for d, (p_d, lo_d, hi_d) in zip(days, daily_bands)
            ]
            results.append({
                "product_id": it.product_id,
                "total": {"point": round(point, 2), "lower": round(lower, 2), "upper": round(upper, 2)},
                "daily": daily,
                "method": method,
                "warnings": warnings,
            })
    return results, errors


def _envelope(req: PredictRequest):
    return {
        "request_id": req.request_id,
        "model_tag": bundle["model_tag"],
        "as_of_date": req.as_of_date,
        "horizon_days": req.horizon_days,
        "interval_level": 0.8,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


@app.post("/v1/forecast", dependencies=[Depends(verify_api_key)])
@app.post("/predict/model_a", dependencies=[Depends(verify_api_key)])
@app.post("/predict", dependencies=[Depends(verify_api_key)])
def predict(req: PredictRequest):
    results, errors = _forecast(req)
    return {**_envelope(req), "predictions": results, "errors": errors}


@app.post("/insight/model_a", dependencies=[Depends(verify_api_key)])
def insight(req: InsightRequest):
    """Prediksi + rekomendasi stok berbahasa Indonesia dari model GenAI (fallback ke template bila API gagal)."""
    results, errors = _forecast(req)
    names = {it.product_id: (it.product_name or it.product_id) for it in req.series}
    preds = [{"name": names.get(r["product_id"], r["product_id"]), "point": r["total"]["point"],
              "lower": r["total"]["lower"], "upper": r["total"]["upper"],
              "method": r["method"], "warnings": r["warnings"]} for r in results]
    gen = generate_insight(preds, req.store_name)
    return {**_envelope(req), "insight": gen["insight"], "insight_source": gen["source"],
            "insight_model": gen["model"], "insight_note": gen["note"],
            "predictions": results, "errors": errors}
