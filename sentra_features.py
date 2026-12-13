"""
Modul fitur + prediksi Model A (Sentra-Kas) -- DIPAKAI SAMA untuk pelatihan dan inferensi (brief Model A, bagian 4).
Semua fitur dihitung HANYA dari history qty harian (<= 90 hari, berakhir di as_of_date) + umur produk
(dari first_sale_date). Tidak ada fitur toko, harga, atau kalender -> tidak ada training-serving skew.
"""
import numpy as np
import pandas as pd

H = 7
MAX_HIST = 90
# Batas qty harian per produk; selaras dengan MAX_LINE_QUANTITY aplikasi (src/utils/currency.ts).
# Mencegah overflow (inf) pada penjumlahan fitur yang membuat respons JSON gagal (HTTP 500).
MAX_DAILY_QTY = 9_999_999.0
GROUPS = ["laris", "sedang", "jarang"]
# 14 fitur: kelompok yang terbukti membantu (frekuensi, volume, TSB, tren, produk) + volume terkini (netral).
# Dibuang sesuai brief: store_* (proksi rezim tren & tidak ada di request), wk_std_8w (merugikan),
# trx_count_28d & harga_terakhir (tidak bisa dihitung dari history qty di request produksi).
FEATURES = ["qty_7d", "qty_prev_7d", "qty_14d", "qty_28d", "qty_56d", "wk_max_8w",
            "sale_days_7d", "sale_days_28d", "sale_days_frac_56d", "days_since_last_sale",
            "trend_7_28", "tsb_7d", "is_jasa", "product_age_days"]
SCALE_COLS = ["qty_7d", "qty_prev_7d", "qty_14d", "qty_28d", "qty_56d", "wk_max_8w", "tsb_7d"]
# Rentang MA7 resmi dari brief (bagian 6): max(0, F + q*sqrt(F+1)); (q10, q90) per kelompok
MA7_Q = {"laris": (-8.39, 15.78), "sedang": (-5.30, 20.24), "jarang": (-4.36, 17.00)}
CLIP_MULT = 3.0


def history_matrix(histories):
    """List history (panjang 1..90, kronologis, berakhir di as_of_date) -> matriks (N, 90) dipad nol di kiri."""
    out = np.zeros((len(histories), MAX_HIST))
    for i, h in enumerate(histories):
        h = np.asarray(h, float)[-MAX_HIST:]
        out[i, MAX_HIST - len(h):] = h
    return out


def compute_features(hist, age_days, is_jasa, tsb_alpha=0.1, tsb_beta=0.1):
    """hist: (N, L<=90) qty bersih harian s/d as_of_date. age_days: (N,) hari sejak penjualan pertama (NaN = tak diketahui)."""
    hist = np.asarray(hist, float)
    N, L = hist.shape
    Hh = np.zeros((N, MAX_HIST))
    k = min(L, MAX_HIST)
    Hh[:, MAX_HIST - k:] = hist[:, L - k:]
    age = np.asarray(age_days, float)
    pos = Hh > 0
    F = pd.DataFrame(index=np.arange(N))
    F["qty_7d"] = Hh[:, -7:].sum(1)
    F["qty_prev_7d"] = Hh[:, -14:-7].sum(1)
    F["qty_14d"] = Hh[:, -14:].sum(1)
    F["qty_28d"] = Hh[:, -28:].sum(1)
    F["qty_56d"] = Hh[:, -56:].sum(1)
    F["wk_max_8w"] = Hh[:, -56:].reshape(N, 8, 7).sum(2).max(1)
    F["sale_days_7d"] = pos[:, -7:].sum(1)
    F["sale_days_28d"] = pos[:, -28:].sum(1)
    F["sale_days_frac_56d"] = pos[:, -56:].sum(1) / 56.0
    idx = np.where(pos, np.arange(MAX_HIST)[None, :], -1).max(1)
    F["days_since_last_sale"] = np.where(idx >= 0, MAX_HIST - 1 - idx, MAX_HIST).astype(float)
    F["trend_7_28"] = (F.qty_7d + 1) / (F.qty_28d / 4 + 1)
    # TSB (alpha=beta=0.1) x 7, init dari jendela history itu sendiri (tanpa data di luar request)
    p = pos.mean(1)
    npos = pos.sum(1)
    z = np.where(npos > 0, Hh.sum(1) / np.maximum(npos, 1), 1.0)
    for d in range(MAX_HIST):
        occ = pos[:, d]
        p = p + tsb_beta * (occ - p)
        z = np.where(occ, z + tsb_alpha * (Hh[:, d] - z), z)
    F["tsb_7d"] = 7 * p * z
    F["is_jasa"] = np.asarray(is_jasa, float)
    F["product_age_days"] = age
    # kolom bantu (bukan fitur model)
    c = np.concatenate([np.zeros((N, 1)), np.cumsum(Hh, axis=1)], axis=1)
    F["max7_hist"] = (c[:, 7:] - c[:, :-7]).max(1)          # total 7-harian tertinggi di history (untuk CLIPPED)
    F["insufficient"] = np.isnan(age) | (age < 28)
    F["fallback_ma7"] = F["insufficient"] | (F.sale_days_28d < 4)
    return F


def design(F):
    """Matriks fitur skala-bebas: fitur volume dibagi s = qty_28d/4 + 1. Model memprediksi y/s (Poisson + bobot s)."""
    s = (F["qty_28d"] / 4.0 + 1.0).values
    X = F[FEATURES].copy()
    for c in SCALE_COLS:
        X[c] = X[c].values / s
    return X, s


def _ma7_interval(p, grp):
    q0, q1 = MA7_Q[grp]
    sd = np.sqrt(p + 1)
    return np.maximum(0.0, p + q0 * sd), p + q1 * sd


def predict_bundle(b, F, groups):
    """Titik + rentang 80% total 7 hari. b = bundle hasil pelatihan. Mengembalikan DataFrame point/lower/upper/method/clipped/insufficient."""
    n = len(F)
    base = F["qty_7d"].values.astype(float)
    g = np.array([x if x in GROUPS else "sedang" for x in groups], dtype=object)
    fb = F["fallback_ma7"].values.astype(bool)
    point, lower, upper = base.copy(), np.zeros(n), np.zeros(n)
    method = np.array(["ma7_fallback"] * n, dtype=object)
    raw = None
    if b.get("model") is not None and (~fb).any():
        X, s = design(F)
        raw = np.maximum(b["model"].predict(X) * s, 0.0)
    for grp in GROUPS:
        m = g == grp
        if not m.any():
            continue
        use = bool(b.get("use_model", {}).get(grp)) and raw is not None
        mm = m & (~fb) & use          # baris yang dilayani model
        mf = m & ~mm                  # sisanya: MA7 + rentang resmi brief
        if mf.any():
            point[mf] = base[mf]
            lower[mf], upper[mf] = _ma7_interval(base[mf], grp)
        if mm.any():
            p = raw[mm] * b["ratio"][grp]
            q0, q1 = b["q"][grp]
            sd = np.sqrt(p + 1)
            point[mm], lower[mm], upper[mm] = p, np.maximum(0.0, p + q0 * sd), p + q1 * sd
            method[mm] = "model"
    # batas atas: <= 3 x total 7-harian tertinggi di history -> CLIPPED
    cap = CLIP_MULT * F["max7_hist"].values
    new_up = np.minimum(upper, cap)
    clipped = new_up < upper - 1e-9
    upper = new_up
    point = np.minimum(point, upper)
    lower = np.minimum(lower, point)
    out = pd.DataFrame({"point": np.round(point, 2), "lower": np.round(lower, 2), "upper": np.round(upper, 2),
                        "method": method, "clipped": clipped, "insufficient": F["insufficient"].values})
    return out


def allocate_daily(point: float, lower: float, upper: float, horizon: int = H) -> list[tuple[float, float, float]]:
    """Bagi total (point, lower, upper) ke `horizon` hari dalam presisi 2 desimal (sen).

    Memakai identitas Hermite `(total_cents + k) // horizon` agar:
    - jumlah harian == total persis (0 drift),
    - tidak pernah menghasilkan angka negatif, dan
    - 0 <= daily_lower <= daily_point <= daily_upper terjaga pada setiap hari.
    """
    if horizon <= 0:
        raise ValueError("horizon harus >= 1")
    lo_c = max(0, int(round(lower * 100)))
    pt_c = max(lo_c, int(round(point * 100)))
    hi_c = max(pt_c, int(round(upper * 100)))
    return [
        (((pt_c + k) // horizon) / 100.0,
         ((lo_c + k) // horizon) / 100.0,
         ((hi_c + k) // horizon) / 100.0)
        for k in range(horizon)
    ]

