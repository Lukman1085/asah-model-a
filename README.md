# Sentra-Kas — Model A: Prediksi Permintaan Produk 7 Hari ke Depan

> [!WARNING]
> **Baca dulu sebelum mengubah folder ini atau melakukan push ke `main`.**
> - Ubah `main.py`, `genai_insight.py`, `sentra_features.py`, `requirements.txt` dan `Dockerfile` **langsung di file-nya**, lalu jalankan `pytest test_api.py`. Jangan pernah membuatnya ulang dari notebook: pada 10 Des 2026, cara itu menghapus autentikasi API tanpa ada yang sadar.
> - Riwayat `main` ditulis ulang pada 11 Des 2026 untuk membuang `.venv`. Jalankan `git branch -a --contains 433d798c`. Kalau ada branch yang tercantum, branch itu masih memuat riwayat lama: reset dulu sebelum pull atau push supaya `.venv` (±55 MB) tidak masuk lagi.
> - Daftar tindakan tim yang masih terbuka beserta pemiliknya ada di [`docs/kontrak/model-a-and-git-history.md`](../../docs/kontrak/model-a-and-git-history.md) §4.

## 1. Permasalahan yang Diselesaikan

Pemilik toko/UMKM yang memakai Sentra-Kas mencatat penjualan harian per produk, tetapi keputusan **berapa stok yang harus disiapkan minggu depan** biasanya diambil dengan perkiraan kasar. Akibatnya terjadi dua masalah:

- **Kekurangan stok** pada produk laris, sehingga penjualan hilang.
- **Kelebihan stok** pada produk yang sedang sepi, sehingga modal tertahan dan barang berisiko tidak laku.

Model A menjawab pertanyaan: **"Berapa total unit yang akan terjual untuk tiap produk dalam 7 hari ke depan?"**

Keluaran model untuk setiap produk:

- Prediksi total 7 hari (`point`) dan prediksi per hari (`daily`).
- Rentang kepastian 80% (`lower`–`upper`) agar pemilik toko tahu seberapa pasti prediksinya.
- Metode yang dipakai (`model` atau `ma7_fallback`) dan peringatan (`INSUFFICIENT_HISTORY`, `CLIPPED`).
- **Rekomendasi stok berbahasa Indonesia** (fitur GenAI, lihat bagian 6) agar hasil angka mudah dipahami non-teknis.

Ukuran keberhasilan: **WAPE** lebih rendah dan **bias%** lebih kecil dibanding pembanding sederhana **MA7** (penjualan 7 hari terakhir dipakai sebagai prediksi 7 hari berikutnya).

## 2. Data

| Item | Keterangan |
|---|---|
| Sumber | Paket data `sentra-kas_paket_model_v1` yang disediakan **tim Data Science** (deret harian produk, katalog produk, split train/valid/test, `backtest_spec.json`, `evaluate.py`) |
| Granularitas | Satu baris per (`as_of_date`, produk) |
| Target | `y_qty_next7` = total qty 7 hari setelah `as_of_date` |
| Kelompok produk | `demand_group`: laris / sedang / jarang; kategori Barang / Jasa |
| Data eksternal | Tidak ada (murni dari histori penjualan paket data Sentra-Kas) |

## 3. Preprocessing

Dilakukan identik saat pelatihan dan inferensi (satu modul `sentra_features.py`, sehingga tidak ada *training-serving skew*):

1. **Pembersihan**: baris dengan target NaN dibuang; qty harian bersih dengan kalender lengkap (hari tanpa penjualan = 0).
2. **Jendela history**: hanya maksimal 90 hari qty sampai `as_of_date` (tanpa kebocoran data masa depan).
3. **Rekayasa fitur (14 fitur)**: volume 7/14/28/56 hari, penjualan mingguan tertinggi 8 minggu, jumlah hari terjual, hari sejak penjualan terakhir, tren 7 vs 28 hari, TSB (Teunter-Syntetos-Babai) untuk permintaan sporadis, penanda jasa, umur produk. Fitur yang tidak bisa dihitung dari history di request produksi (`store_*`, `harga_terakhir`, `trx_count_28d`, `wk_std_8w`) dibuang.
4. **Normalisasi skala**: fitur volume dibagi `s = qty_28d/4 + 1`; model memprediksi `y/s` dengan loss Poisson lalu dikembalikan ke unit.
5. **Data langka**: produk baru atau jarang terjual (`fallback_ma7`) memakai MA7 dan rentang resmi brief.
6. **Kalibrasi bias** per kelompok (out-of-sample) dan penjaga terhadap MA7.
7. **Validasi input API**: history 1–90 angka 0–9.999.999 (selaras `MAX_LINE_QUANTITY` aplikasi) tanpa null/NaN, format tanggal valid, panjang teks dibatasi (`request_id`/`product_id` ≤ 64, `product_name`/`store_name` ≤ 120 karakter).

## 4. Model dan Perbandingan

Model dibandingkan pada **baris validation yang sama** dengan **metrik yang sama** (MAE, RMSE, WAPE, bias%). Pembanding: MA7.

Hasil perbandingan dari [`hasil_perbandingan_model.md`](hasil_perbandingan_model.md):

| Model | MAE | RMSE | WAPE (%) | Bias (%) | Selisih WAPE vs MA7 (poin) |
|:---|---:|---:|---:|---:|---:|
| CatBoost | 14.65 | 46.39 | 93.85 | 8.95 | -14.91 |
| **LightGBM Poisson + kalibrasi (FINAL)** | **15.09** | **47.78** | **96.67** | **7.02** | **-12.08** |
| XGBoost | 16.83 | 76.59 | 107.84 | 37.44 | -0.92 |
| MA7 (pembanding) | 16.98 | 50.38 | 108.75 | 12.13 | 0 |
| Poisson on Ratio | 19.38 | 60.16 | 124.19 | 67.08 | 15.43 |
| LightGBM (baseline) | 22.83 | 40.58 | 146.24 | 86.08 | 37.49 |

Model yang dibandingkan:

| Model | Konfigurasi |
|---|---|
| MA7 | Prediksi = `qty_7d` (pembanding tanpa pelatihan) |
| LightGBM (baseline) | 100 pohon, learning rate 0.05, target mentah |
| XGBoost | 100 pohon, learning rate 0.05, target mentah |
| CatBoost | 150 iterasi, learning rate 0.05, target mentah |
| Poisson on Ratio | `HistGradientBoostingRegressor` loss Poisson pada target `y/s` |
| **LightGBM Poisson + kalibrasi (final)** | LightGBM objective Poisson pada `y/s`, bobot eksposur × recency, kalibrasi bias per kelompok, rentang 80% per kelompok, fallback MA7 |

### Alasan pemilihan model final

| Metrik (valid) | Model final | MA7 |
|---|---|---|
| WAPE | 96,67% | 108,75% (perbaikan +11,1%) |
| Bias | +7,02% | +12,13% |

1. **Skala-bebas dan cocok dengan data cacah.** Permintaan produk berupa hitungan dengan banyak nilai kecil dan nol. Loss Poisson pada target `y/s` lebih sesuai dibanding regresi kuadrat pada target mentah, yang cenderung terdominasi produk laris (terlihat pada RMSE XGBoost/LightGBM baseline yang besar).
2. **Bias lebih rendah daripada CatBoost dan MA7.** Meskipun WAPE mentah CatBoost sedikit lebih rendah (93,85% vs 96,67%), model final terkalibrasi memiliki bias lebih rendah (+7,02% vs +8,95%), ukuran dependensi lebih ringan, dan menghasilkan rentang 80% per kelompok.
3. **Aman untuk produksi.** Model hanya dipakai pada kelompok yang terbukti lebih baik dari MA7; selain itu API memakai MA7 dan rentang resmi, sehingga tidak pernah lebih buruk dari pembanding pada kelompok tersebut.
4. **Memberi ketidakpastian.** Rentang 80% per produk, yang tidak dihasilkan model baseline.
5. **Ringan.** Bundle < 200 KB, waktu inferensi 1.275 produk ≈ 0,02 detik.

### Hasil pada split test (evaluasi akhir, sekali jalan)

Split test disisihkan sejak awal dan dievaluasi **sekali**, setelah model final dipilih: `RUN_TEST_FINAL = True` di bagian 4.5 notebook, dengan skrip resmi `evaluate.py a-split --split test`. Ada 7.650 baris dari 6 origin (24-08-2026 s/d 28-09-2026). Prediksi per baris: [`prediksi_test.csv`](prediksi_test.csv).

| Metrik (test) | Model final | MA7 |
|---|---|---|
| MAE | 8,73 unit | 10,41 unit |
| WAPE | 112,49% | 134,15% (perbaikan +16,1%) |
| Bias | −2,71% | +14,50% |
| Cakupan rentang 80% | 91,4% (target 75–90%) | – |

Per kelompok permintaan dan kategori:

| Strata | Baris | WAPE model | WAPE MA7 | Bias model | Bias MA7 |
|:---|---:|---:|---:|---:|---:|
| laris | 540 | 55,56% | 75,78% | −6,11% | +9,45% |
| sedang | 6.696 | 159,45% | 182,93% | −0,53% | +18,57% |
| jarang (memakai MA7) | 414 | 199,76% | 199,76% | +25,66% | +25,66% |
| Barang | 7.320 | 110,85% | 132,84% | −3,17% | +14,65% |
| Jasa | 330 | 149,95% | 164,02% | +7,71% | +10,95% |

Status kriteria: **3 dari 5 lulus**.

| Kriteria | Status | Keterangan |
|---|---|---|
| Laporan akhir | Lulus | WAPE model 112,49% tidak lebih buruk dari MA7 134,15% |
| K2 | Lulus | Tidak ada strata yang lebih buruk dari MA7 |
| K3 | Lulus | \|bias\| 2,71% ≤ 5% |
| K4 | Gagal | Bias kelompok jarang +25,7%, melewati batas 20% (batas laris dan sedang 10%). Kelompok ini memakai MA7, jadi bias tersebut berasal dari MA7. |
| K5 | Gagal | Cakupan rentang 80% sebesar 91,4%, di atas target 75–90% |

K1 hanya sebagai acuan di split ini (perbaikan +16,1% vs MA7); K1 resmi dinilai di mode `a-backtest`.

## 5. REST API (serving untuk Back-end)

Dibangun dengan **FastAPI**. Dokumentasi interaktif (`/docs`, `/redoc`, `/openapi.json`) **mati secara bawaan**, agar bentuk API tidak terlihat publik. Untuk mengembangkan di lokal, nyalakan dengan `MODEL_A_PUBLIC_DOCS=1`; jangan isi variabel ini di Railway.
Kontrak JSON Schema resmi: [`data/handoff/02_brief_model/kontrak_api/`](../../data/handoff/02_brief_model/kontrak_api/).

| Method | Path | Auth | Fungsi |
|---|---|---|---|
| GET | `/health` | Publik | Status server, `model_tag`, dan `version` (versi kode yang berjalan) |
| POST | `/v1/forecast` | `X-API-Key`* | Kontrak API resmi: prediksi total 7 hari + rentang 80% |
| POST | `/predict/model_a` (alias `/predict`) | `X-API-Key`* | Alias kompatibilitas mundur untuk `/v1/forecast` |
| POST | `/insight/model_a` | `X-API-Key`* | Prediksi + rekomendasi stok berbahasa Indonesia (GenAI) |

*\*Autentikasi aktif otomatis bila environment variable `MODEL_A_API_KEY` diatur (wajib di produksi).*

**Contoh request** (`POST /v1/forecast`):

```json
{
  "request_id": "req-001",
  "as_of_date": "2026-10-05",
  "timezone": "Asia/Makassar",
  "horizon_days": 7,
  "target": "quantity",
  "series": [
    {
      "product_id": "abc-123",
      "product_name": "Beras 5kg",
      "history": [0, 2, 1, 0, 3, 0, 1],
      "first_sale_date": "2025-11-01",
      "category": "Barang",
      "demand_group": "sedang"
    }
  ]
}
```

- `history`: 1–90 angka qty harian, urut kronologis, berakhir di `as_of_date` (angka 0–9.999.999, tanpa null).
- `product_name` (opsional): hanya dipakai untuk teks rekomendasi.
- `/insight/model_a` menerima field tambahan opsional `store_name`.

**Contoh respons** (ringkas):

```json
{
  "request_id": "req-001",
  "model_tag": "lgbm-poisson-v1-YYYYMMDD",
  "as_of_date": "2026-10-05",
  "horizon_days": 7,
  "interval_level": 0.8,
  "generated_at": "2026-10-05T12:00:00+00:00",
  "predictions": [
    {
      "product_id": "abc-123",
      "total": {"point": 10.71, "lower": 0.0, "upper": 28.13},
      "daily": [{"date": "2026-10-06", "point": 1.53, "lower": 0.0, "upper": 4.01}],
      "method": "model",
      "warnings": []
    }
  ],
  "errors": []
}
```

Respons `/insight/model_a` menambahkan `insight` (teks), `insight_source` (`llm` atau `template`), `insight_model`, dan `insight_note`.

**Kode error**: `401` (`X-API-Key` salah/hilang saat `MODEL_A_API_KEY` aktif), `422` (input tidak valid; detail error tidak memantulkan nilai input), `503` (model belum termuat). Produk dengan history tidak valid dilaporkan di array `errors` dalam format kontrak `{"product_id": "...", "code": "INVALID_HISTORY", "message": "..."}` tanpa menggagalkan seluruh request.

**Integrasi Back-end**: browser tablet tidak pernah memanggil service ini. Edge Function Supabase `run-forecast` (`supabase/functions/run-forecast/` di repo `sentra-kas`) memanggil `POST /v1/forecast` *server-to-server* dengan header `X-API-Key`:

- Input diambil dari RPC server-only `forecast_history` (90 hari per produk aktif) dan dikirim per batch ≤ 500 produk.
- Respons divalidasi terhadap kontrak. Hasilnya ditulis ke tabel `sales_predictions`, 7 baris harian per produk.
- Bila service gagal, timeout, membalas 404/401, atau melanggar kontrak, fungsi itu memakai fallback MA7 dari database (`model_tag = 'ma7-fallback'`). Akibatnya, service yang salah konfigurasi tidak terlihat sebagai error di aplikasi: periksa `model_tag` di `sales_predictions`.
- Pemanggilan dibatasi di sisi Supabase (bukan di service ini): tombol "Perbarui AI" paling banyak 4x per hari WITA dengan jeda 15 menit, jadwal harian paling banyak 3x. Lihat `docs/kontrak/ai-backend.md`.
- Secret di Supabase Edge Functions: `MODEL_A_API_URL` (URL dasar service, tanpa `/v1/forecast`) dan `MODEL_A_API_KEY` (harus sama dengan Secret di server deploy).

Analisis AI di dasbor **tidak** memakai `/insight/model_a`. Teks itu dibuat oleh Edge Function `generate-insight`, yang memanggil Gemini langsung dengan secret Supabase-nya sendiri (`GEMINI_API_KEY`, `GEMINI_MODEL`). Endpoint `/insight/model_a` tetap ada untuk demo dan penilaian fitur GenAI.

### Menjalankan secara lokal

```bash
cd model/sentra_kas_model_a
pip install -r requirements.txt
export MODEL_A_API_KEY=$(python generate_api_key.py | cut -d" " -f3)  # opsional saat dev lokal, WAJIB di produksi
export MODEL_A_PUBLIC_DOCS=1                    # opsional: buka /docs di lokal
export GEMINI_API_KEY=""                        # opsional; kosong -> fallback ringkasan template
uvicorn main:app --host 0.0.0.0 --port 7860
```

### Deployment online

Gunakan `Dockerfile` yang disertakan (non-root user UID 1000, port 7860). Kode yang di-deploy disalin dari folder ini ke repo deploy `asah-model-a`; ubah kode di sini dulu, jalankan `pytest test_api.py`, baru salin file service, `test_api.py` dan `kontrak_api/`.

**Produksi saat ini: Railway.** URL dasarnya adalah nilai `MODEL_A_API_URL` di `.env.example` repo `sentra-kas`.

- Deploy dari repo `asah-model-a` dengan `Dockerfile`. `CMD` memakai port tetap 7860 dan tidak membaca `$PORT`, jadi atur *target port* domain publik Railway ke 7860.
- Atur **`MODEL_A_API_KEY`** (wajib) dan, bila `/insight/model_a` dipakai, **`GEMINI_API_KEY`** di tab *Variables* Railway. Jangan pernah menulisnya di kode atau repo.
- Setelah deploy, cek bahwa yang berjalan adalah kode terbaru:
  - `GET /health` harus menunjukkan `version` yang sama dengan `API_VERSION` di `main.py`. `/docs` dan `/openapi.json` harus membalas `404`.
  - `POST /v1/forecast` tanpa header `X-API-Key` harus menjawab `401`.

**Alternatif: Hugging Face Spaces (SDK Docker).** Tambahkan frontmatter berikut di bagian atas `README.md` repo Space:

```yaml
---
title: Sentra Kas Model A
sdk: docker
app_port: 7860
---
```

Atur **`MODEL_A_API_KEY`** dan **`GEMINI_API_KEY`** di *Settings → Variables and secrets* sebagai Secret (jangan pernah ditulis di kode atau repo). Bila pindah host, perbarui secret `MODEL_A_API_URL` di Supabase.

## 6. Fitur Generatif AI

**Asisten rekomendasi stok**: hasil prediksi (angka, rentang, peringatan) dikirim ke **Google Gemini API** (model proprietary) yang menuliskan rekomendasi singkat berbahasa Indonesia untuk pemilik toko.

Pengamanan:

- Model hanya boleh memakai angka yang diberikan (tidak mengarang angka).
- Nama toko dan nama produk dibungkus `<data>...</data>` dan diperlakukan sebagai data (mitigasi *prompt injection*).
- Prompt dibatasi 20 produk dengan prediksi terbesar; bila `predictions` kosong, panggilan Gemini langsung dilewati.
- Kunci API lewat environment variable `GEMINI_API_KEY`, tidak disimpan di repo.
- Jika kunci tidak ada atau API gagal/timeout, endpoint tetap menjawab dengan ringkasan template (`insight_source: "template"`).

Kode: `genai_insight.py`; endpoint: `POST /insight/model_a`. Tanpa `GEMINI_MODEL`, service memakai `gemini-2.5-flash-lite`: model teks termurah yang punya Free Tier Google AI Studio, tanpa perlu menautkan billing. Bila model itu ditolak untuk kunci API ini (HTTP 400/403/404, misalnya karena Google membatasi model 2.5 untuk proyek baru), service mencoba sekali `gemini-3.5-flash-lite`. Untuk mengganti model tanpa mengubah kode, isi `GEMINI_MODEL` dengan daftar berurutan dipisah koma (maksimal 3), misalnya `gemini-2.5-flash-lite,gemini-3.5-flash-lite`. Model berikutnya hanya dicoba bila model sebelumnya ditolak. Satu nama saja berarti tanpa cadangan. Edge Function `generate-insight` memakai aturan yang sama. Default-nya tertulis di `genai_insight.py` dan `supabase/functions/_shared/ai/insightCore.ts`, jadi ubah keduanya bersamaan.

## 7. Struktur Folder

```text
model/sentra_kas_model_a/
├── CAPSTONE_PROJECT_ASAH_2026_REVISI_V1.ipynb  # eksperimen, pelatihan, evaluasi, inferensi
├── sentra_features.py                          # fitur, prediksi, & alokasi harian deterministik
├── genai_insight.py                            # fitur GenAI (Gemini) + fallback template
├── main.py                                     # FastAPI (/v1/forecast, /predict/model_a, /insight/model_a)
├── test_api.py                                 # pengujian unit & kontrak API (pytest)
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── deployed_models_a/model_a_bundle.pkl
├── hasil_perbandingan_model.csv
├── hasil_perbandingan_model.md
└── README.md
```

## 8. Sumber dan Atribusi

| Item | Jenis | Dipakai untuk | Sumber |
|---|---|---|---|
| Paket data `sentra-kas_paket_model_v1` | Dataset | Pelatihan & evaluasi | Tim Data Science Sentra-Kas |
| `evaluate.py`, `backtest_spec.json` | Skrip evaluasi | Metrik resmi & backtest | Tim Data Science Sentra-Kas |
| Google Gemini API | API proprietary | Fitur GenAI | https://ai.google.dev/ |
| LightGBM | Library | Model final & baseline | https://github.com/microsoft/LightGBM |
| XGBoost | Library | Model pembanding | https://github.com/dmlc/xgboost |
| CatBoost | Library | Model pembanding | https://github.com/catboost/catboost |
| scikit-learn | Library | Poisson regressor, metrik | https://scikit-learn.org/ |
| pandas, NumPy | Library | Pengolahan data | https://pandas.pydata.org/ , https://numpy.org/ |
| matplotlib, seaborn | Library | Visualisasi | https://matplotlib.org/ , https://seaborn.pydata.org/ |
| FastAPI, Uvicorn, Pydantic | Library | REST API | https://fastapi.tiangolo.com/ , https://www.uvicorn.org/ , https://docs.pydantic.dev/ |
| joblib, requests, nest_asyncio, tabulate | Library | Serialisasi, HTTP, server di notebook, tabel | PyPI |
| Google Colab | Platform | Pelatihan | https://colab.research.google.com/ |
