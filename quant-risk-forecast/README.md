# Quant Risk Forecast — Module 1: Cloud ETL Pipeline

A production-grade ETL pipeline that collects historical Indian financial market data, validates and cleans it, and stores it in a **Neon PostgreSQL** database for downstream AI model training.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Tech Stack](#tech-stack)
3. [Installation](#installation)
4. [Neon PostgreSQL Setup](#neon-postgresql-setup)
5. [Configuration (.env)](#configuration)
6. [Database Initialisation](#database-initialisation)
7. [Running the ETL Pipeline](#running-the-etl-pipeline)
8. [Verifying Data in Neon](#verifying-data-in-neon)
9. [Data Sources](#data-sources)
10. [Pipeline Architecture](#pipeline-architecture)

---

## Project Structure

```
quant-risk-forecast/
│
├── config/
│   ├── settings.py          # Pydantic Settings + ticker lists
│   ├── database.py          # SQLAlchemy engine & session manager
│   └── logging_config.py    # File + console logging setup
│
├── database/
│   ├── schema.sql           # PostgreSQL DDL (4 tables)
│   ├── init_db.py           # Auto-creates tables on startup
│   └── migrations/          # Reserved for Alembic migrations
│
├── etl/
│   ├── _fetcher.py          # Shared yfinance download logic
│   ├── fetch_prices.py      # NIFTY50 + BANKNIFTY stock data
│   ├── fetch_indices.py     # NIFTY50, BANKNIFTY, SENSEX indices
│   ├── fetch_vix.py         # India VIX
│   ├── fetch_macro.py       # USDINR, US10Y, Gold, Crude Oil
│   ├── validate.py          # Data quality checks
│   ├── transform.py         # Type casting & column selection
│   ├── load_database.py     # UPSERT into PostgreSQL
│   └── pipeline.py          # Master orchestrator
│
├── models/                  # Reserved for ML models
├── logs/                    # Pipeline log files (auto-created)
├── tests/                   # Reserved for tests
│
├── .env.example             # Environment variable template
├── requirements.txt         # Python dependencies
├── README.md                # This file
└── main.py                  # Entry point
```

---

## Tech Stack

| Component        | Technology                  |
| ---------------- | --------------------------- |
| Language         | Python 3.12+                |
| Database         | Neon PostgreSQL             |
| ORM              | SQLAlchemy 2.0 (Core)       |
| Migrations       | Alembic (ready)             |
| Configuration    | Pydantic Settings + dotenv  |
| Data Processing  | Pandas, NumPy               |
| Data Source       | yfinance                    |
| Resilience       | tenacity (retries)          |

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/IqraSayyed/Industry-Project.git
cd Industry-Project/quant-risk-forecast

# 2. Create a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Neon PostgreSQL Setup

1. Go to [https://neon.tech](https://neon.tech) and create a free account.
2. Create a new project (e.g. `quant-risk-forecast`).
3. Copy the connection string from the Neon dashboard.
   It will look like:
   ```
   postgresql://user:password@ep-cool-name-123456.us-east-2.aws.neon.tech/neondb?sslmode=require
   ```
4. Prepend the **SQLAlchemy driver prefix** `postgresql+psycopg2://` to get:
   ```
   postgresql+psycopg2://user:password@ep-cool-name-123456.us-east-2.aws.neon.tech/neondb?sslmode=require
   ```

---

## Configuration

Create a `.env` file in the project root by copying the example:

```bash
cp .env.example .env
```

Edit `.env` and fill in your Neon connection string:

```env
DATABASE_URL=postgresql+psycopg2://user:password@ep-xxxx.us-east-2.aws.neon.tech/neondb?sslmode=require
START_DATE=2010-01-01
END_DATE=2026-07-10
LOG_LEVEL=INFO
```

> ⚠️ **Never commit `.env` to version control.** Add it to `.gitignore`.

---

## Database Initialisation

The database schema is **automatically initialised** when you run the pipeline for the first time. The `schema.sql` file uses `CREATE TABLE IF NOT EXISTS` so it is safe to run repeatedly.

To initialise manually:

```python
python -c "from database.init_db import initialize_database; initialize_database()"
```

### Tables Created

| Table           | Description                                |
| --------------- | ------------------------------------------ |
| `stock_prices`  | Daily OHLCV for NIFTY50 + BANKNIFTY stocks |
| `index_prices`  | Daily OHLCV for NIFTY50, BANKNIFTY, SENSEX |
| `vix_data`      | Daily India VIX values                     |
| `macro_data`    | USDINR, US 10Y Yield, Gold, Crude Oil      |

---

## Running the ETL Pipeline

```bash
cd quant-risk-forecast
python main.py
```

The pipeline will:

1. **Connect** to Neon PostgreSQL
2. **Create** database tables (if they don't exist)
3. **Download** historical data from 2010 to present
4. **Validate** — remove duplicates, negative prices, missing values
5. **Transform** — cast types, standardise columns
6. **Load** — UPSERT into the database (batch inserts of 1,000 rows)
7. **Log** — write detailed logs to `logs/pipeline_YYYYMMDD_HHMMSS.log`

### Expected Output

```
2026-07-10 09:00:00 | quant_risk.pipeline | INFO | QUANT RISK FORECAST — ETL PIPELINE STARTED
2026-07-10 09:00:00 | quant_risk.init_db  | INFO | Database schema initialised successfully.
2026-07-10 09:00:01 | quant_risk.fetcher  | INFO | Downloading RELIANCE.NS …
2026-07-10 09:00:02 | quant_risk.fetcher  | INFO | Downloaded 3800 rows for RELIANCE.NS
...
2026-07-10 09:15:00 | quant_risk.pipeline | INFO | PIPELINE SUMMARY
2026-07-10 09:15:00 | quant_risk.pipeline | INFO |   ✓ Stock Prices: fetched=190000, loaded=190000, status=success
2026-07-10 09:15:00 | quant_risk.pipeline | INFO |   ✓ Index Prices: fetched=11400, loaded=11400, status=success
2026-07-10 09:15:00 | quant_risk.pipeline | INFO |   ✓ India VIX: fetched=3800, loaded=3800, status=success
2026-07-10 09:15:00 | quant_risk.pipeline | INFO |   ✓ Macro Data: fetched=15200, loaded=15200, status=success
2026-07-10 09:15:00 | quant_risk.pipeline | INFO | ETL PIPELINE COMPLETED
```

---

## Verifying Data in Neon

Connect to your Neon database using `psql`, the Neon SQL Editor, or any PostgreSQL client:

```sql
-- Row counts
SELECT 'stock_prices' AS tbl, COUNT(*) FROM stock_prices
UNION ALL
SELECT 'index_prices', COUNT(*) FROM index_prices
UNION ALL
SELECT 'vix_data', COUNT(*) FROM vix_data
UNION ALL
SELECT 'macro_data', COUNT(*) FROM macro_data;

-- Unique tickers per table
SELECT DISTINCT ticker FROM stock_prices ORDER BY ticker;
SELECT DISTINCT ticker FROM index_prices ORDER BY ticker;
SELECT DISTINCT ticker FROM macro_data ORDER BY ticker;

-- Sample data
SELECT * FROM stock_prices WHERE ticker = 'RELIANCE.NS' ORDER BY date DESC LIMIT 10;

-- Date range check
SELECT ticker, MIN(date) AS earliest, MAX(date) AS latest, COUNT(*) AS rows
FROM stock_prices
GROUP BY ticker
ORDER BY ticker;
```

---

## Data Sources

### Stocks (55 unique tickers)

| Index     | Count | Examples                               |
| --------- | ----- | -------------------------------------- |
| NIFTY50   | 50    | RELIANCE.NS, TCS.NS, INFY.NS, …       |
| BANKNIFTY | 12    | HDFCBANK.NS, ICICIBANK.NS, SBIN.NS, … |

*7 tickers overlap between NIFTY50 and BANKNIFTY — duplicates are removed before fetching.*

### Indices

`^NSEI` (NIFTY 50) · `^NSEBANK` (BANK NIFTY) · `^BSESN` (SENSEX)

### Volatility

`^INDIAVIX` (India VIX)

### Macro

`USDINR=X` · `^TNX` (US 10Y) · `GC=F` (Gold) · `CL=F` (Crude Oil)

---

## Pipeline Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│   FETCH     │ ──▶ │  VALIDATE    │ ──▶ │  TRANSFORM  │ ──▶ │    LOAD      │
│  (yfinance) │     │  (6 checks)  │     │ (type cast)  │     │  (UPSERT)   │
└─────────────┘     └──────────────┘     └─────────────┘     └──────────────┘
       │                    │                    │                    │
       ▼                    ▼                    ▼                    ▼
   Download            Drop invalid         Cast types          Batch insert
   per ticker          rows & log           Select cols        ON CONFLICT
   with retries                                               DO UPDATE
```

Each data category (stocks, indices, VIX, macro) passes through this pipeline independently. A failure in one category does not halt the others.

---

## Future Modules

This database is designed to support downstream modules:

- **Module 2** — Feature Engineering
- **Module 3** — Regime Detection
- **Module 4** — TimesFM Training
- **Module 5** — Router
- **Module 6** — Dashboard

---

## License

This project is part of an industry project. See the repository root for license details.

---

## Backend API, Data, and Tests

The FastAPI backend (`api_server.py`) serves forecasting, descriptive HMM regime
analytics and historical risk analytics. It never downloads market data per
request: observations come from the local Parquet snapshot
(`data/market_data.parquet`) or a configured PostgreSQL database.

### Architecture

```
frontend/ (React 19 + TS + Vite, port 5173)
   └─ src/api/client.ts ──HTTP──▶ api_server.py (routes only)
                                     ├─ services/market_data_service.py → PostgreSQL | data/market_data.parquet
                                     ├─ services/model_service.py       → TimesFM (lazy, opt-in) | baselines
                                     ├─ services/regime_service.py      → models/regime/*_v2 artifacts
                                     └─ services/risk_service.py        → risk_engine/ (independent of TimesFM)
```

### Run the backend

```bash
# from the project root (quant-risk-forecast/)
python -m pip install -r requirements.txt
cp .env.example .env          # optional: set DATABASE_URL, CORS_ORIGINS, MODEL_LOADING_ENABLED
uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
```

Endpoints:

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Liveness + per-service readiness and model status |
| GET | `/api/readiness` | Readiness checklist (never masks a missing dependency) |
| GET | `/api/assets` | Authoritative supported asset universe + data coverage |
| GET | `/api/forecast/capabilities` | Methods and assets with truthful availability |
| POST | `/api/forecast` | Single-model forecast |
| POST | `/api/forecast/compare` | Multi-model comparison with held-out metrics |
| GET | `/api/analysis/regimes?asset=` | HMM regime analytics (causal filtering) |
| GET | `/api/analysis/risk?asset=` | VaR/ES, volatility, GARCH, backtest |
| GET | `/api/portfolios` | Stored portfolios (predefined paper portfolio seeded on first use) |
| POST | `/api/portfolios` | Create a portfolio (weights or quantities) |
| GET/PATCH/DELETE | `/api/portfolios/{id}` | Read, edit or delete a portfolio |
| GET | `/api/portfolios/{id}/analytics` | Valuation, holdings, weights, performance series |
| GET | `/api/portfolios/{id}/risk` | Portfolio VaR/ES, volatility, GARCH, backtest, diversification |
| GET | `/api/reports/{id}?horizonDays=` | Composed report (portfolio, risk, forecast, regime, comparison) |
| POST | `/api/assistant/chat` | Grounded research assistant (retained internally; the UI workspace is Reports) |

All non-2xx responses use one envelope:
`{"error": {"code": "...", "message": "...", "details": ...}}`.

### Run the frontend

```bash
# from the repository root (one level above quant-risk-forecast/)
cd frontend
npm install
cp .env.example .env.local    # VITE_API_BASE_URL, VITE_API_TIMEOUT_MS (optional)
npm run dev                   # http://localhost:5173
```

The client is backend-only: there is no demo/mock mode and no synthetic
fallback. If the API or a model service is unavailable, the workspace shows the
backend's explicit error or unavailable state. Workspaces: **1. Portfolio**,
**2. Research**, **3. Models**, **4. Regimes & Risk**, **5. Reports**.

### Run the tests

```bash
# backend (from quant-risk-forecast/)
python -m pytest                # unit + API integration (148 tests, offline)
python -m pytest -m unit
python -m pytest -m integration
python -m pytest -m database    # live PostgreSQL suite (needs DATABASE_URL)
python -m pytest -m live_model  # real TimesFM inference (needs PyTorch + weights)

# end-to-end workflow against a running backend
python scripts/e2e_workflow.py --base-url http://127.0.0.1:8000

# frontend (from frontend/)
npm run test                    # Vitest: client, render and interaction tests
npm run build                   # tsc -b && vite build
npm run lint                    # oxlint
```

The default backend suite pins `MARKET_DATA_SOURCE=local` and
`MODEL_LOADING_ENABLED=false` (see `tests/conftest.py`), so it is deterministic
and offline; the `database` and `live_model` suites are opt-in markers.
GitHub Actions (`.github/workflows/ci.yml`) runs the backend suite, the
PostgreSQL suite against a seeded `postgres:16` service, and the frontend lint,
typecheck, tests and production build.

### Model availability

Real TimesFM inference is the default method: `MODEL_LOADING_ENABLED=true` in
`.env.example` loads `google/timesfm-2.5-200m-pytorch` lazily, once, on the
first neural request (never at startup or during a health check). With the flag
set to `false`, neural requests return HTTP 503 `model_not_available` instead of
simulated values. Deterministic methods (`zero-baseline`, `hist-mean-baseline`,
`timesfm-shrunk-0.2`) always work and are labelled `baseline`/`shrinkage`.

### Portfolio storage

Portfolios, holdings and their allocations are persisted in `DATABASE_URL` when
configured, otherwise in a local SQLite file (`data/app_state.db`).
`PORTFOLIO_DATABASE_URL` isolates tests/CI from the application database. The
predefined "Core Growth Paper Portfolio" (SPY 30%, QQQ 25%, NVDA 15%, MSFT 15%,
AAPL 10%, GLD 5%, $100,000) is seeded on first startup, so the application opens
with a usable, fully valued portfolio. Holdings are sized from adjusted closes
at inception and are not rebalanced.

### Data lineage

- `python scripts/seed_market_data.py --validate-only` validates the shipped
  dataset and prints per-asset coverage.
- `GET /api/assets` / `/api/forecast/capabilities` expose `dataCoverage`
  (source, as-of date, staleness, dropped-row warnings). The dataset is a
  historical snapshot, not live prices.

### What works without model weights

Health, readiness, assets, capabilities, forecasts with deterministic methods,
comparison metrics, regime analytics (v2 HMM artifacts in `models/regime/`),
the full Risk Engine, and the assistant all work offline. Only `timesfm-base`
inference requires the external checkpoint.
