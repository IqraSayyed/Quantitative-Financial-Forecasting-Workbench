# Module 1 — Cloud ETL Pipeline: ETL Process Summary

## What Was Built

A complete, production-grade ETL pipeline for collecting Indian financial market data and storing it in Neon PostgreSQL. **22 files** were created across 6 directories.

---

## Files Created

### Config (3 files)
| File | Purpose |
|------|---------|
| `config/settings.py` | Pydantic Settings loading from `.env`; contains all ticker lists (NIFTY50, BANKNIFTY, indices, VIX, macro) |
| `config/database.py` | SQLAlchemy engine + `get_session()` context manager with commit/rollback |
| `config/logging_config.py` | Dual file + console logging with timestamped log files |

### Database (3 files)
| File | Purpose |
|------|---------|
| `database/schema.sql` | 4 tables: `stock_prices`, `index_prices`, `vix_data`, `macro_data` with `UNIQUE(ticker, date)` and performance indexes |
| `database/init_db.py` | Reads and executes `schema.sql` — idempotent via `IF NOT EXISTS` |
| `database/migrations/` | Placeholder for future Alembic migrations |

### ETL (9 files)
| File | Purpose |
|------|---------|
| `etl/_fetcher.py` | Shared yfinance logic: column standardization, retries (3 attempts, exponential backoff), per-ticker error isolation |
| `etl/fetch_prices.py` | NIFTY50 + BANKNIFTY stocks (55 unique tickers) |
| `etl/fetch_indices.py` | NIFTY50, BANKNIFTY, SENSEX indices |
| `etl/fetch_vix.py` | India VIX |
| `etl/fetch_macro.py` | USDINR, US10Y, Gold, Crude Oil |
| `etl/validate.py` | 6 validation checks: invalid tickers, bad dates, duplicates, negative prices, negative volume, missing OHLC |
| `etl/transform.py` | Type casting, column selection, VIX vs OHLCV schema handling |
| `etl/load_database.py` | PostgreSQL UPSERT via `ON CONFLICT DO UPDATE`, 1000-row batches |
| `etl/pipeline.py` | Master orchestrator: init DB → fetch → validate → transform → load → summary |

### Root (4 files)
| File | Purpose |
|------|---------|
| `main.py` | Entry point — `python main.py` |
| `.env.example` | Template with all required environment variables |
| `requirements.txt` | Pinned dependencies (SQLAlchemy, psycopg2, yfinance, tenacity, etc.) |
| `README.md` | Full documentation |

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

## Key Design Decisions

- **DRY fetching**: All `fetch_*` modules are thin wrappers around `_fetcher.py` which handles retries, column standardization, and error isolation.
- **UPSERT**: `ON CONFLICT (ticker, date) DO UPDATE` makes the pipeline idempotent — safe to re-run.
- **Error isolation**: Each ticker is fetched independently; one failure doesn't halt the pipeline.
- **Batch inserts**: 1000-row chunks balance memory and Neon throughput.

---

## Database Schema

| Table           | Description                                |
| --------------- | ------------------------------------------ |
| `stock_prices`  | Daily OHLCV for NIFTY50 + BANKNIFTY stocks |
| `index_prices`  | Daily OHLCV for NIFTY50, BANKNIFTY, SENSEX |
| `vix_data`      | Daily India VIX values                     |
| `macro_data`    | USDINR, US 10Y Yield, Gold, Crude Oil      |

---

## Validation Checks

- ✅ All 14 Python files parse without syntax errors.
- ✅ Project structure matches the specification.
- ✅ Old `data_pipeline/`, `notebooks/`, and `config/config.py` stubs removed.

---

## Next Steps

1. **Create `.env`** — Copy `.env.example` to `.env` and add your Neon connection string.
2. **Install dependencies** — `pip install -r requirements.txt`
3. **Run** — `python main.py`
4. **Add `.env` to `.gitignore`** to prevent credential leaks.
