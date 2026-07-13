# Regime-Aware Financial Forecasting System — Project Summary

This document summarizes the changes made to transition **Module 1 (ETL)** to the US market and the complete design and implementation of **Module 2 (Feature Engineering & Dataset Preparation)**.

---

## 📂 Project Architecture

```
quant-risk-forecast/
├── config/
│   ├── settings.py            # US tickers, window settings, and start dates
│   └── database.py            # Neon PostgreSQL engine connection
├── database/
│   ├── schema.sql             # SQL schema for the 5 US-market tables
│   └── init_db.py             # Idempotent database initialisation script
├── etl/
│   ├── pipeline.py            # ETL runner for the 5 asset categories
│   ├── transform.py           # Standardised OHLCV transformer
│   ├── fetch_prices.py        # Equity daily prices
│   ├── fetch_indices.py       # S&P 500 & Nasdaq-100 index data
│   ├── fetch_vix.py           # VIX & VXN volatility indices
│   ├── fetch_commodities.py   # Gold, Silver, Crude Oil, Natural Gas
│   └── fetch_forex.py         # EUR/USD, USD/JPY, GBP/USD currency pairs
├── feature_engineering/
│   ├── load_data.py           # Step 1: Fetch raw data from Neon DB
│   ├── merge_assets.py        # Step 2: Pivot & merge categories on date
│   ├── clean_data.py          # Step 3: Outlier clipping (5x IQR), NaNs, & gaps
│   ├── price_features.py      # Step 4: Level 1 features (Equities returns/drawdown)
│   ├── technical_indicators.py# Step 5: Level 2 features (Market Context indicators)
│   ├── volatility_features.py # Volatility helper functions
│   ├── market_features.py     # Step 6: Market context returns
│   ├── label_generator.py     # Step 7: Target label generation (20-day returns & vol)
│   ├── feature_selection.py   # Step 8: Variance & correlation filtering
│   ├── scaling.py             # Step 9: Selective scaling (indicators only)
│   ├── window_generator.py    # Step 10: Sliding window generator (120-day inputs)
│   ├── dataset_splitter.py    # Step 11: Chronological splitter (Train/Val/Test)
│   ├── save_dataset.py        # Step 12: Parquet & metadata persistence
│   ├── market_events.py       # Historical crisis boundaries generator
│   └── pipeline.py            # Master feature engineering orchestrator
├── .gitignore                 # Excludes caches, secrets (.env), and large Parquets
└── requirements.txt           # Core and engineering dependencies
```

---

## 🛠️ Module 1: ETL Refactoring (US Market)

The ETL pipeline was converted from the Indian market (NIFTY 50) to a comprehensive US-Market dataset spanning from **January 1, 1995 to the Present**.

### 1. Asset Scope
- **US Equities (15):** `AAPL`, `MSFT`, `NVDA`, `GOOGL`, `META`, `AMZN`, `WMT`, `JPM`, `BAC`, `JNJ`, `UNH`, `XOM`, `CVX`, `CAT`, `AMD`.
- **Market Indices (2):** S&P 500 (`^GSPC`), Nasdaq-100 (`^NDX`).
- **Volatility (2):** VIX (`^VIX`), VXN (`^VXN`).
- **Commodities (4):** Gold (`GC=F`), Silver (`SI=F`), WTI Crude Oil (`CL=F`), Natural Gas (`NG=F`).
- **Currencies (3):** EUR/USD (`EURUSD=X`), USD/JPY (`JPY=X`), GBP/USD (`GBPUSD=X`).

### 2. Database Schema (`database/schema.sql`)
The database tables were redesigned into 5 distinct categories, all unified under a standard daily **OHLCV** format with a `UNIQUE(ticker, date)` constraint to allow idempotent UPSERTs:
1. `stock_prices`
2. `index_prices`
3. `volatility_data`
4. `commodity_prices`
5. `forex_prices`

---

## 🧠 Module 2: Feature Engineering & Dataset Preparation

This module transforms the raw market database rows into high-quality training and validation datasets. 

### 1. Hierarchical Feature Generation
To prevent feature dilution and leakage, features are generated hierarchically:
* **Level 1 (Equities Only):** Simple daily return, log return, 20-day rolling volatility, and rolling drawdown. No technical indicators (like RSI or MACD) are computed for equities.
* **Level 2 (Market Context Only):** The 11 broader market assets receive the full suite of technical indicators:
  - **Trend:** SMA (20, 50, 200), EMA (20, 50)
  - **Momentum:** RSI (14), MACD (12, 26, 9), Momentum (10), ROC (10)
  - **Volatility:** ATR (14), Historical Volatility (60)
  - **Statistical:** 20-day rolling mean, std, variance, and 60-day skewness and kurtosis.

### 2. Selective Scaling Strategy
To maintain the mathematical properties of returns, we use a selective scaling approach:
* **No Scaling:** Daily returns, log returns, drawdowns, and rolling volatility values are left **unscaled**.
* **StandardScaler:** Applied **only** to technical indicator columns (RSI, SMA, EMA, MACD, etc.).
* **Leakage Prevention:** Scaler is fitted on the training split only (`<= 2020-12-31`) and saved to `scaler.joblib` to be reused during validation and testing.

### 3. Forward-Looking Labels
Generates supervised labels based on the configurable `LABEL_HORIZON` (default 20 trading days):
* **Future Return:** Simple price change over the forward horizon: `close[t+h] / close[t] - 1`
* **Future Realised Volatility:** Annualised standard deviation of log returns over the forward horizon.
* *Note: VaR and Expected Shortfall calculations are deferred to downstream expert modules.*

### 4. Sliding Windowing & Metadata
Converts the daily aligned feature matrix into overlapping window vectors of `WINDOW_LENGTH` (default 120 days). Each window is supplemented with metadata used by the router:
* Window average return
* Window rolling volatility
* Window maximum drawdown
* Window boundary dates (`window_start_date`, `window_end_date`)

---

## 📈 Dataset Splits & Deliverables

After running `python feature_engineering/pipeline.py`, the pipeline outputs the following files to `processed_data/`:

| Output File | Description | Period / Contents |
|---|---|---|
| 📄 `train.parquet` | Training split for expert models | `1995-01-01` to `2020-12-31` |
| 📄 `validation.parquet` | Out-of-sample tuning split | `2021-01-01` to `2023-12-31` |
| 📄 `test.parquet` | Holdout evaluation split | `2024-01-01` to Present |
| 📄 `metadata.json` | Pipeline metadata configuration | Dates, feature counts, and settings |
| 📄 `feature_list.json` | Final list of selected features | Excludes low-variance and highly correlated features |
| 📦 `scaler.joblib` | Saved StandardScaler | Fit parameters from training data |
| 📊 `market_events.csv` | Historical market events database | 11 major crises (e.g. Dot-com, GFC, COVID) |

---

## 🚀 Execution Instructions

### 1. Populate Neon DB via ETL
```bash
python main.py
```

### 2. Run Feature Engineering Pipeline
```bash
python feature_engineering/pipeline.py
```
