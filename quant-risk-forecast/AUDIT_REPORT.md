# Full Project Status Audit: TimesFM Financial Forecasting & Risk Analytics Platform

**Auditor:** Senior ML Engineer & Quantitative Research Auditor  
**Date:** October 25, 2026  
**Repository:** `Industry-Project/quant-risk-forecast`  
**Workspace Root:** `c:\Users\om jadhav\Industry-Project\quant-risk-forecast`  
**Audit Scope:** End-to-end repository inspection across source code, configurations, data artifacts, model artifacts, execution logs, and documentation.  
**Constraint Applied:** Strictly audit and inspection. No files, code, or environments were modified or executed destructively.

---

## A. Executive Summary

### 1. Overall Project Status
The project is currently a **partially implemented, fragmented pipeline** that transitions from functional data ingestion and feature engineering into **unimplemented and mocked model components**. 

- **Data Ingestion (ETL)** and **Feature Engineering** have been written and executed against a live Neon PostgreSQL database, producing structured historical datasets for the US market.
- **Market Regime Detection (HMM)** has been executed and generated artifacts, but suffers from **severe future-data leakage** (trained on concatenated train, validation, and test sets) and a **pathological regime-to-expert mapping** (the calmest, lowest-volatility regime is mapped to "Crisis", while the highest-drawdown crash regime is mapped to "Bull").
- **TimesFM General PEFT/LoRA Training**, **Regime-Specific Expert LoRAs**, **MoE Router**, and **Financial Risk Forecasting Engine** are **not trained or implemented**. The existing model integration layer (`models/model_manager.py`) consists of a **fallback mock model** (`nn.Linear(120, 20)`) with arbitrary hardcoded scalar multipliers (+1.05 for bull, -0.85 for bear, -1.40 for crisis).
- **API, Dashboard, and Automated Tests** do not exist (`tests/` contains only `.gitkeep`; no web framework or API code exists).

### 2. Module Status Breakdown
| Status Level | Modules / Components |
|---|---|
| **Fully Validated** (0) | *None* |
| **Executed & Partially Complete** (2) | Module 1 (ETL Pipeline), Module 2 (Feature Engineering) |
| **Executed but Flawed / Leakage** (1) | Module 3 (HMM Regime Detection) |
| **Partially Implemented (Dataloader Only)** (1) | Module 4 (TimesFM PEFT Dataset / Loader) |
| **Mocked / Not Started** (4) | Module 5 (Expert LoRAs), Module 6 (MoE Router & Inference Engine), Module 7 (Risk Forecasting Engine), Module 8 (API & Dashboard) |
| **Blocked / Invalidated** (1) | Module 9 (Research Validation & Benchmarking) |

### 3. Top Three Critical Remaining Tasks
1. **Fix Critical Methodological Flaws in Modules 2 & 3:**
   - Eliminate HMM future-data leakage by fitting the HMM and regime scaler **strictly on the training split** (`<= 2020-12-31`).
   - Re-engineer `cluster_mapping.py` so regime classification considers volatility, drawdown, and downside semi-variance—not merely sorting by `avg_return`.
   - Resolve dataset discrepancies (dropped tickers `GOOGL`/`META`, sparse cross-ticker NaNs, and conflicting split dates between Module 2 and Module 3).
2. **Implement Real TimesFM Model Loading and LoRA Fine-Tuning Loops (Modules 4 & 5):**
   - Provide an actual training script using Hugging Face PEFT or Google TimesFM PyTorch API to train the General adapter and the 3 Expert adapters (Bull, Bear, Crisis), replacing `MockTimesFMExpert`.
3. **Build the MoE Routing and Quantitative Risk Engines (Modules 6 & 7):**
   - Implement online inference (taking historical data -> windowing -> HMM regime posteriors -> probability-weighted or hard routing -> TimesFM prediction).
   - Implement defensible parametric/non-parametric Value at Risk (VaR) and Expected Shortfall (ES) calculations with backtesting validation.

### 4. Biggest Technical & Research Risk
**Severe Data Leakage & Inverted Market Regimes invalidate all downstream learning:**
Because the HMM was fitted on the entire historical timeline (1995–2026), out-of-sample test boundaries are compromised. Compounding this, the mapping logic classified the most stable market state as "Crisis" and the most severe market crash state as "Bull". If LoRA experts are trained on these labels, the "Crisis" expert will learn calm bull-market dynamics, and the "Bull" expert will learn crash mechanics, completely destroying the economic and quantitative validity of the system.

---

## B. Module-by-Module Status Table

| Module / Component | Implementation Status | Execution Evidence | Validation Status | Evidence / Artifacts | Missing Work | Blockers |
|---|---|---|---|---|---|---|
| **1. Data Ingestion (ETL)** | Implemented | Executed | Partially Validated | `etl/*.py`, `database/schema.sql`, `logs/pipeline_20260714_132554.log` | Resolve `index_prices` load error in early runs; update legacy documentation (`README.md`). | None |
| **2. Feature Engineering & Windowing** | Implemented | Executed | Partially Validated (Flawed) | `feature_engineering/*.py`, `processed_data/daily/*.parquet`, `scaler.joblib` | Prevent dropping `GOOGL` & `META`; fix cross-ticker NaN columns; reconcile train/val split dates with Module 3. | High NaN threshold (0.30) drops post-2000 IPOs. |
| **3. HMM Regime Detection** | Implemented | Executed | Invalidated (Severe Flaws) | `regime_detection/*.py`, `models/regime/*.json`, `regime_model.pkl`, `evaluation/regime/*.png` | Fit HMM only on train split; fix cluster mapping logic; re-integrate VIX feature. | Methodological target contamination; inverted mapping logic. |
| **4. General TimesFM PEFT/LoRA** | Partially Implemented (Dataloader only) | Executed (Data loader only) | Not Validated | `training/dataset.py`, `training/dataloader.py`, `training/test_dataset.py`, `module4_scaler.pkl` | TimesFM base model loading; LoRA PEFT training loop; optimizer; loss function; checkpoint saving. | No TimesFM training script; `timesfm` missing from `requirements.txt`; physical model weights absent. |
| **5. Regime-Specific Expert LoRAs** | Mocked Only | Executed (Mock only) | Not Validated | `models/model_manager.py` (`MockTimesFMExpert`), `models/test_loader.py` | Real training of Bull, Bear, and Crisis adapters; adapter weights persistence; file naming fix (`bear_train.parquet` vs `train.parquet`). | Module 4 unbuilt; mock fallback hides lack of actual models. |
| **6. MoE Router & Inference Engine** | Not Started (Stub only) | Not Executed | Not Validated | `models/expert_loader.py` (simple dict dispatcher) | End-to-end inference pipeline: Raw data -> HMM inference -> Routing strategy -> TimesFM prediction -> Output formatting. | Missing real trained models and HMM online inference module. |
| **7. Risk Forecasting Engine** | Not Started | Not Executed | Not Validated | None (`label_generator.py` line 8 notes it is deferred) | Volatility forecasting, Parametric/Historical/Filtered bootstrap VaR & ES, Kupiec POF backtests, risk distribution modeling. | Requires model predictions and residual analysis. |
| **8. Dashboard, API & Deployment** | Not Started | Not Executed | Not Validated | None | FastAPI / Flask backend; Streamlit / React frontend; Dockerfile; deployment configs; production monitoring. | Core forecasting and risk modules do not exist. |
| **9. Research Validation & Benchmarks** | Not Started | Not Executed | Blocked | `models/regime/model_selection_report.json` (AIC/BIC only) | Naive / ARIMA / Base TimesFM baselines; MAE/RMSE/CRPS metrics; out-of-sample walk-forward backtest; ablation study. | Blocked by Modules 4, 5, 6, 7. |

---

## C. Detailed Audit for Each Module

### Module 1 — Data Ingestion (ETL)
* **Status:** Implemented, Executed, Partially Validated.
* **1. What is Implemented:**
  - Complete ETL pipeline in `etl/`: `_fetcher.py`, `fetch_prices.py`, `fetch_indices.py`, `fetch_vix.py`, `fetch_commodities.py`, `fetch_forex.py`, `validate.py`, `transform.py`, `load_database.py`, and orchestrator `pipeline.py`.
  - Database schema in `database/schema.sql` defining 5 tables: `stock_prices`, `index_prices`, `volatility_data`, `commodity_prices`, `forex_prices` with `UNIQUE(ticker, date)` constraints and indexed columns.
  - Configuration in `config/settings.py` for 15 US large-cap equities, 2 market indices (`^GSPC`, `^NDX`), 2 volatility indices (`^VIX`, `^VXN`), 4 commodities (`GC=F`, `SI=F`, `CL=F`, `NG=F`), and 3 forex pairs (`EURUSD=X`, `JPY=X`, `GBPUSD=X`).
* **2. What has Demonstrably Run:**
  - `logs/pipeline_20260714_132554.log` demonstrates successful execution:
    - 110,570 stock rows fetched and loaded (AAPL, AMD, AMZN, BAC, CAT, CVX, GOOGL, JNJ, JPM, META, MSFT, NVDA, UNH, WMT, XOM).
    - 14,338 volatility rows loaded (`^VIX`, `^VXN`).
    - 25,971 commodity rows loaded (`GC=F`, `SI=F`, `CL=F`, `NG=F`).
    - 19,447 forex rows loaded (`EURUSD=X`, `GBPUSD=X`, `JPY=X`).
* **3. What has been Validated:**
  - Data ingestion validation rules (`etl/validate.py`) verify 6 data quality checks (null values, negative prices, duplicate records, timestamp ordering).
* **4. Relevant Files & Artifacts:**
  - `config/settings.py`, `database/schema.sql`, `database/init_db.py`, `etl/pipeline.py`, `logs/pipeline_20260714_132554.log`.
* **5. Available Metrics:**
  - Total records loaded: >170,000 across 5 tables in Neon PostgreSQL.
* **6. Inconsistencies & Documentation Drift:**
  - `README.md` and `ETL Process Summary.md` are out of date: they still document the initial Indian market pipeline (NIFTY50, BANKNIFTY, SENSEX, India VIX) rather than the active US market setup.
  - In log `pipeline_20260714_132554.log` line 166, `index_prices` failed with error (`fetched=15,866, loaded=0, status=error`).
* **7. Next Steps:**
  - Synchronize `README.md` with the US market schema.
  - Re-verify that `index_prices` table is currently populated in the Neon PostgreSQL database.

---

### Module 2 — Feature Engineering and Dataset Generation
* **Status:** Implemented, Executed, Partially Validated (with significant data representation bugs).
* **1. What is Implemented:**
  - 12-step pipeline in `feature_engineering/`: `load_data.py`, `merge_assets.py`, `clean_data.py`, `price_features.py`, `technical_indicators.py`, `volatility_features.py`, `market_features.py`, `label_generator.py`, `feature_selection.py`, `scaling.py`, `window_generator.py`, `dataset_splitter.py`, `save_dataset.py`, `market_events.py`.
  - Produces both daily (`stride=1`) and monthly (`stride=21`) sliding windows with 120-day historical context and 20-day forward labels.
* **2. What has Demonstrably Run:**
  - Full execution confirmed by `processed_data/daily/` and `processed_data/monthly/` artifacts created on 2026-07-22:
    - `daily/train.parquet`: 56,290 rows × 206 features.
    - `daily/validation.parquet`: 10,153 rows × 206 features.
    - `daily/test.parquet`: 8,541 rows × 206 features.
    - `scaler.joblib`: fitted `StandardScaler` on training split indicators.
* **3. Critical Flaws, Bugs & Risks Discovered:**
  - **Severe Ticker Loss (`GOOGL` and `META` dropped):** In `clean_data.py` (lines 100–124), `drop_high_nan_columns(threshold=0.30)` drops any column with >30% NaN values. Because historical data begins on 1995-01-01, GOOGL (IPO Aug 2004, ~31% NaN) and META (IPO May 2012, ~55% NaN) exceeded this threshold. As a result, both tickers were dropped from the feature set and target label set (`label_columns` in `daily/metadata.json` only contains 13 tickers).
  - **Sparse Cross-Ticker NaN Matrix:** In `window_generator.py` (lines 135–140), windows are constructed per ticker using only that ticker's columns plus market context. When concatenated into `windows_df`, other ticker columns are filled with `NaN` (verified: `MSFT_daily_return` is 100% NaN for all 5,111 AAPL rows).
  - **Split Date Conflict:** `feature_engineering/dataset_splitter.py` uses Train `<= 2020-12-31`, Val `2021-01-01` to `2023-12-31`, Test `2024-01-01` to present. However, Module 3 (`regime_detection/config.py`) sets Train `<= 2023-12-31` and Val `<= 2024-12-31`, creating split inconsistency.
  - **Double-Scaling Inconsistency:** `feature_engineering/scaling.py` selectively scales technical indicators and preserves returns. Later, Module 4 (`training/preprocessing.py`) creates `module4_scaler.pkl` which scales all 206 columns indiscriminately, resulting in double standardization of indicators and unexpected normalization of returns.
* **4. Next Steps:**
  - Modify `clean_data.py` to handle differing asset start dates without dropping prominent assets like Google and Meta.
  - Fix window generation so that sequences contain either unstacked multi-asset features or cleanly isolated single-asset sequences.
  - Unify scaling into a single, well-defined step.

---

### Module 3 — HMM Market-Regime Detection
* **Status:** Implemented, Executed, Invalidated due to Methodology & Mapping Inversion.
* **1. What is Implemented:**
  - Full regime pipeline in `regime_detection/`: `load_data.py`, `regime_features.py`, `clustering.py`, `hmm_model.py`, `gmm_model.py`, `cluster_analysis.py`, `cluster_mapping.py`, `window_labeler.py`, `dataset_generator.py`, `sampling.py`, `save_model.py`, `evaluation.py`.
  - HMM training with AIC/BIC model selection over candidate states $K \in [3, 4, 5, 6]$.
* **2. What has Demonstrably Run:**
  - Log `logs/pipeline_20260722_094848.log` documents full pipeline execution (10.4 seconds).
  - Discovered optimal HMM with $K=6$ regimes based on BIC (-28077.09).
  - Generated and saved artifacts in `models/regime/` (`regime_model.pkl`, `regime_scaler.joblib`, `cluster_mapping.json`, `regime_statistics.json`, `sampling_weights.json`, `model_selection_report.json`).
  - Saved 5 plots in `evaluation/regime/`.
* **3. Critical Flaws, Bugs & Research Leakage Discovered:**
  - **Major Future-Data Leakage (Target Contamination):** In `regime_detection/pipeline.py` (lines 86–115), monthly splits for train, validation, and test are concatenated into `monthly_all`. Both the `regime_scaler` and the GaussianHMM are fitted on this combined 1995–2026 dataset. The test set was directly used to fit the model parameters.
  - **Pathological Cluster-to-Expert Mapping:** In `regime_detection/cluster_mapping.py` (lines 59–93), regimes are mapped to experts solely by sorting `avg_return` in ascending order:
    - **Regime 2** has `avg_return` = +0.000504, `avg_volatility` = 0.1339, and `avg_drawdown` = -0.0791 (the calmest, lowest-volatility regime in the entire dataset). It was mapped to **"Crisis"**!
    - **Regime 5** has `avg_return` = +0.000755, `avg_volatility` = 0.6649, and `avg_drawdown` = -0.3858 (the most extreme market distress and highest drawdown). Because its average return was marginally higher than Regime 2, it was mapped to **"Recovery" -> "Bull"**!
    - Consequently, calm market conditions are labeled as Crisis, and severe crashes are labeled as Bull.
  - **VIX Feature Missing:** In `regime_features.py` (line 81), the script searches for `^VIX_close` or `VIX_close`. Because column naming differed in `windows_df`, the VIX column was not found and defaulted to a rolling volatility percentile fallback (`WARNING | VIX column not found`).
  - **Extreme Test-Set Imbalance:**
    - Full labeled daily windows: Bull = 72,388 (96.5%), Crisis = 1,495 (2.0%), Bear = 1,101 (1.5%).
    - In the test split (`datasets/bear/bear_test.parquet`), Bear contains only **19 rows**, and Crisis contains only **37 rows**. Valid statistical evaluation is impossible with 19 samples.
* **4. Next Steps:**
  - Fit the HMM and its scaler **strictly on the training partition** (`<= 2020-12-31`).
  - Redesign `cluster_mapping.py` using multi-attribute ranking: define Crisis based on high volatility, deep drawdown, and negative skewness.
  - Resolve the VIX column lookup to incorporate actual implied volatility.

---

### Module 4 — General TimesFM PEFT/LoRA Training
* **Status:** Partially Implemented (Dataloader Only), Not Executed, Blocked.
* **1. What is Implemented:**
  - `training/config.py`: defines `SEQUENCE_LENGTH = 120`, `PREDICTION_HORIZON = 1`, `TARGET_COLUMN_SUFFIX = "future_return_20d"`.
  - `training/dataset.py`: PyTorch `FinancialDataset` for sequence reconstruction.
  - `training/dataloader.py`: PyTorch `DataLoader` factory.
  - `training/preprocessing.py`: feature column identifier and scaler loading.
  - `training/test_dataset.py`: smoke test script for batch generation.
* **2. What has Demonstrably Run:**
  - `training/test_dataset.py` was executed (verified by existing `module4_scaler.pkl` and `__pycache__`), successfully loading a batch of shape `[4, 120, 206]`.
* **3. Missing Components & Blockers:**
  - **No Model Training Code:** No training script, no PyTorch lightning or standard training loop, no optimizer, no learning rate schedule, no loss function (MSE, Huber, Quantile loss).
  - **No PEFT / LoRA Adapter Setup:** No configuration for target modules (e.g. `q_proj`, `v_proj`), rank $r$, alpha, or dropout for TimesFM.
  - **Missing Dependencies:** `timesfm` is not in `requirements.txt`.
  - **Missing Base Model & Weights:** No TimesFM model checkpoint exists in the repository.
* **4. Next Steps:**
  - Add `timesfm` or appropriate Hugging Face transformer dependency.
  - Implement a dedicated training pipeline script (`training/train_general.py`).
  - Define explicit evaluation metrics (MAE, RMSE, directional accuracy).

---

### Module 5 — Regime-Specific Expert LoRAs
* **Status:** Mocked Only / Not Implemented, Not Executed, Blocked.
* **1. What is Implemented:**
  - `models/config.py`: defines environment variables and default paths for base model and 4 adapters (`general`, `bull`, `bear`, `crisis`). All paths point to `/content/drive/MyDrive/quant-risk-forecast` (Google Colab path).
  - `models/cache.py`: thread-safe singleton cache for model reuse.
  - `models/model_manager.py`: contains `MockTimesFMExpert` (a dummy linear layer `nn.Linear(120, 20)` with hardcoded multiplier weights).
  - `models/expert_loader.py`: provides `expert_loader.get("bull")`, etc.
  - `models/test_loader.py`: tests loading and inference across the mock models.
* **2. What has Demonstrably Run:**
  - `models/test_loader.py` has run in the past, executing mock inference through `MockTimesFMExpert`.
* **3. Critical Flaws & Missing Work:**
  - **No Real Expert Weights Exist:** No fine-tuned adapter weights exist locally or in accessible cloud storage.
  - **File Naming Discrepancy:** `regime_detection/dataset_generator.py` saves expert datasets as `bear_train.parquet`, `bull_train.parquet`, etc. But `training/dataloader.py` looks for `train.parquet` inside the directory, which raises a `FileNotFoundError` unless manually renamed.
  - **Extreme Sample Scarcity for Bear & Crisis:** In `datasets/bear/bear_train.parquet`, there are only 1,031 samples (compared to 63,992 for bull). LoRA fine-tuning with 1,000 samples requires careful regularization or synthetic oversampling.
* **4. Next Steps:**
  - Fix filename generation in `dataset_generator.py` to match `dataloader.py`.
  - Implement the expert training script (`training/train_experts.py`).
  - Train genuine LoRA adapters and save physical weights to `models/adapters/{expert_name}/`.

---

### Module 6 — MoE-Style Router and Inference Engine
* **Status:** Not Started / Conceptual Stubs Only.
* **1. What is Implemented:**
  - `models/expert_loader.py` provides a simple dictionary lookup to retrieve an expert model.
* **2. Missing Components & Blockers:**
  - No dynamic router exists (neither hard gating via HMM argmax nor soft ensemble via HMM posterior probability weighting).
  - No prediction-time pipeline exists to take the latest market window, compute HMM state posteriors, dispatch to experts, and compute weighted forecasts.
  - No fallback handling for missing data or multi-asset inference.
* **3. Next Steps:**
  - Implement `inference/router.py` to support:
    1. Hard routing: $y = f_{\text{expert}}(x)$ where $\text{expert} = \arg\max P(\text{regime}|x)$.
    2. Soft routing: $y = \sum_k P(R_k|x) f_k(x)$.
  - Build an end-to-end inference script that ingests current market data and outputs forecasts.

---

### Module 7 — Financial Risk Forecasting Engine
* **Status:** Not Started.
* **1. What is Implemented:**
  - Forward-looking realized volatility label generation in Module 2 (`feature_engineering/label_generator.py`).
* **2. Missing Components & Blockers:**
  - **Value at Risk (VaR):** Neither Parametric (Gaussian/Student-t), Historical, nor Filtered Historical Simulation VaR is implemented.
  - **Expected Shortfall (ES / CVaR):** No conditional tail expectation calculation exists.
  - **Volatility Forecasting:** No GARCH, HAR, or TimesFM volatility head exists.
  - **Risk Validation:** No backtesting (Kupiec proportion of failures test, Christoffersen independence test) exists.
* **3. Next Steps:**
  - Create `risk/` package with `var_engine.py`, `es_engine.py`, and `backtest.py`.
  - Construct empirical prediction intervals or quantile forecast heads to generate defensible return distributions.

---

### Module 8 — Dashboard, API, and Deployment
* **Status:** Not Started.
* **1. What is Implemented:**
  - None.
* **2. Missing Components & Blockers:**
  - No REST API (FastAPI, Flask) for serving predictions.
  - No UI / Dashboard (Streamlit, React) for visualizing regimes, forecasts, and risk metrics.
  - No Dockerfile, `docker-compose.yml`, or deployment configuration.
  - No automated tests in `tests/` (only `tests/.gitkeep` exists).
* **3. Next Steps:**
  - Build a FastAPI service (`api/main.py`) exposing `/predict`, `/regime`, and `/risk` endpoints.
  - Implement a lightweight Streamlit dashboard (`dashboard/app.py`).
  - Containerize the application with Docker.

---

### Module 9 — Research Validation and Reproducibility
* **Status:** Blocked / Flawed.
* **1. What is Implemented:**
  - HMM model selection evaluation using AIC/BIC across 3–6 states (`models/regime/model_selection_report.json`).
  - 5 diagnostic plots in `evaluation/regime/` (transition matrix, duration histogram, regime distribution, regime timeline, model selection curve).
* **2. Missing Components & Methodological Issues:**
  - **Zero Forecasting Baselines:** No naive persistence baseline, historical mean, ARIMA, or vanilla TimesFM evaluation.
  - **Zero Forecasting Metrics:** No out-of-sample MAE, RMSE, MAPE, or Directional Accuracy recorded for any model.
  - **Severe Target Leakage:** As noted in Module 3, the HMM regime boundaries were learned using test-set data.
  - **No Backtesting of Trading or Risk Strategies:** No simulation of P&L, Sharpe ratio, or drawdown under regime routing.
* **3. Next Steps:**
  - Implement a rigorous evaluation benchmark script (`evaluation/benchmark.py`) comparing Naive, Un-tuned TimesFM, General LoRA, Hard MoE, and Soft MoE across clean out-of-sample test data.

---

## D. Artifact Inventory

| Relative Path | Artifact Type | Module | Purpose | Status / Integrity | Evidence of Use |
|---|---|---|---|---|---|
| `database/schema.sql` | SQL DDL | 1 | 5 US market tables with UNIQUE constraints | Valid | Executed via `database/init_db.py` |
| `processed_data/scaler.joblib` | Scikit-learn Scaler | 2 | Fitted StandardScaler on training technical indicators | Valid | Generated by `feature_engineering/pipeline.py` |
| `processed_data/daily/train.parquet` | Parquet Dataset | 2 | Daily sliding windows (Train: 1995–2020) | Valid (56,290 rows) | Produced by Module 2 pipeline |
| `processed_data/daily/validation.parquet` | Parquet Dataset | 2 | Daily sliding windows (Val: 2021–2023) | Valid (10,153 rows) | Produced by Module 2 pipeline |
| `processed_data/daily/test.parquet` | Parquet Dataset | 2 | Daily sliding windows (Test: 2024–2026) | Valid (8,541 rows) | Produced by Module 2 pipeline |
| `processed_data/daily/feature_list.json` | JSON Config | 2 | 206 selected feature column names | Valid | Produced by `feature_selection.py` |
| `processed_data/daily/metadata.json` | JSON Config | 2 | Dataset metadata, dates, label columns | Incomplete (13 tickers; GOOGL & META missing) | Produced by `save_dataset.py` |
| `processed_data/monthly/*.parquet` | Parquet Dataset | 2 | Monthly sliding windows (stride=21) | Valid (3,575 total rows) | Input to Module 3 HMM training |
| `models/regime/regime_model.pkl` | Pickled Model | 3 | GaussianHMM (6 hidden components) | Flawed (Fitted on train+val+test data) | Produced by `regime_detection/pipeline.py` |
| `models/regime/regime_scaler.joblib` | Scikit-learn Scaler | 3 | Scaler for regime feature vectors | Flawed (Fitted on train+val+test data) | Produced by `regime_features.py` |
| `models/regime/cluster_mapping.json` | JSON Config | 3 | Regime-to-expert mapping dictionary | Flawed (Crisis/Bull labels inverted) | Produced by `cluster_mapping.py` |
| `models/regime/regime_statistics.json` | JSON Config | 3 | Per-regime mean return, vol, drawdown, transitions | Valid record of flawed states | Produced by `cluster_analysis.py` |
| `models/regime/model_selection_report.json` | JSON Report | 3 | AIC / BIC scores across states 3, 4, 5, 6 | Valid | Confirms 6 states selected via BIC |
| `models/regime/sampling_weights.json` | JSON Config | 3 | Inverse frequency sampling weights | Valid | Bull: 1.0, Crisis: 45.06, Bear: 62.07 |
| `datasets/general/*.parquet` | Parquet Dataset | 3 | Labeled daily windows for General training | Valid (74,984 total rows) | Used by `training/test_dataset.py` |
| `datasets/bear/bear_*.parquet` | Parquet Dataset | 3 | Labeled daily windows for Bear expert | Incompatible filenames with `dataloader.py` | 1,031 train / 51 val / 19 test rows |
| `datasets/bull/bull_*.parquet` | Parquet Dataset | 3 | Labeled daily windows for Bull expert | Incompatible filenames with `dataloader.py` | 63,992 train / 3,317 val / 5,079 test rows |
| `datasets/crisis/crisis_*.parquet` | Parquet Dataset | 3 | Labeled daily windows for Crisis expert | Incompatible filenames with `dataloader.py` | 1,420 train / 38 val / 37 test rows |
| `dataset_package.zip` | ZIP Archive | 3/4 | Packaged parquet datasets & scaler | Unprefixed filenames inside archive | 41.3 MB archive ready for Colab |
| `processed_data/module4_scaler.pkl` | Scikit-learn Scaler | 4 | StandardScaler fitted on all 206 features | Redundant / Conflicting with Module 2 scaler | Generated by `training/preprocessing.py` |
| `evaluation/regime/*.png` | PNG Plots (5) | 3/9 | HMM diagnostic and transition plots | Valid plots of flawed model | Generated by `regime_detection/evaluation.py` |

---

## E. End-to-End Pipeline Status

```
[Raw Market Data] ──▶ [Feature Engineering] ──▶ [Window Generation] ──▶ [HMM Regime Detection]
       ✓ (Passed)                ✓ (Passed)                ✓ (Passed)            ✗ (BROKEN: Data Leakage &
                                                                                   Inverted Mapping)
                                                                                          │
                                                                                          ▼
[API / Dashboard] ◀── [Risk Analytics Engine] ◀── [TimesFM Forecast] ◀── [MoE Expert Routing]
  ✗ (NOT STARTED)        ✗ (NOT STARTED)             ✗ (MOCKED ONLY)          ✗ (NOT STARTED)
```

### Transition-by-Transition Analysis
1. **Market Data (Neon DB) → Feature Engineering:**
   - *Status:* **Working.** Successfully extracted >170,000 records and generated technical features.
2. **Feature Engineering → Window Generation:**
   - *Status:* **Working with Data Defects.** Windows are generated, but cross-ticker features contain unhandled NaNs, and GOOGL/META were dropped.
3. **Window Generation → HMM Regime Prediction:**
   - *Status:* **BROKEN.** This is the **first broken transition in the pipeline**. The HMM was trained across all data splits (data leakage), and the state-to-expert mapping is inverted (calm mapped to crisis; crash mapped to bull).
4. **HMM Regime Prediction → MoE Expert Routing:**
   - *Status:* **Broken / Unimplemented.** No routing logic exists to translate posterior probabilities into expert weighting or dispatch.
5. **MoE Expert Routing → TimesFM Forecasting:**
   - *Status:* **Broken / Mocked.** No physical TimesFM model or LoRA adapters exist; code falls back to `MockTimesFMExpert` (a dummy linear layer).
6. **TimesFM Forecasting → Financial Risk Calculations:**
   - *Status:* **Unimplemented.** No risk metrics (VaR, ES) are computed from predictions.
7. **Risk Calculations → API / Dashboard Output:**
   - *Status:* **Unimplemented.** No service or frontend exists.

---

## F. Research-Readiness Assessment

The project is currently:
> **A collection of early-stage pipeline components with serious methodological defects and mocked model layers.**

It is **NOT** a working end-to-end prototype, **NOT** a technically tested forecasting system, and **NOT** a research-validated forecasting and risk system.

### Justification:
1. **Model Absence:** The core predictive engines (Google TimesFM, General LoRA, Bull LoRA, Bear LoRA, Crisis LoRA) do not exist in code or weight files. The pipeline currently executes through a dummy `nn.Linear` mock layer.
2. **Methodological Invalidation:** The HMM regime classifier violates fundamental time-series research protocols by training on the test set and reversing the economic definition of "Crisis" and "Bull".
3. **Missing Quantitative Capabilities:** No financial risk forecasting (VaR/ES) or statistical baselines exist.

---

## G. Prioritized Remaining-Work Plan

### Phase 1: Critical Blockers (P0)
- [ ] **Fix HMM Data Leakage:** Modify `regime_detection/pipeline.py` to train the HMM and `regime_scaler` strictly on the training partition (`target_date <= 2020-12-31`).
- [ ] **Fix Inverted Regime Mapping:** Rewrite `regime_detection/cluster_mapping.py` to identify regimes using multi-factor ranking (volatility, drawdown, and negative returns for Crisis; high returns and low volatility for Bull).
- [ ] **Fix Ticker Dropping (`GOOGL`/`META`):** Update `feature_engineering/clean_data.py` to avoid dropping post-2000 assets simply because historical data starts in 1995.
- [ ] **Fix Expert Parquet Filenames:** Align `regime_detection/dataset_generator.py` and `training/dataloader.py` so dataset filenames match (`train.parquet`, `validation.parquet`, `test.parquet`).

### Phase 2: Core Model Implementation & LoRA Training (P1)
- [ ] **Implement TimesFM Model Wrapper:** Add official `timesfm` package and Hugging Face PEFT integration in `models/model_manager.py`.
- [ ] **Implement General LoRA Training Pipeline:** Create `training/train_general.py` to fine-tune TimesFM on `datasets/general/train.parquet`.
- [ ] **Implement Expert LoRA Training Pipeline:** Create `training/train_experts.py` to fine-tune the 3 regime experts on `bull`, `bear`, and `crisis` splits.
- [ ] **Unify Scaler Logic:** Eliminate the conflicting `module4_scaler.pkl` in favor of the pipeline's selective indicator scaler.

### Phase 3: MoE Routing & Inference Engine (P1)
- [ ] **Implement Online Regime Predictor:** Build an inference module that takes the last 120 days of market data and outputs calibrated HMM regime probabilities.
- [ ] **Implement Soft & Hard MoE Routers:** Build `models/router.py` supporting both probability-weighted ensemble forecasting and argmax hard routing.

### Phase 4: Financial Risk Forecasting Engine (P2)
- [ ] **Implement VaR & ES Calculations:** Implement parametric, historical, and Monte Carlo/bootstrap Value at Risk (95% and 99%) and Expected Shortfall in `risk/analytics.py`.
- [ ] **Implement Risk Backtesting:** Implement Kupiec POF and Christoffersen independence tests to statistically validate risk coverage.

### Phase 5: Research Validation & Benchmarking (P2)
- [ ] **Implement Baseline Models:** Add historical persistence, moving average, ARIMA, and zero-shot base TimesFM as formal benchmarks.
- [ ] **Run Comprehensive Out-of-Sample Evaluation:** Compute MAE, RMSE, Directional Accuracy, and Sharpe ratios across assets and regimes on holdout data (`2024–2026`).

### Phase 6: API, Dashboard & Deployment (P3)
- [ ] **Build FastAPI Backend:** Create endpoints for historical data, regime state, multi-step forecasts, and risk metrics.
- [ ] **Build Streamlit Dashboard:** Build an interactive UI displaying regime indicators, fan charts of forecasts, and risk metrics.
- [ ] **Dockerize Application:** Provide `Dockerfile` and `docker-compose.yml`.

---

## H. Questions Requiring User Input

1. **Model Training Hardware & Environment:** Where do you intend to train the actual TimesFM base model and LoRA adapters (locally with an NVIDIA GPU, or remotely via Google Colab / AWS / GCP)?
2. **TimesFM Version Preference:** Do you intend to use Google's official `timesfm-1.0-200k` checkpoint or the newer `timesfm-2.0-500m` architecture?
3. **Asset Universe Inception Boundary:** Should we adjust the historical start date from `1995-01-01` to `2004-08-01` (Google's IPO date) or `2012-05-01` (Meta's IPO date), or utilize a ragged time-series strategy so modern tech leaders are not dropped?

---

## Final Recommendation: Single Best Next Action
**The single best next action is to fix the HMM regime detection pipeline (`regime_detection/pipeline.py` and `regime_detection/cluster_mapping.py`) to eliminate test-set leakage and correct the inverted regime-to-expert mapping.** All downstream LoRA expert training and routing depend entirely on having correct, uncompromised regime datasets.
