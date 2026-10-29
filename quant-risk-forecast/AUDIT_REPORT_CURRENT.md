# Full Repository Audit Report — Quant Risk Forecast Web Application

**Document:** `AUDIT_REPORT_CURRENT.md`  
**Repository:** `Industry-Project/quant-risk-forecast` & `Industry-Project/frontend`  
**Auditor:** Senior ML Engineer, Quantitative Risk Researcher, and Software Architect  
**Audit Date:** October 28, 2026  
**Status:** Complete, Evidence-Based System Audit  

---

## 1. Executive Summary

This comprehensive audit evaluates the unified codebase of the **Quant Risk Forecast** application following the consolidation of the React frontend, the FastAPI backend stub, the Google TimesFM 2.5 PyTorch foundation model and LoRA expert adapters, the Gaussian Hidden Markov Model (HMM) regime detection engine, and the statistical Risk Engine (`risk_engine/`).

### Overall System Assessment
The codebase possesses individual modules of high quantitative maturity, most notably the newly implemented Risk Engine (`risk_engine/`, 48/48 unit tests passing) and the out-of-sample research validation framework (`evaluation/research_validation.py`). Furthermore, the frontend (`frontend/`) contains a sophisticated, institutional-grade UI designed for regime-aware financial time-series forecasting and risk profiling.

However, **the production application is currently in an entirely disconnected, mock-dependent state**:
1. **Frontend-Backend Disconnection:** The frontend defaults to `'mock'` mode (`apiClient.config.mode = 'mock'`). When switched to `'live'`, it calls a FastAPI stub (`api_server.py`) that returns hardcoded synthetic Brownian motion trajectories and static JSON stubs.
2. **Backend-Model Disconnection:** The backend (`api_server.py`) does not import or execute `models.model_manager`, `models.router`, `regime_detection`, or `risk_engine`. None of the true models run during API requests.
3. **MoE Routing Failure & Inverted Partitions:** The LoRA expert adapters (`bull`, `bear`, `crisis`) are **99.99% collinear** with each other (differing by only 4 basis points over 20-day horizons) due to 2–3 epoch underfitting and inverted training partitions (the calmest bull market was fed to `crisis_train.parquet`, while market crashes were fed to `bull_train.parquet`). The unrouted `General` adapter strictly dominates all specialized experts across every market regime, subgroup, and ticker.
4. **Econometric Variance Penalty:** Raw TimesFM achieves **56.15% 20-day directional accuracy** (statistically beating a random walk), but its un-shrunk point forecasts add variance without sufficient return-magnitude covariance ($r = -0.086$), causing it to lose to a naive zero-return baseline on MAE and RMSE. Shrinkage ($\alpha^* = 0.1$, tuned on validation data) reduces test MAE to 5.472% (vs 5.486% for zero return), but the difference is statistically indistinguishable from zero ($p = 0.61$).
5. **HMM Data Leakage:** The 6-state HMM was trained on `monthly_all`, which concatenated train, validation, and test splits (1995–2026), and `vix.rank(pct=True)` used the full-sample distribution. In addition, real-time inference in `models/router.py` calls `predict_proba()` on an isolated `(1, 7)` single-step feature vector, evaluating emission priors rather than sequence dynamics.
6. **Data Glitches in Test Split:** Premature API termination during ETL forward-filled constant prices for NVDA (100% flat zeros), AMD (256 trailing zeros), and CAT (131 trailing zeros) in `test.parquet`.
7. **Asset Universe Mismatch:** The frontend defaults to `SPY`, `QQQ`, and `BTC-USD`, whereas the processed daily dataset contains 13 individual equities (`AAPL`, `MSFT`, `AMZN`, `JPM`, `XOM`, etc.), with index data stored separately.

---

## 2. Actual Repository Structure

```
Industry-Project/
├── .gitignore
├── README.md
├── frontend/                                   # React 19 + TypeScript + Vite UI
│   ├── package.json                            # React 19.3.1, Vite 8.3.5, Lucide-React
│   ├── vite.config.ts                          # Vite build configuration
│   ├── index.html                              # Entry HTML template
│   └── src/
│       ├── main.tsx                            # React DOM entry point
│       ├── App.tsx                             # Master application shell & state coordinator
│       ├── index.css                           # Global design system & typography tokens
│       ├── api/
│       │   ├── client.ts                       # HTTP client with mock/live mode toggle
│       │   ├── mockData.ts                     # Deterministic client-side mock research generator
│       │   └── types.ts                        # API request/response DTO schemas
│       ├── types/
│       │   └── index.ts                        # Core domain types (Regimes, Risk, Forecasts)
│       └── components/
│           ├── layout/
│           │   ├── TopNavbar.tsx               # Workspace navigation & backend health indicator
│           │   └── SettingsModal.tsx           # Backend URL, latency, & data mode switcher
│           ├── research/
│           │   ├── ResearchWorkspace.tsx       # Primary forecasting canvas
│           │   ├── ForecastChart.tsx           # Custom SVG forecast & confidence band chart
│           │   ├── ForecastSummary.tsx         # Return, drift, and horizon metric cards
│           │   ├── ExperimentConfig.tsx        # Horizon, asset, and model selection panel
│           │   ├── TechnicalDetails.tsx        # Transformer context & attention breakdown
│           │   └── AssetInfoCard.tsx           # Asset metadata & data audit badge
│           ├── models/
│           │   └── ModelsWorkspace.tsx         # Multi-model comparison & adapter inspection
│           ├── regimes/
│           │   └── RegimesRiskWorkspace.tsx    # HMM regime timeline & risk analytics
│           └── assistant/
│               └── ResearchAssistantDrawer.tsx # LLM research copilot drawer
│
└── quant-risk-forecast/                        # Backend, ML models, & Quantitative Engine
    ├── .env                                    # Local environment configuration
    ├── .env.example                            # Template configuration
    ├── .gitignore                              # Git exclusion rules
    ├── requirements.txt                        # Python dependencies
    ├── api_server.py                           # FastAPI REST server (currently stubbed)
    ├── main.py                                 # CLI entry point
    ├── config/
    │   ├── settings.py                         # Pydantic application settings
    │   ├── database.py                         # SQLAlchemy engine & session manager
    │   └── logging_config.py                   # Centralized logging formatters
    ├── database/
    │   ├── schema.sql                          # PostgreSQL schema (OHLCV tables)
    │   └── init_db.py                          # Database DDL initialization script
    ├── etl/
    │   ├── pipeline.py                         # Master ETL pipeline orchestrator
    │   ├── _fetcher.py                         # YFinance historical data extraction
    │   ├── validate.py                         # Data cleaning & anomaly detection
    │   ├── transform.py                        # Type casting & schema standardization
    │   └── load_database.py                    # PostgreSQL UPSERT loader
    ├── feature_engineering/
    │   ├── pipeline.py                         # Feature engineering orchestrator
    │   ├── price_features.py                   # Log returns, simple returns, momentum
    │   ├── volatility_features.py              # Rolling Parkinson, Garman-Klass, Realized Vol
    │   ├── market_features.py                  # VIX, market breadth, index context
    │   └── window_generator.py                 # Sliding lookback & horizon window builder
    ├── regime_detection/
    │   ├── pipeline.py                         # HMM training & dataset generation pipeline
    │   ├── hmm_model.py                        # GaussianHMM wrapper (hmmlearn)
    │   ├── regime_features.py                  # 7 macro market features extractor
    │   ├── clustering.py                       # Model selection via AIC / BIC
    │   ├── cluster_mapping.py                  # State-to-expert mapping logic
    │   ├── cluster_analysis.py                 # Empirical state statistics calculator
    │   └── window_labeler.py                   # Window annotation & labeling
    ├── models/
    │   ├── config.py                           # TimesFM & adapter file paths
    │   ├── model_manager.py                    # Real TimesFM 2.5 PyTorch engine & PEFT loader
    │   ├── expert_loader.py                    # Unified ExpertLoader singleton interface
    │   ├── router.py                           # MoERouter linking HMM posteriors to adapters
    │   ├── cache.py                            # In-memory model caching
    │   ├── test_loader.py                      # Integration test for model loading
    │   └── regime/                             # Saved HMM model artifacts
    │       ├── regime_model.pkl                # Trained 6-state GaussianHMM
    │       ├── regime_scaler.joblib            # StandardScaler for 7 HMM features
    │       ├── regime_statistics.json          # Empirical cluster statistics
    │       └── cluster_mapping.json            # Inverted state-to-adapter mapping table
    ├── adapters/                               # Trained HuggingFace PEFT LoRA adapters
    │   ├── general/                            # General fine-tune adapter (adapter_model.safetensors)
    │   ├── bull/                               # Bull expert adapter
    │   ├── bear/                               # Bear expert adapter
    │   └── crisis/                             # Crisis expert adapter
    ├── training/
    │   ├── config.py                           # Dataloader & training parameters
    │   ├── dataset.py                          # PyTorch FinancialDataset
    │   ├── dataloader.py                       # Batch dataloader construction
    │   └── preprocessing.py                    # Feature scaling & normalization
    ├── risk_engine/                            # Modular quantitative risk framework
    │   ├── returns.py                          # Discrete/log returns & portfolio aggregation
    │   ├── volatility.py                       # Rolling vol, EWMA (RiskMetrics), GARCH(1,1)
    │   ├── var_calculator.py                   # Historical, Parametric Normal/t, FHS VaR & ES
    │   ├── backtest.py                         # Kupiec POF, Christoffersen, Basel traffic lights
    │   ├── forecast_interface.py               # RiskForecastInput decoupling layer
    │   ├── result.py                           # RiskEngineResult machine-readable schema
    │   └── example.py                          # Demonstration & verification script
    ├── tests/
    │   ├── smoke_test_inference.py             # End-to-end TimesFM inference smoke test
    │   └── risk_engine/                        # Risk engine unit test suite (48 tests)
    │       ├── test_returns.py                 # Simple/log/portfolio return tests
    │       ├── test_volatility.py              # Rolling vol, EWMA, GARCH tests
    │       ├── test_var_calculator.py          # VaR & ES calculation tests
    │       ├── test_backtest.py                # Kupiec, Christoffersen, Basel zone tests
    │       ├── test_forecast_interface.py      # Input validation & econometric guardrail tests
    │       └── test_result.py                  # Schema serialization & disclaimer tests
    └── evaluation/
        ├── research_validation.py              # Out-of-sample benchmarking suite (260 windows)
        ├── research_forecasts.csv              # Saved 20-step predictions across 8 methods
        ├── research_metrics.json               # Aggregated MAE, RMSE, directional metrics
        └── diagnostics/
            ├── AUDIT_FINDINGS.md               # Empirical variance penalty explanation
            ├── ADAPTER_SPECIALIZATION.md       # 99.99% collinearity diagnosis
            ├── IMPROVEMENT_PLAN.md             # Safe improvement proposals
            └── forecast_improvement/
                ├── FINAL_EVALUATION.md         # Validation-tuned shrinkage & bootstrap report
                ├── SHRINKAGE_VERIFICATION.md   # Mathematical verification of REPORT.md
                ├── SHRINKAGE_RESULTS.csv       # Shrinkage grid results
                └── SHRINKAGE_PLOT.png          # Visual error vs alpha curve
```

---

## 3. Component Inventory and Implementation Status

| Component | File Path | Status | Verification Evidence & Operational Role |
| :--- | :--- | :--- | :--- |
| **Frontend Shell & Nav** | [`frontend/src/App.tsx`](file:///C:/Users/om%20jadhav/Industry-Project/frontend/src/App.tsx), [`TopNavbar.tsx`](file:///C:/Users/om%20jadhav/Industry-Project/frontend/src/components/layout/TopNavbar.tsx) | **Implemented (Connected to Mock)** | Verified. Provides three-tab workspace navigation, asset selector, mode switch, and health polling. Defaults to mock. |
| **Frontend API Client** | [`frontend/src/api/client.ts`](file:///C:/Users/om%20jadhav/Industry-Project/frontend/src/api/client.ts) | **Partially Implemented** | Verified. Defines routes for health, capabilities, forecast, compare, regimes, risk, and chat. Switches to live HTTP if toggled. |
| **Frontend Forecast Chart** | [`frontend/src/components/research/ForecastChart.tsx`](file:///C:/Users/om%20jadhav/Industry-Project/frontend/src/components/research/ForecastChart.tsx) | **Implemented** | Verified. Custom SVG chart supporting 80%/95% confidence bands, historical price filtering, actual backtest points, and interactive crosshairs. |
| **Backend REST API** | [`quant-risk-forecast/api_server.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/api_server.py) | **Disconnected Stub** | Verified. FastAPI server runs, but endpoints return hardcoded mock numbers. Lacks `POST /api/forecast/compare`. Zero model imports. |
| **Foundation Model Engine** | [`quant-risk-forecast/models/model_manager.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/models/model_manager.py) | **Implemented (Isolated)** | Verified. Loads Google TimesFM 2.5 PyTorch 200M model and compiles `ForecastConfig(max_context=512, max_horizon=20)`. Not called by API. |
| **LoRA Adapters** | [`quant-risk-forecast/adapters/`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/adapters/) | **Implemented (Underfitted & Collinear)** | Verified. 4 adapters exist (`general`, `bull`, `bear`, `crisis`). Collinear (r=0.9999). Parameter distances 122%–178% but outputs differ by only 4 bps. |
| **MoE Router** | [`quant-risk-forecast/models/router.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/models/router.py) | **Implemented (Flawed Architecture)** | Verified. Loads HMM and scaler. Maps inverted states to adapters. Executes single-step `predict_proba()`. Not connected to API. |
| **HMM Regime Engine** | [`quant-risk-forecast/regime_detection/hmm_model.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/regime_detection/hmm_model.py) | **Implemented (Data Leakage)** | Verified. 6-state Gaussian HMM trained on combined train+val+test monthly data. Disconnected from API. |
| **Risk Engine — Returns** | [`quant-risk-forecast/risk_engine/returns.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/risk_engine/returns.py) | **Implemented & Tested** | Verified. Discrete simple returns, log returns, compounding, portfolio aggregation in simple space, loss convention ($L=-R$). |
| **Risk Engine — Volatility**| [`quant-risk-forecast/risk_engine/volatility.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/risk_engine/volatility.py) | **Implemented & Tested** | Verified. Rolling sample volatility (ddof=1), lag=1 lookahead prevention, EWMA ($\lambda=0.94$), GARCH(1,1) with QMLE optimization. |
| **Risk Engine — VaR/ES** | [`quant-risk-forecast/risk_engine/var_calculator.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/risk_engine/var_calculator.py) | **Implemented & Tested** | Verified. Historical simulation, Parametric Normal, Parametric Student-t, Filtered Historical Simulation (FHS). Sample-size warnings. |
| **Risk Engine — Backtest** | [`quant-risk-forecast/risk_engine/backtest.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/risk_engine/backtest.py) | **Implemented & Tested** | Verified. Kupiec POF test, Christoffersen independence test, conditional coverage test, Basel traffic lights (Green/Yellow/Red). |
| **Risk Engine — Interface**| [`quant-risk-forecast/risk_engine/forecast_interface.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/risk_engine/forecast_interface.py)| **Implemented & Tested** | Verified. Enforces decoupling between point mean forecasts and innovation distributions. Flags in-sample residuals. |
| **Risk Engine — Schema** | [`quant-risk-forecast/risk_engine/result.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/risk_engine/result.py) | **Implemented & Tested** | Verified. Canonical `RiskEngineResult` with ISO 8601 UTC timestamps, provenance, disclaimers, and warnings. |
| **Database & ETL** | [`quant-risk-forecast/database/schema.sql`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/database/schema.sql), [`etl/pipeline.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/etl/pipeline.py) | **Implemented (Inactive)** | Verified. PostgreSQL DDL and YFinance ETL exist, but server is disconnected from real-time database queries. |
| **Evaluation Suite** | [`quant-risk-forecast/evaluation/research_validation.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/evaluation/research_validation.py) | **Fully Validated** | Verified. Evaluates 260 out-of-sample windows across 8 models/baselines. 100% reproducible. |

---

## 4. Current Execution-Flow Diagram

### The Intended Production Design
```mermaid
flowchart TD
    User(["User selects Asset, Horizon, Model"]) --> UI["React Frontend (Research Workspace)"]
    UI -->|"POST /api/forecast"| API["FastAPI Backend (api_server.py)"]
    API --> DB[("PostgreSQL / Parquet Data")]
    DB -->|"120-Day Lookback Returns"| TFM["TimesFM 2.5 Base Engine"]
    DB -->|"Market Features"| HMM["Independent HMM Engine"]
    HMM -->|"Regime Posteriors & Timeline"| API
    TFM -->|"20-Day Point Forecast (μ_t)"| RE["Risk Engine"]
    DB -->|"Historical Returns & Residuals"| RE
    RE -->|"VaR, ES, Volatility, Basel Backtest"| API
    API -->|"Structured JSON Response"| UI
    UI --> Visual["SVG Forecast Chart, Risk Cards & Regime Badges"]
```

### The ACTUAL Existing Code Path (Current Reality)
```mermaid
flowchart TD
    subgraph Frontend["Frontend Execution"]
        User(["User Interaction"]) --> AppState["App.tsx State"]
        AppState --> ModeCheck{"apiClient.mode == 'mock'?"}
        ModeCheck -->|Default: YES| MockGen["mockData.ts: generateForecastResult()<br/>(Client-Side Deterministic Math.sin/random)"]
        MockGen --> LocalState["Local Component State"]
        LocalState --> UIChart["ForecastChart.tsx & RegimesRiskWorkspace.tsx"]
    end

    subgraph BrokenBridge["Disconnected API Layer"]
        ModeCheck -->|If User Selects 'live'| LiveFetch["fetch('http://localhost:8000/api/forecast')"]
        LiveFetch --> FastAPIServer["api_server.py: run_forecast()"]
        FastAPIServer --> StubMath["STUB CODE:<br/>last_price = 521.28 if SPY else 444.01<br/>curr *= (1 + 0.0004)<br/>std = last_price * 0.011 * sqrt(step)"]
        StubMath --> StubJSON["Hardcoded Stub JSON Response"]
        StubJSON -.->|Returned to Frontend| LiveFetch
    end

    subgraph DisconnectedBackEnd["Completely Disconnected Backend Subsystems"]
        ModelMgr["models/model_manager.py<br/>(TimesFM 2.5 + LoRA)"]
        RouterMod["models/router.py<br/>(MoE Router)"]
        HMMMod["regime_detection/<br/>(6-State Gaussian HMM)"]
        RiskEng["risk_engine/<br/>(VaR, ES, GARCH, Backtest)"]
        ParquetData["processed_data/daily/<br/>(train/val/test.parquet)"]
    end

    FastAPIServer -.-x|NO IMPORT / NO CALL| ModelMgr
    FastAPIServer -.-x|NO IMPORT / NO CALL| RouterMod
    FastAPIServer -.-x|NO IMPORT / NO CALL| HMMMod
    FastAPIServer -.-x|NO IMPORT / NO CALL| RiskEng
    FastAPIServer -.-x|NO IMPORT / NO CALL| ParquetData
```

**Key Finding:** The true forecasting model, the HMM regime detector, and the Risk Engine currently operate as completely isolated python scripts. None of them are wired into `api_server.py`.

---

## 5. Forecasting Model Audit

### 5.1 Architecture & Weights
- **Base Model:** Google TimesFM 2.5 PyTorch foundation model (`google/timesfm-2.5-200m-pytorch`), 231.3 million parameters, 20 transformer layers, model dimension $d_{\text{model}} = 1280$.
- **Adapters:** 4 HuggingFace PEFT LoRA adapters stored in `adapters/` (`general`, `bull`, `bear`, `crisis`). All target `qkv_proj` with rank $r=8$ or $r=16$, $\alpha=16$ or $\alpha=32$.
- **In-Memory Switching:** `models/model_manager.py` attaches all 4 adapters to a single TimesFM instance and switches between them using `tfm.model.set_adapter(name)` in $< 1\text{ ms}$.

### 5.2 LoRA Adapter Collinearity & Underfitting
- **Parameter Distance:** Relative Frobenius norm distance between adapter weight matrices is $122.39\%$ to $178.15\%$, confirming the adapters contain physically distinct fine-tuned weights.
- **Prediction Collinearity:** Despite parameter separation, all expert adapters produce **99.99% collinear forecasts** (Pearson $r \ge 0.9998$).
- **Root Cause:**
  1. *Under-fitting:* Trained for only 2–3 epochs on Google Colab with training loss reductions under $1.5\%$. At rank $r=8$, the adapters barely perturbed the base model's zero-shot representations.
  2. *Inverted Partitions:* State 2 (historical calm bull market, volatility $13.4\%$) was assigned to `crisis_train.parquet`, while State 5 (crash/panic, volatility $66.5\%$, drawdown $-38.6\%$) was assigned to `bull_train.parquet`.
  3. *General Adapter Dominance:* The `General` adapter was trained across all market conditions and learned a balanced return prior, strictly dominating all expert adapters across every single market subgroup, regime, volatility tier, and ticker.

### 5.3 Point Forecasts vs Econometric Variance Penalty
- **Forecast Units:** Input context is 120 days of simple daily decimal returns $r_t = \frac{P_t - P_{t-1}}{P_{t-1}}$. Forecast output is a 20-step trajectory of daily decimal returns $\hat{r}_{1:20}$, compounded via $R_{\text{cum}} = \prod_{i=1}^{20} (1 + \hat{r}_i) - 1$.
- **Directional Accuracy Signal:** Across 260 out-of-sample test windows (`2024-01-02` to `2026-03-02`), TimesFM achieves **56.15% 20-day directional accuracy** (95% Wilson Score CI: $[50.08\%, 62.05\%]$). It statistically outperforms a random walk (50.0%) and historical mean extrapolation (53.08%).
- **The Baseline Paradox:**
  - Raw General Adapter 20-day MAE: **6.340%**, RMSE: **8.148%**
  - Zero-Return Baseline ($r=0.0$) MAE: **5.486%**, RMSE: **6.941%**
  - Mathematical reason: Mean Squared Error decomposes into:
    $$\text{MSE}(\hat{y}, y) = \text{Var}(y) + \text{Var}(\hat{y}) - 2\text{Cov}(\hat{y}, y) + \text{Bias}^2$$
    In financial returns, noise dominates magnitude covariance ($\text{Cov}(\hat{y}, y) = -0.000232$). Predicting non-constant trajectories adds forecast variance ($\text{Var}(\hat{y}) = 0.001572$), directly inflating MAE and RMSE above the zero-return baseline.
- **Shrinkage Verification:**
  - In `REPORT.md`, $\alpha = 0.2$ was selected directly on the test set (test-set snooping).
  - In `FINAL_EVALUATION.md`, parameter tuning was re-run strictly on **385 validation windows** (`2021-01-01` to `2023-12-01`), identifying the validation-optimal parameter as **$\alpha^* = 0.1$**.
  - When locked at $\alpha^* = 0.1$ and evaluated on the test set, MAE is **5.472%** (vs 5.486% for zero return). While numerically lower by $-1.40\text{ bps}$, paired statistical tests ($t = -0.507, p = 0.613$; Wilcoxon $p = 0.284$) confirm it is **statistically indistinguishable from zero return**.
  - Under calendar-time block bootstrapping (accounting for moving average overlap and cross-ticker clustering), the 95% CI for directional accuracy expands to $[48.68\%, 62.60\%]$.

### 5.4 Recommendation on Model Direction
**Simplify production inference to base TimesFM 2.5 (or the single unrouted General adapter).** Eliminate the MoE router completely from the execution path. Multi-expert routing adds computational overhead, adds 8 bps of prediction error, and depends on collinear adapters trained on inverted partitions.

---

## 6. HMM Regime Detection Audit

### 6.1 Mathematical Formulation & Features
- **Algorithm:** 6-state Gaussian Hidden Markov Model (`regime_model.pkl`) fitted using `hmmlearn.GaussianHMM(n_components=6, covariance_type="full")`.
- **Feature Set (7 macro descriptors):**
  1. `avg_return`: Mean daily return in monthly window.
  2. `rolling_volatility`: Annualized return standard deviation.
  3. `max_drawdown`: Peak-to-trough decline.
  4. `vix_percentile`: Percentile rank of VIX.
  5. `trend_strength`: Return / volatility ratio.
  6. `market_breadth`: Fraction of tickers with positive return.
  7. `cross_asset_corr`: Pairwise correlation proxy.

### 6.2 Data Leakage in HMM Training
- In `regime_detection/pipeline.py` (lines 86–89), the training script concatenates `train`, `validation`, AND `test` monthly splits into `monthly_all` (covering 1995 to 2026).
- In `regime_features.py` (line 84), `vix_percentile` is computed via `vix.rank(pct=True)` across the entire 30-year concatenated dataset, leaking future volatility distribution into historical regime labeling.
- The `StandardScaler` (`regime_scaler.joblib`) was also fitted on this combined 30-year dataset.

### 6.3 Sequence vs Single-Point Inference Flaw
- In `models/router.py` (lines 176–189):
  ```python
  scaled_features = self.scaler.transform(raw_features) # Shape (1, 7)
  posteriors_array = self.hmm.predict_proba(scaled_features)[0]
  ```
- Because `raw_features` is passed as a single isolated observation of shape `(1, 7)`, `hmmlearn` evaluates only the initial state prior $\pi$ times the Gaussian emission density $p(x_t \mid S_t = s)$. **It does not execute temporal forward-backward filtering over the 120-day historical sequence.** The transition matrix $A_{ij}$ is never applied across time during real-time inference.

### 6.4 Independence of HMM from Adapter Routing
- The HMM model outputs 6 latent states with clear empirical characteristics:
  - State 2: Low-volatility calm drift ($\sigma = 13.4\%$, DD = $-7.9\%$)
  - State 1: Steady bull market ($\sigma = 18.0\%$, DD = $-9.8\%$)
  - State 3: Baseline drift ($\sigma = 22.8\%$, DD = $-13.1\%$)
  - State 0: Volatile correction ($\sigma = 28.3\%$, DD = $-17.6\%$)
  - State 4: High-beta expansion ($\sigma = 40.5\%$, DD = $-24.2\%$)
  - State 5: Acute crisis/crash ($\sigma = 66.5\%$, DD = $-38.6\%$)
- **Verdict:** Decoupling HMM regime detection from LoRA adapter routing is completely feasible and highly recommended. The HMM can provide regime probabilities, transition matrices, and historical timelines for the dashboard as an independent descriptive analytics engine, without feeding flawed routing decisions into the forecasting model.

---

## 7. Risk Engine Audit

### 7.1 Architecture & Implementation Scope
The `risk_engine/` directory represents a clean, modular, self-contained financial risk library comprising 6 production modules and 48 unit tests:

1. **[`risk_engine/returns.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/risk_engine/returns.py):**
   - Implements discrete simple returns $R_t = \frac{P_t - P_{t-1}}{P_{t-1}}$ and log returns $r_t = \ln(1 + R_t)$.
   - Enforces geometric compounding for multi-period returns: $R_{0,T} = \prod (1 + R_t) - 1$.
   - Strictly enforces portfolio aggregation in simple-return space (accounting for the non-additivity of log returns across assets).
   - Adopts the standard risk management loss convention: $L_t = -R_{p,t}$ (positive values represent losses).
   - All internal calculations use decimal units.

2. **[`risk_engine/volatility.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/risk_engine/volatility.py):**
   - Rolling sample volatility with unbiased degrees of freedom (`ddof=1`) and annualization factor ($A=252$).
   - Explicit `lag=1` option to eliminate look-ahead bias in predictive risk modeling.
   - Exponentially Weighted Moving Average (EWMA / RiskMetrics) with recursive variance updates ($\lambda = 0.94$).
   - GARCH(1,1) specification via SciPy QMLE optimization with stationarity constraints ($\omega > 0, \alpha \ge 0, \beta \ge 0, \alpha + \beta < 1$) and analytic $h$-step variance forecasting.

3. **[`risk_engine/var_calculator.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/risk_engine/var_calculator.py):**
   - Historical Simulation Value-at-Risk ($\text{VaR}_\alpha$) and Expected Shortfall ($\text{ES}_\alpha$).
   - Parametric Gaussian VaR/ES.
   - Parametric Student-t VaR/ES using maximum-likelihood fitted degrees of freedom ($\nu$).
   - Filtered Historical Simulation (FHS) scaling empirical standardized residuals by forward conditional volatility.
   - Automatic small-sample warnings when tail observations $N \times (1 - \alpha) < 5$.
   - Multi-asset diversification benefit calculation: $\Delta_{\text{div}} = \sum w_i \text{VaR}_i - \text{VaR}_p \ge 0$.

4. **[`risk_engine/backtest.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/risk_engine/backtest.py):**
   - Kupiec (1995) Proportion of Failures (POF) unconditional coverage likelihood ratio test ($LR_{\text{uc}} \sim \chi^2(1)$).
   - Christoffersen (1998) independence test ($LR_{\text{ind}} \sim \chi^2(1)$) testing for exception clustering.
   - Christoffersen conditional coverage joint test ($LR_{\text{cc}} \sim \chi^2(2)$).
   - Basel Committee Traffic Light classification (Green, Yellow, Red) based on exact binomial cumulative probabilities.
   - Flags overlapping return horizons ($H > 1$) for violating test independence.

5. **[`risk_engine/forecast_interface.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/risk_engine/forecast_interface.py):**
   - Establishes `RiskForecastInput` container.
   - **Econometric Guardrail:** Explicitly enforces that a TimesFM point forecast $\hat{\mu}_{t+h}$ is merely a conditional mean and CANNOT alone produce a valid tail risk distribution. Requires explicit residual distributions or volatility forecasts. Flags in-sample residuals.

6. **[`risk_engine/result.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/risk_engine/result.py):**
   - Canonical `RiskEngineResult` container providing ISO 8601 UTC timestamps, method names, metric dictionaries, provenance metadata, disclaimers, and warnings. Supports JSON serialization.

### 7.2 Test Coverage and Validation
- Running `pytest tests/risk_engine` with `PYTHONPATH=.` executes **48 tests across 6 files**.
- **Result:** **48 passed in 5.29 seconds (100% pass rate)**.
- Tests validate: return mathematical inverses, portfolio weight normalization, EWMA recursive convergence, GARCH parameter bounds, VaR quantile ordering ($\text{ES}_{0.99} > \text{VaR}_{0.99} > \text{VaR}_{0.95}$), Kupiec test rejection of under-reported risk, Christoffersen clustering rejection, and JSON serialization.

### 7.3 Integration with TimesFM
- The Risk Engine is currently **100% independent of TimesFM**. It can compute historical realized risk, rolling volatility, drawdowns, VaR, and ES directly from any historical price or return series.
- To integrate with TimesFM responsibly, the backend must use `forecast_interface.py`:
  1. TimesFM provides the forward conditional drift vector $\hat{\mu}_{1:20}$.
  2. GARCH(1,1) or EWMA provides the forward volatility path $\hat{\sigma}_{1:20}$.
  3. Filtered Historical Simulation draws from historical standardized residuals to generate 10,000 forward paths: $r_{t+h}^{(s)} = \hat{\mu}_{t+h} + \hat{\sigma}_{t+h} \cdot z^{*(s)}$.
  4. Cumulative return distributions generate forward VaR and ES.

---

## 8. Frontend and Dashboard Audit

### 8.1 UI Inventory and Architecture
- **Framework:** React 19.3.1 with TypeScript and Vite 8.3.5.
- **Styling:** CSS variables defined in `index.css` following an institutional dark theme (`#06110c` background, `#26362e` borders, `#66b895` sage positive, `#a31c1b` crimson risk).
- **Icons:** `lucide-react` 1.62.0.
- **Charts:** Custom pure SVG vector graphics implemented directly in React components (no Heavy charting dependencies like Recharts or Chart.js).

### 8.2 Proposed Product Feature Matrix

| Dashboard Section | Proposed Feature | Implementation Status | Detailed Verification Finding |
| :--- | :--- | :--- | :--- |
| **A. Market Overview** | Selected asset & latest observation | **Implemented (Mock-Connected)** | Available in `AssetInfoCard.tsx` and `TopNavbar.tsx`. Pulls from `SUPPORTED_ASSETS` in `mockData.ts`. |
| | Current estimated market regime | **Implemented (Mock-Connected)** | Badge in header and summary displays "Bull", "Bear", or "Crisis". Driven by mock data. |
| | Regime posterior probabilities | **Implemented (Mock-Connected)** | Displays Bull/Bear/Crisis probability bars in `RegimesRiskWorkspace.tsx`. Driven by mock data. |
| | Forecast horizon & summary | **Implemented (Mock-Connected)** | Selectable horizon (7 to 90 days), projected endpoint, and percentage drift in `ForecastSummary.tsx`. |
| **B. Forecast Analytics** | Historical & forecast visualization | **Implemented (Connected to Mock)** | `ForecastChart.tsx` renders interactive SVG time series with 80% and 95% confidence intervals and time toggles. |
| | Actual vs predicted comparison | **Implemented (Connected to Mock)** | Supported in `ForecastChart.tsx` when user selects an end date in the past (`actualPoints`). |
| | Forecast error & baseline metrics | **Partially Implemented** | `TechnicalDetails.tsx` displays theoretical context length and architecture, but does not display live MAE/RMSE baseline comparison tables. |
| **C. Risk Analytics** | Volatility estimates (20d, 60d, 252d)| **Implemented (Connected to Mock)** | `RegimesRiskWorkspace.tsx` displays realized vol cards and rolling volatility SVG chart. |
| | VaR at 95% and 99% confidence | **Implemented (Connected to Mock)** | Displayed as percentage loss cards in `RegimesRiskWorkspace.tsx`. |
| | Expected Shortfall (CVaR) at 95% & 99%| **Implemented (Connected to Mock)** | Displayed adjacent to VaR in `RegimesRiskWorkspace.tsx`. |
| | Risk horizon and methodology tags | **Partially Implemented** | Methodology notes are present in disclaimer text, but no interactive toggle between Historical vs Forecast-conditioned FHS risk. |
| | Backtest exception counts & tests | **Not Implemented in UI** | UI displays realized drawdowns and VaR levels, but does not render Kupiec POF p-values, Christoffersen clustering tests, or Basel Green/Yellow/Red badges. |
| **D. Data Quality** | Last observation timestamp | **Implemented (Connected to Mock)** | Displayed on `AssetInfoCard.tsx` and top bar. |
| | Freshness & missing data warnings | **Implemented (Connected to Mock)** | Data audit badge shows `VERIFIED` with missing bar counts in `AssetInfoCard.tsx`. |
| | Model & risk calculation errors | **Implemented** | Error alert banners exist across all workspaces with retry triggers. |
| | Estimated vs realized distinction | **Implemented** | The UI maintains distinct colors and tooltips for historical closes, forecasted means, and realized actuals. |

---

## 9. API Endpoint Inventory and Integration Contracts

### 9.1 Existing Endpoints in `api_server.py` vs Frontend Client

| Endpoint Path | HTTP Method | Expected Request Payload | Response Schema | Backend Status | Frontend Consumer |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `/api/health` | `GET` | None | `{ status, version, backend, databaseConnected, timesfmModelLoaded, availableAdapters, serverTime }` | **Stubbed** (Hardcoded JSON) | `TopNavbar.tsx`, `SettingsModal.tsx` |
| `/api/forecast/capabilities` | `GET` | None | `{ models: ModelCapability[], supportedAssets: AssetMetadata[], defaultAsset, maxHorizonDays, environment }` | **Stubbed** (Hardcoded 6 models & 2 assets) | `App.tsx` (populates asset/model selectors) |
| `/api/forecast` | `POST` | `{ asset, historicalStart, historicalEnd, horizonDays, modelId, includeConfidenceIntervals, includeBacktestGroundTruth }` | `{ success: bool, data?: ForecastResult, error?: str }` | **Stubbed** (Synthetic drift math: `curr *= 1 + 0.0004`) | `ResearchWorkspace.tsx`, `ForecastChart.tsx` |
| `/api/forecast/compare` | `POST` | `{ asset, historicalStart, historicalEnd, horizonDays, modelIds: string[] }` | `{ success: bool, data?: MultiModelComparisonResult, error?: str }` | **MISSING (404 Not Found)** | `ModelsWorkspace.tsx` |
| `/api/analysis/regimes` | `GET` | `?asset={symbol}` | `{ success: bool, data?: RegimeAnalysis, error?: str }` | **Stubbed** (Static SPY HMM numbers) | `RegimesRiskWorkspace.tsx` |
| `/api/analysis/risk` | `GET` | `?asset={symbol}` | `{ success: bool, data?: RiskAnalysis, error?: str }` | **Stubbed** (Returns empty `volatilitySeries: []` and `drawdownSeries: []`) | `RegimesRiskWorkspace.tsx` |
| `/api/assistant/chat` | `POST` | `{ message, context: { asset, modelId, horizonDays, currentRegime, lastPrice }, conversationHistory }` | `{ success: bool, reply: str, suggestions: str[], isSimulated: bool }` | **Stubbed** (Echoes input query) | `ResearchAssistantDrawer.tsx` |

### 9.2 Contract Mismatches & Deficiencies
1. **Missing Route:** `POST /api/forecast/compare` is called by `frontend/src/api/client.ts` line 201, but is completely omitted from `api_server.py`. Switching to live mode in `ModelsWorkspace` will cause HTTP 404 errors.
2. **Empty Risk Series:** `api_server.py` returns `"volatilitySeries": []` and `"drawdownSeries": []` in `/api/analysis/risk`. In live mode, this causes the volatility and drawdown charts in `RegimesRiskWorkspace.tsx` to render blank.
3. **Asset Universe Discrepancy:** `api_server.py` hardcodes `SPY` and `QQQ`. When a user selects any other ticker (e.g. `AAPL`, `MSFT`), the backend falls back to `QQQ` prices or fails. Meanwhile, the actual parquet data contains 13 equities.
4. **Data Format Incompatibility:** The frontend expects absolute price trajectories (`mean: 524.12`), whereas TimesFM natively predicts daily return percentages ($\hat{r}_t = +0.0012$). The backend must compound returns onto the last observed close price.

### 9.3 Recommended Minimum API Contract for Dashboard
To achieve full functionality, the backend must expose:
1. `GET /api/health`: Real check of TimesFM model weight presence and parquet data files.
2. `GET /api/forecast/capabilities`: Dynamic listing of the 13 available large-cap equities from `processed_data/daily/` and the supported models (TimesFM Base, General Adapter, Zero Baseline).
3. `POST /api/forecast`: Loads 120 historical days from parquet, generates TimesFM drift, compounds forward prices, and computes Monte Carlo or residual-based confidence intervals.
4. `POST /api/forecast/compare`: Runs multi-model comparison across base model, general adapter, and baselines.
5. `GET /api/analysis/regimes`: Runs independent HMM feature extraction and posteriors, generating timeline spans and transition matrix for the selected asset.
6. `GET /api/analysis/risk`: Calls `risk_engine` modules (`volatility.py`, `var_calculator.py`, `backtest.py`) on historical asset returns, returning 20d/60d rolling volatility series, drawdown series, VaR (95/99), ES (95/99), and Basel traffic light classification.

---

## 10. Testing and Validation Findings

### 10.1 Existing Tests and Results
- **Risk Engine Test Suite (`tests/risk_engine/`):**
  - Command: `$env:PYTHONPATH="."; pytest tests/risk_engine`
  - Status: **48 passed in 5.29 seconds**.
  - Validates all mathematical formulas, bounds, exceptions, and serialization.
- **Inference Smoke Test (`tests/smoke_test_inference.py`):**
  - Validates loading of TimesFM 2.5, attachment of 4 LoRA adapters, HMM posterior generation, and 20-step output generation on held-out `AAPL` data.
  - Verifies that legacy mock class `MockTimesFMExpert` is eliminated.
- **Model Integration Test (`models/test_loader.py`):**
  - Verifies in-memory caching and adapter switching.

### 10.2 Missing Tests
- **No API Endpoint Unit Tests:** Zero tests exist for `api_server.py` (no `TestClient` tests verifying HTTP status codes, payload validation, or CORS).
- **No End-to-End Integration Tests:** No automated test exercises the pipeline from HTTP request $\to$ parquet load $\to$ TimesFM inference $\to$ risk engine $\to$ HTTP response.
- **No Frontend Test Suite:** The frontend contains `oxlint` for linting, but zero Vitest or Jest component tests.

### 10.3 Deployment Configuration & Large Files
- **Large Files Requiring Git Handling:**
  - `dataset_package.zip`: **41.3 MB** (stored in Git root; should be tracked via Git LFS or excluded).
  - `processed_data/daily/train.parquet`: **22.1 MB**.
  - `models/regime/regime_model.pkl`: **1.8 MB**.
  - Adapter weights: `adapters/*/adapter_model.safetensors` (~1.5 MB each).
  - The repository's `.gitignore` properly excludes `*.safetensors`, `.env`, and virtual environments.

---

## 11. Critical Bugs, Risks, and Uncertainties

1. **[CRITICAL BUG] Backend API is a Pure Mock Stub:**
   - *Evidence:* [`api_server.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/api_server.py) lines 185–289.
   - *Impact:* The application cannot function as a real analytical system until `api_server.py` imports and executes the actual underlying modules.
2. **[CRITICAL BUG] Missing Endpoint `POST /api/forecast/compare`:**
   - *Evidence:* [`frontend/src/api/client.ts`](file:///C:/Users/om%20jadhav/Industry-Project/frontend/src/api/client.ts) line 201 calls this route; [`api_server.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/api_server.py) has no matching route handler.
   - *Impact:* The Models Comparison tab crashes or throws live errors when live mode is activated.
3. **[METHODOLOGICAL FLAW] Inverted HMM Partitions & Collinear Adapters:**
   - *Evidence:* [`models/regime/cluster_mapping.json`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/models/regime/cluster_mapping.json) maps State 2 (vol 13.4%) to "crisis" and State 5 (crash, vol 66.5%) to "bull". Adapters have $r = 0.9999$ correlation.
   - *Impact:* Mixture-of-Experts routing is statistically invalid and adds negative value.
4. **[DATA INTEGRITY BUG] Frozen Tails in `test.parquet`:**
   - *Evidence:* NVDA (100% zero returns), AMD (256 trailing zero returns), and CAT (131 trailing zero returns) in [`processed_data/daily/test.parquet`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/processed_data/daily/test.parquet).
   - *Impact:* Requesting forecasts for NVDA, AMD, or CAT without filtering corrupts the lookback window.
5. **[STATISTICAL LIMITATION] Shrinkage Does Not Beat Zero Return:**
   - *Evidence:* Locked validation-tuned shrinkage ($\alpha^* = 0.1$) achieves 5.472% MAE vs 5.486% for zero return ($p = 0.61$).
   - *Impact:* Shrinkage cannot be advertised as an active trading edge; it is an econometric variance dampener.
6. **[DEPENDENCY & RUNTIME MISMATCH] Missing Packages in `requirements.txt`:**
   - *Evidence:* `fastapi`, `uvicorn`, `scipy`, and `timesfm` are imported in code but omitted from [`requirements.txt`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/requirements.txt).
   - *Impact:* Fresh environment installations will fail immediately upon running `api_server.py`.
7. **[NETWORK SECURITY] Port 6000 Restricted in Browsers:**
   - *Evidence:* Running the Vite frontend on port 6000 triggers `ERR_UNSAFE_PORT` in Chromium and Firefox due to X11 port blocking.
   - *Impact:* The frontend should be served on standard Vite port 5173 or 3000.

---

## 12. Prioritized Implementation Roadmap

### P0: Data Correctness, Environment, and Security Safeguards
- **P0.1: Fix `requirements.txt`:** Add `fastapi>=0.110.0`, `uvicorn>=0.28.0`, `scipy>=1.11.0`, and `timesfm` to prevent deployment failure.
- **P0.2: Standardize Frontend Port:** Change the Vite development server port from `6000` to `5173` or `3000` in `vite.config.ts` to prevent browser `ERR_UNSAFE_PORT` blocking.
- **P0.3: Safeguard Ticker Ingestion:** Add an explicit data-integrity validator in the data loading service that automatically checks for frozen tails ($\ge 3$ consecutive flat zeroes) before feeding lookbacks into TimesFM or the Risk Engine.

### P1: Simplify Production Inference Architecture
- **P1.1: Eliminate MoE Adapter Routing:** Decommission the `MoERouter` from the active inference path.
- **P1.2: Standardize on TimesFM Base / General Adapter:** Route all production forecast requests through base TimesFM 2.5 (or the single unrouted General adapter).
- **P1.3: Apply Locked Shrinkage ($\alpha^* = 0.1$):** Provide the option to scale conditional drift by the validation-tuned shrinkage factor while maintaining directional momentum.

### P2: Validate HMM Regime Detection and Risk Engine Independently
- **P2.1: Establish Standalone HMM Service:** Expose HMM regime posteriors, transition matrices, and historical regime timelines strictly as descriptive market analytics, decoupled from forecasting model dispatch.
- **P2.2: Establish Standalone Risk Engine Service:** Connect `risk_engine/volatility.py` and `risk_engine/var_calculator.py` to calculate realized rolling volatility (20d, 60d), max drawdowns, historical VaR (95%, 99%), and Expected Shortfall directly from historical price series.
- **P2.3: Wire Regulatory Backtesting:** Expose Kupiec POF test and Basel Traffic Light status (Green/Yellow/Red) in the risk service output.

### P3: Define API Contracts and Wire FastAPI Backend
- **P3.1: Replace Mock Stubs in `api_server.py`:** Implement true route handlers in `api_server.py` that query the local parquet data (`processed_data/daily/`).
- **P3.2: Implement `POST /api/forecast` Handler:** Connect the endpoint to `ModelManager.forecast()`, compounding the 20-step daily returns onto the latest close price and calculating confidence intervals.
- **P3.3: Implement Missing `POST /api/forecast/compare` Handler:** Provide the multi-model comparison route comparing TimesFM Base, General Adapter, and Zero Baseline.
- **P3.4: Implement `GET /api/analysis/risk` Handler:** Connect the endpoint to `risk_engine/` to return complete `volatilitySeries`, `drawdownSeries`, VaR, and ES.
- **P3.5: Align Asset Metadata:** Expose the 13 verified equities in `GET /api/forecast/capabilities` and add ETF index series (`SPY`, `QQQ`) from `^GSPC`/`^NDX`.

### P4: Connect Live Backend to Frontend Workspaces
- **P4.1: Switch Frontend Default Mode to Live:** Verify that toggling from `'mock'` to `'live'` in `SettingsModal.tsx` connects seamlessly to `http://localhost:8000`.
- **P4.2: Render Real Risk Series in UI:** Populate the SVG charts in `RegimesRiskWorkspace.tsx` using the live time series returned by `risk_engine/`.
- **P4.3: Render Basel Traffic Light Badges:** Add a regulatory compliance badge (Green/Yellow/Red) to the Risk tab using `risk_engine/backtest.py`.

### P5: End-to-End & Chronological Out-of-Sample Validation
- **P5.1: Automated Integration Test:** Create `tests/test_api_integration.py` using `fastapi.testclient.TestClient` to verify that requests to all 6 endpoints return valid status 200 responses with non-empty numeric arrays.
- **P5.2: Verification of Horizon Compounding:** Verify that frontend price projections match exact geometric compounding without scaling bugs.

### P6: Deployment and Research Documentation
- **P6.1: Containerize Application:** Create a clean `Dockerfile` and `docker-compose.yml` for unified local hosting of the React frontend and FastAPI backend.
- **P6.2: Final Master Documentation:** Consolidate research findings and user operational guides.

---

## 13. Three Highest-Priority Next Actions

1. **Action 1 (P0): Update Dependencies & Fix Port Conflict**
   Add `fastapi`, `uvicorn`, `scipy`, and `timesfm` to `requirements.txt`, and configure Vite to run on port `5173` instead of the blocked port `6000`.
2. **Action 2 (P3): Implement Real Backend Handlers in `api_server.py`**
   Replace the hardcoded mock stubs in `api_server.py` with real calls to `processed_data/daily/`, `models.model_manager.ModelManager`, and `risk_engine` (including adding the missing `POST /api/forecast/compare` endpoint).
3. **Action 3 (P1/P2): Simplify Inference to Base TimesFM / General Adapter & Decouple HMM**
   Bypass the flawed MoE router during production inference, standardizing on the base foundation model / General adapter, while serving HMM regimes and Risk Engine analytics as independent, robust analytical pipelines.
