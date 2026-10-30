# QUANT RISK FORECAST — Complete Technical Documentation

> **Document purpose.** This is the definitive, evidence-backed knowledge document for the completed `quant-risk-forecast` project. Everything below reflects the **current implementation** inspected from the actual source code, configuration, model artifacts, tests and evaluation outputs — not earlier project plans. Claims are cited to repository paths; numbers are cited to the file that contains them.
>
> Repository: `Industry-Project/quant-risk-forecast` (monorepo root `Industry-Project` also contains `frontend/`, `.github/`, `scripts/`).
> Documentation generated: 2026-10-30.

---

# PART 1 — PROJECT OVERVIEW

## 1.1 Abstract

**Quant Risk Forecast** is an end-to-end financial analytics platform that forecasts asset prices, detects latent market regimes, and quantifies downside risk for user-defined portfolios — all served through a FastAPI backend and a React "editorial" dashboard. It is a **full-stack, research-grade system**: a PostgreSQL/Parquet market-data layer, a 200M-parameter TimesFM foundation model for time-series forecasting (with deterministic baselines and shrinkage variants), a leakage-free 4-state Gaussian Hidden Markov Model for regime detection, a self-built Risk Engine (VaR, Expected Shortfall, GARCH(1,1), Kupiec/Christoffersen backtesting, Basel traffic light), portfolio CRUD with valuation and portfolio-level risk, composed reports, and an honest "fail-truthful" design in which **nothing is simulated silently** — if a capability is unavailable, the API says so explicitly.

## 1.2 Project title

**Quant Risk Forecast** — Time-Series Forecasting, Regime Detection and Risk Analytics for Financial Markets.

## 1.3 Problem statement

Investors and analysts face three linked problems:

1. **Forecasting.** Tomorrow's prices are uncertain; naive extrapolation is unreliable, and classical econometric models (ARIMA, GARCH) capture limited structure. Modern **foundation models** for time series (TimesFM from Google Research) transfer learning across datasets and can forecast without task-specific training.
2. **Regime awareness.** Markets alternate qualitatively stable states (expansion, correction, crisis) whose transition behaviour invalidates single-regime statistics. A probabilistic state model (HMM) can *estimate in real time* which regime the market is in.
3. **Downside risk quantification.** Return volatility alone does not describe tail risk. Finance needs calibrated **Value-at-Risk (VaR)** and **Expected Shortfall (ES)**, **backtested** against realised losses, in the spirit of Basel regulation.

Individual tools exist for each problem, but they are rarely integrated into one transparent, inspectable application that a student, analyst or examiner can operate, test and audit.

## 1.4 Objectives

- Ingest historical daily market data (US equities, ETFs, indices, volatility indices, commodities, forex, crypto) via **yfinance**, validate it, and persist it to **Neon PostgreSQL** and a local **Parquet snapshot** (`data/market_data.parquet`).
- Engineer features (returns, volatilities, drawdowns, technical indicators, forward-looking labels) with **strict chronological train/validation/test splits** and documented leakage prevention.
- Forecast future prices with **TimesFM 2.5 (200M, PyTorch)** plus honest deterministic benchmarks (`zero-baseline`, `hist-mean-baseline`, `timesfm-shrunk-0.2`), and compute out-of-sample accuracy metrics (MAE, RMSE, MAPE, directional accuracy) against genuinely observed prices.
- Detect market regimes with a **4-state Gaussian HMM** trained leakage-free, served through **causal forward filtering** (never smoothing) so today's probability uses only past data.
- Compute risk from returns with a **from-scratch Risk Engine**: historical/parametric Gaussian/Student-t VaR & ES, EWMA and GARCH(1,1) volatility, filtered-historical simulation (FHS) conditioned on forecasts, Kupiec and Christoffersen backtests, and Basel traffic-light zoning.
- Support **portfolio management**: seeded default paper portfolio, custom creation (weight or quantity mode), analytics (value series, return, CAGR, volatility, drawdown) and portfolio-level risk with diversification math.
- Compose **Reports** and expose everything through a documented REST API with a single error contract and a React frontend with five workspaces.
- Never fabricate results: unavailable models return HTTP 503; synthetic output is opt-in and always labelled `isSimulated`.

## 1.5 Intended users

| User | Typical use |
|---|---|
| Students / academic evaluators | Understand an integrated forecasting + HMM + risk system; viva demonstration |
| Retail / paper traders | Maintain paper portfolios; read regime and tail-risk context |
| Analysts / researchers | Compare TimesFM against baselines on held-out data; inspect backtests |
| Developers | Extend the modular backend; reproduce tests offline |

## 1.6 Technologies (summary)

| Layer | Technology |
|---|---|
| Language | Python 3.12+ (backend), TypeScript (frontend) |
| API | FastAPI + Uvicorn, Pydantic v2 schemas |
| Data | yfinance, pandas, NumPy, PyArrow (Parquet), SQLAlchemy 2.0 (Core), PostgreSQL (Neon), SQLite fallback |
| Models | timesfm 3.0.2 (`google/timesfm-2.5-200m-pytorch`), hmmlearn GaussianHMM, scikit-learn (scaler/GMM), PEFT/LoRA retained-but-inactive |
| Risk math | NumPy/SciPy only — the risk engine is implemented from scratch (no `arch` library) |
| Frontend | React 19.3.1 + Vite 8.3.5, Vitest + Testing Library, oxlint, **hand-rolled SVG charts (no charting library)** |
| Tests | pytest (offline by default), httpx TestClient, Vitest, live opt-in suites |

## 1.7 What makes the project technically interesting

1. **Foundation-model forecasting** with a real 200M-parameter TimesFM checkpoint and a gracefully-degraded availability contract (lazy load, `503 model_not_available`, no silent fallback).
2. **Statistical honesty**: document-reported results distinguish validation vs test, flag a test-set-snooping artefact in the shrinkage selection (corrected to α*=0.1 on validation), and honestly report that MoE routing **was rejected** by analysis (Part 13).
3. **Leakage-free regime modelling**: the served HMM is v2 — trained strictly on 2004-05-31→2020-12-29, with a train-fitted scaler, causal (filtered) inference, and `isLeakageFree` exposed in the API contract and asserted by tests (`tests/api/test_regime_contract.py`).
4. **From-scratch risk engine** with correct loss convention (`L = −R`), ES ≥ VaR guarantees, no-look-ahead rolling risk, exact Kupiec/Christoffersen likelihood-ratio tests, and Basel green/yellow/red zoning — 48 dedicated unit tests.
5. **Fail-truthful full stack**: a machine-readable conventions block, provenance sections, and tests that assert `$0.00`/`0.00%` is *never* rendered when a value is unavailable.

## 1.8 Scope and current capabilities

**The application can:**

- Serve forecast/compare/risk/regime/portfolio/report endpoints from the persisted dataset (never per-request network fetches).
- Run deterministic forecasting methods offline; run genuine TimesFM inference when `MODEL_LOADING_ENABLED=true` and the checkpoint is reachable.
- Detect regimes causally; compute VaR/ES/vol/GARCH/backtests; create/value/risk-assess portfolios; compose reports; export reports as CSV.
- Pass a fully offline, deterministic default test suite (144 backend tests) plus opt-in live-model and live-database suites, and a frontend Vitest suite.

**The application cannot:**

- Provide live/streaming prices (the dataset is a **historical snapshot** — `dataCoverage.isStale` is reported after 7 days).
- Guarantee TimesFM quantile-based intervals: TimesFM's native quantile outputs are **discarded**; API confidence bands are Gaussian approximations built from historical context volatility (`services/model_service.py:_forecast_path`).
- Train models at runtime (training/PEFT loops are not present in the repo; artifacts are shipped) (Part 5.6).
- Serve MoE/LoRA routed inference in production (retain-but-inactive; provenance flags `moe_routing_active: False`) (Part 14.4).

## 1.9 Key features

| # | Feature | Where |
|---|---|---|
| 1 | Multi-asset market data with per-asset DataQualityAudit (missing bars, frozen tails, split/dividend adjustment) | `api/assets.py`, `services/market_data_service.py` |
| 2 | Single-asset forecasting with 80/95% bands and ground-truth backtest overlay | `POST /api/forecast` |
| 3 | Multi-model comparison with held-out-tail or forward evaluation | `POST /api/forecast/compare` |
| 4 | Causal HMM regime analytics with timeline, probabilities and transition matrix | `GET /api/analysis/regimes` |
| 5 | Per-asset and per-portfolio risk analytics (VaR/ES/vol/GARCH/backtest/diversification) | `GET /api/analysis/risk`, `/api/portfolios/{id}/risk` |
| 6 | Portfolio CRUD + valuation + analytics + seeded default portfolio | `/api/portfolios*` |
| 7 | Composed reports with provenance, limitations, CSV export | `GET /api/reports/{id}` |
| 8 | Research assistant (deterministic; optional Groq LLM) | `POST /api/assistant/chat` (retained internally) |
| 9 | Five-workspace React dashboard, editorial dark theme | `frontend/src/` |

---

# PART 2 — COMPLETE REPOSITORY STRUCTURE

## 2.1 Directory tree (files that matter)

```
Industry-Project/                        # monorepo root (git repo)
├── .gitignore
├── .github/                             # CI workflow (ci.yml; exists locally as untracked)
├── scripts/                             # developer inspection utilities (pytest introspection)
├── frontend/                            # React 19 + TS + Vite client (see Part 9)
│   ├── package.json / package-lock.json / vite.config.ts / vitest.config.ts
│   ├── index.html / public/ (favicon.svg, icons.svg)
│   └── src/
│       ├── main.tsx / App.tsx / App.css / index.css
│       ├── api/client.ts                # the only HTTP client (backend-only)
│       ├── types/index.ts               # TS mirror of Pydantic schemas (732 lines)
│       ├── test/backend.ts, fixtures.ts # test-only fake backend + fixtures
│       └── components/
│           ├── layout/ (TopNavbar, SettingsModal)
│           ├── portfolio/ (PortfolioWorkspace, .test.tsx)
│           ├── research/ (ResearchWorkspace, EditorialHeader, ExperimentConfig,
│           │               AssetInfoCard, ForecastChart, ForecastSummary, TechnicalDetails)
│           ├── models/ (ModelsWorkspace)
│           ├── regimes/ (RegimesRiskWorkspace)
│           └── reports/ (ReportsWorkspace, .test.tsx)
└── quant-risk-forecast/                 # BACKEND ROOT (this project)
    ├── main.py                          # ETL entry point (Module 1)
    ├── api_server.py                    # FastAPI app factory + lifespan + CORS (Part 8)
    ├── conftest.py                      # sys.path guard for direct pytest runs
    ├── pytest.ini                       # testpaths, offline markers, filters
    ├── requirements.txt / .env.example / .gitignore
    ├── README.md                        # Module-1 ETL + verified backend/frontend docs
    ├── AUDIT*.md, REPORT*.md, INTEGRATION_AUDIT.md, summary.md, ETL Process Summary.md
    ├── PROJECT_DOCUMENTATION.md         # this file
    ├── config/  (settings.py, database.py, logging_config.py)
    ├── api/     (health.py, assets.py, forecast.py, analysis.py, portfolio.py,
    │             assistant.py, errors.py)
    ├── schemas/ (health, capabilities, forecast, compare, regimes, risk,
    │             portfolio, reports, assistant, errors)
    ├── services/(market_data_service, model_service, regime_service, risk_service,
    │             portfolio_service, report_service, assistant_service)
    ├── database/(schema.sql, init_db.py, models.py, migrations/.gitkeep)
    ├── etl/     (_fetcher, fetch_prices, fetch_indices, fetch_vix, fetch_commodities,
    │             fetch_forex, validate, transform, load_database, pipeline)
    ├── feature_engineering/ (load/merge/clean/price/volatility/technical/market features,
    │             label_generator, window_generator, scaling, dataset_splitter,
    │             feature_selection, market_events, data_validator, save_dataset, pipeline)
    ├── regime_detection/ (config, load_data, regime_features, window_labeler, clustering,
    │             gmm_model, hmm_model, train_leakage_free, pipeline, evaluation, sampling,
    │             cluster_mapping, cluster_analysis, dataset_generator, save_model)
    ├── models/  (service.py [ModelLayerService], model_manager.py, config.py, cache.py,
    │             router.py, expert_loader.py, test_loader.py,
    │             regime_service.py [core],
    │             regime/ [v1+v2 artifacts: *.pkl, scaler, statistics JSONs])
    ├── training/ (config, dataset, dataloader, preprocessing, utils, test_dataset)
    ├── risk_engine/ (returns, volatility, var_calculator, forecast_interface,
    │             backtest, result, example, example_output.json, README)
    ├── evaluation/ (research_validation.py, research_metrics.json, research_metrics_v2.json,
    │             research_forecasts.csv, research_forecasts_v2.csv, PNG plots,
    │             diagnostics/ [diagnostics_metrics.json, forecast_improvement/ (α-grid CSV,
    │             FINAL_EVALUATION.md, verification markdowns)], regime/ [PNG plots])
    ├── data/    (market_data.parquet — shipped snapshot; app_state.db / smoke_*.db ignored)
    ├── scripts/ (seed_market_data.py, e2e_workflow.py, start_servers.py, verify_live.py)
    ├── logs/    (pipeline logs, .gitkeep)
    ├── tests/   (conftest.py, test_data_validator, test_model_manager, test_model_service,
    │             test_regime_service, smoke_test_inference,
    │             api/ [9 files], services/ [5 files], risk_engine/ [6 files],
    │             integration/test_live_database.py)
    └── models/*/adapters/ etc. + *.{parquet,pkl,joblib} built artifacts
```

## 2.2 Role of each major subsystem

| Path | Purpose | Depends on | Used by |
|---|---|---|---|
| `config/` | Pydantic Settings (`DATABASE_URL`, ETL dates, window lengths), dialect-normalising engine, logging | `.env`, SQLAlchemy | api, services, etl, database |
| `database/schema.sql` + `init_db.py` | 5 price tables (PostgreSQL DDL), idempotent creation at ETL start | config.database | etl.pipeline, live DB tests |
| `database/models.py` | Portfolio tables only (`portfolios`, `portfolio_holdings`) in portable Core syntax for PG *and* SQLite | config.database | portfolio_service |
| `etl/` | yfinance fetch (tenacity retries) → validate → transform → UPSERT (batch 1000) into Neon PostgreSQL | config, settings | `main.py`, seeded Neon DB |
| `scripts/seed_market_data.py` | **Only producer of `data/market_data.parquet`** (atomic write, per-asset ≥30 obs validation) | yfinance | offline API runs / tests |
| `services/market_data_service.py` | Single source of market data: PG else Parquet; strict validation, **never imputes**; provenance/staleness | data sources | every other service, all tests |
| `feature_engineering/` | Module 2 pipeline: merge → clean (5×IQR clip) → features Level 1/2 → 20-day labels → selective scaling (train≤2020-12-31 fit) → 120-day windows (stride 1/21) → chronological splits → Parquet | config, DB | regime-detection datasets and per-adapter datasets; research evaluation inputs |
| `regime_detection/` | Module 3: monthly-window 7-feature builder, HMM/GMM candidates (3–6 states, BIC), v1 6-state model; **`train_leakage_free.py`** produces the served v2 4-state model | feature_engineering outputs (`processed_data/monthly/*.parquet`) | models/regime, artifacts |
| `models/regime_service.py` | Core HMM engine + causal forward filter + artifact loading (v2 preferred) | v2 artifacts | services/regime_service, health |
| `models/model_manager.py`, `models/service.py`, `models/config.py`, `models/cache.py` | Module 4/5: TimesFM owner (lazy, thread-safe, singleton cache), market-data validator, context/horizon logic, shrinkage | timesfm + torch + PEFT | services/model_service, research_validation, smoke tests |
| `models/router.py`, `models/expert_loader.py` | MoE routing research surface (v1 HMM state → LoRA expert) — **retained but inactive in production** | v1 HMM artifacts, PEFT adapters | `models/test_loader.py` only |
| `training/` | Data-serving half of PEFT finetuning (`FinancialDataset`, dataloaders, persisted scaler) — **no trainer/optimiser in repo** | processed_data | `training/test_dataset.py` |
| `risk_engine/` | Modules 1–6: returns, volatility (rolling/EWMA/GARCH), VaR/ES (hist + parametric), FHS forecast interface, backtests, `RiskEngineResult` schema | NumPy/SciPy/pandas | risk_service, portfolio_service, models/service (FHS), tests |
| `api/` + `schemas/` | 17 HTTP routes over 6 routers; single error envelope | services + schemas | frontend, e2e/verify scripts |
| `services/portfolio_service.py` | Portfolio storage (PG or SQLite), seeded default, valuation, analytics, portfolio risk | market_data_service, risk_engine, database | api/portfolio, reports |
| `services/report_service.py` | Composes ReportDocument from all services (no new math, no LLM) | everything above | GET /api/reports/{id} |
| `evaluation/` | Module 9 research validation: batch TimesFM eval, metrics JSON/CSV, shrinkage α-grid, variance decomposition | processed_data, models layer | REPORT/verification markdowns |
| `tests/` | 144-file offline suite + opt-in live_model/database suites | conftest pins env | CI/local verification |
| `frontend/` | React workspace UI (Part 9) | HTTP | user |

Files deliberately **not** part of the runtime: `models/test_loader.py`, `training/test_dataset.py`, `risk_engine/example.py` (demo), `scripts/inspect_*` (root), audit `.md` histories. `database/migrations/` is reserved (no Alembic configured anywhere).

---

# PART 3 — SYSTEM ARCHITECTURE

## 3.1 High-level architecture

```mermaid
flowchart TB
    subgraph Data["Data layer"]
        YF[("yfinance")] --> ETL["etl/pipeline.py<br/>vector: prices tables"]
        ETL --> PG[("Neon PostgreSQL<br/>5 price tables")]
        YF --> SEED["scripts/seed_market_data.py"]
        SEED --> PQ[("data/market_data.parquet<br/>(snapshot)")]
    end
    subgraph Backend["FastAPI backend (api_server.py)"]
        MDS["market_data_service<br/>(PG → parquet, never per-request fetch)"]
        Explore["feature_engineering + regime_detection<br/>(offline pipelines → artifacts)"]
        subgraph Artifacts
            V2HMM["models/regime/*_v2.pkl + scaler + stats"]
            TFM["TimesFM 2.5-200M checkpoint<br/>(lazy, opt-in)"]
        end
        Explore --> V2HMM
        MSVC["model_service<br/>(baselines + shrinkage + TimesFM adapter)"]
        RSVC["regime_service (causal forward filter)"]
        RISVC["risk_service → risk_engine/"]
        PSVC["portfolio_service (PG/SQLite)"]
        RP["report_service (composition)"]
    end
    subgraph Frontend["React 19 dashboard"]
        UI["5 Workspaces<br/>Portfolio|Research|Models|Regimes&Risk|Reports"]
    end
    PG --> MDS
    PQ --> MDS
    MDS --> MSVC & RSVC & RISVC & PSVC
    TFM --> MSVC
    V2HMM --> RSVC
    RISVC & MSVC & RSVC & PSVC --> RP
    UI -- "HTTP /api/* (client.ts)" --> Backend
```

## 3.2 Data flow (raw data → UI)

```mermaid
flowchart LR
    A["yfinance download<br/>(tenacity retries, auto_adjust=False)"] --> B["validate.py: drop duplicates/<br/>negative/non-finite, future dates"]
    B --> C["transform.py: type cast, column select"]
    C --> D["load_database.py: batch INSERT ...<br/>ON CONFLICT (ticker,date) DO UPDATE"]
    D --> E[("PostgreSQL / Parquet snapshot")]
    E --> F["market_data_service._clean_and_validate<br/>(never imputes; dedups; flags frozen tails)"]
    F --> G1["model_service: 120-day return context → model → price path"]
    F --> G2["regime_service: 20-day trailing features → v2 HMM → forward filter"]
    F --> G3["risk_service / risk_engine: returns → losses → VaR/ES/vol/GARCH/backtest"]
    F --> G4["portfolio_service: adjusted closes → inception sizing → value series"]
    G1 & G2 & G3 & G4 --> H["Pydantic schemas → {success,data|error} envelope"]
    H --> I["frontend workspaces (SVG charts, truthful empty states)"]
```

## 3.3 Forecasting workflow (implemented)

1. Request `POST /api/forecast` (`schemas/forecast.py::ForecastRequest`).
2. `services/model_service.py::run_forecast` resolves asset (`AssetNotFoundError`→404), requires ≥30 observations (`MIN_CONTEXT_OBSERVATIONS`).
3. Context = last `min(121, n)` closes → `context_returns = diff(closes)/closes[:-1]` (limit 120; `CONTEXT_RETURNS`).
4. Model: `zero-baseline` / `hist-mean-baseline` / `timesfm-shrunk-0.2` (deterministic) or `timesfm-base` (lazy-loads ModelManager → `tfm.forecast(inputs, horizon)`; quantile output discarded).
5. Price path: compounding `p *= 1+r`; calendar dates advance skipping weekends.
6. Optional Gaussian bands (80%: ±1.282σ√t, 95%: ±1.960σ√t, σ = std(context_returns)).
7. Optional `includeBacktestGroundTruth` appends genuinely-observed post-origin closes as `actualPoints`.
8. Arithmetic regime decoration (`regimeAtOrigin`) only when the historical end equals the newest dataset date.

```mermaid
flowchart TD
    A["POST /api/forecast"] --> B{"asset supported?"}
    B--no-->E404["404 asset_not_found"]
    B-->C{">=30 observations?"}
    C--no-->E400["400 insufficient_data"]
    C-->D["context returns (≤120)"]
    D-->E{"model?"}
    E--"zero-baseline"-->F["zeros"]
    E--"hist-mean-baseline"-->G["mean(context)"]
    E--"timesfm-shrunk-0.2"-->H["0.2·mean(context)"]
    E--"timesfm-base"-->I{"MODEL_LOADING_ENABLED and loadable?"}
    I--disabled/not loaded-->E503["503 model_not_available"]
    I--loading-->J["TimesFM point forecast (quantiles discarded)"]
    F & G & H & J --> K["Compound to price path<br/>+ optional ±1.282σ√t / ±1.960σ√t bands"]
    K --> L["ForecastResult (runId, warnings, regimeAtOrigin?)"]
```

## 3.4 HMM workflow (implemented)

- **Offline (Module 3):** monthly windows (stride 21, 120 day length) → 7 features → ±5σ clip → StandardScaler (train-only fit) → v1: BIC-validated GaussianHMM `n_components` 3–6 → winner n=6 (full-cov); **v2 served artifact:** `train_leakage_free.py` fits `GaussianHMM(n_components=4, covariance_type="diag", n_iter=200, random_state=42)` strictly on train (2004-05-31→2020-12-29, 2,691 windows).
- **Online (`services/regime_service.py`):** trails a 20-return window per day → 7-feature row → scales with the v2 artifact scaler → **log-space forward filter** `log α_t,j ∝ log-likelihood(z_t|j) + log-sum-exp(log α_{t-1} + log A)` → grouped into Bull={0,2}, Bear={1}, Crisis={3} → probabilities, currentRegime (argmax), timeline spans (≤40), 3×3 aggregated transition matrix, warnings.

## 3.5 Risk workflow (implemented)

`services/risk_service.py::analyze_risk`: asset → ≥60 obs → `compute_simple_returns` → losses `L = −R` → rolling vol (20/60, √252), EWMA (λ=0.94), drawdown series → **historical** VaR/ES (95/99), **parametric Gaussian** VaR/ES, **parametric Student-t** VaR/ES → **GARCH(1,1)** fit on ≤2,500 returns (SLSQP, constraint α+β ≤ 0.9999) → **rolling VaR/ES** (window 250, last 750 losses, no look-ahead) → **VaR backtest** (Kupiec POF + Christoffersen independence + Basel zone) when ≥30 aligned observations → JSON with conventions + method statuses + warnings. Portfolio risk (`portfolio_service.analyze_risk`) re-uses the same engine on the portfolio's value-series returns and adds a return-distribution histogram and diversification summary.

## 3.6 Portfolio workflow

`create/update (weight|quantity)` → persist in `PORTFOLIO_DATABASE_URL` or `DATABASE_URL` (PG), else `data/app_state.db` (SQLite) → **valuation:** aligned adjusted closes (inner join, ≥60 obs), inception = stored date or valuation−3y, weight mode sizes shares `q_i = capital·w_i / P_i,inception`, cash = leftover capital → daily `V_t = cash + Σ q_i·P_i,t` → returns = `pct_change` → performance (total return, CAGR, annualised vol, max DD, best/worst day, truncation flag at 1000 points) → risk via the Risk Engine + diversification (`PortfolioRiskCalculator`, Herfindahl index, avg pairwise correlation).

## 3.7 Frontend/backend interaction

`frontend/src/api/client.ts` performs every HTTP call to the FastAPI API (`VITE_API_BASE_URL`, default `http://localhost:8000`, timeout 20s, persistent override key `quant_backend_url`). Every response is either the domain envelope `{success, data|error}` (unwrapped by `unwrap()`) or a health/metadata object; errors are parsed into `ApiClientError(code,status,details)` from the canonical `{"error":{code,message,details}}` envelope. **No mock mode exists in the client** — unavailable services render explicit unavailable states (verified in `client.test.ts`, `App.test.tsx`). There is **no react-router** and **no charting library** — navigation is a 5-tab state, and all charts are hand-rolled SVG.

---

# PART 4 — DATA AND PORTFOLIO MANAGEMENT

## 4.1 Market data infrastructure

**Provider/collector**: `yfinance` through `etl/_fetcher.py::fetch_single_ticker/fetch_tickers` (`auto_adjust=False` to retain `Adj Close`; tenacity retry 3 attempts, exponential backoff 2 s→30 s on connection/timeout errors). The **only writter of the served Parquet snapshot** is `scripts/seed_market_data.py` (universe: `US_EQUITY_TICKERS + INDEX_TICKERS + VOLATILITY_TICKERS + [SPY, QQQ, BTC-USD]`; default window 2020-01-01→2024-04-01; atomic `.tmp` then `os.replace`).

**Served asset catalogue at runtime** (`services/market_data_service.py::ASSET_CATALOG`, seeded from the shipped parquet): SPY, QQQ, AAPL, MSFT, NVDA, AMZN, GOOGL, META, WMT, JPM, BAC, JNJ, UNH, XOM, CVX, CAT, AMD, BTC-USD, ^GSPC, ^NDX, ^VIX. (Dataset ETL also covers GLD, GC=F/SI=F/CL=F/NG=F, EURUSD=X/JPY=X/GBPUSD=X, ^VXN in the ETL *universe* `config/settings.py`.)

**Frequency / fields**: daily close series (`frequency="1D (Daily Close)"`); columns `ticker, date, open, high, low, close, adj_close, volume`. Historical coverage is whatever the snapshot/DB contains (snapshot shipped with default seed 2020-01-01→2024-04-01; the ETL uses `START_DATE=1995-01-01` → `END_DATE=today`). `GET /api/assets` reports per-asset `historicalStart/End`, `observationCount`, `lastClose`, and a `DataQualityAudit` (missingBars, trailing frozen-tail days, splitAdjusted, dividendAdjusted, VERIFIED/WARNING/UNVERIFIED).

**Retrieval/validation process** (`market_data_service._load_raw_data` + `_clean_and_validate`):

1. Priority: PostgreSQL `stock_prices` table (when `MARKET_DATA_SOURCE=auto` and `DATABASE_URL` reachable) else Parquet; pinned `local` for tests.
2. Tickers upper-cased; dates parsed to ISO, invalid rows dropped (no imputation, ever).
3. Drops rows with non-finite/non-positive close, non-finite OHLC/adj_close; mergesort by (ticker,date); dedup keep="last".
4. Warns if an asset <`MIN_OBSERVATIONS`=30; frozen tails counted (`_count_trailing_frozen_days`).
5. Provenance: `DataCoverage(source ∈ {postgres, local_parquet, unavailable}, datasetPath, databaseConfigured/Reachable, asOf=max date, staleAfterDays=7, isStale, assetCount, observationCount, warnings)`.

**Return calculations actually used**: simple daily returns via `np.diff(closes)/closes[:-1]` in `services/model_service.py`; `risk_engine/returns.py::compute_simple_returns` (`pct_change`, strictly positive price check) for risk; log-return helpers exist (`compute_log_returns`, conversions, compounding) and the engine documents why **log returns are NOT aggregat-ed across assets**; portfolio aggregation is always in simple-return space. Analytics use raw `close` (portfolio valuation uses `adj_close`, disclosed as `returnBasis="adjusted_close_total_return"`).

**Refresh**: re-run `python main.py` (DB ETL) or `python scripts/seed_market_data.py` (snapshot). The API never fetches per-request. Stale-after-7-days is surfaced via `dataCoverage.isStale` and API warnings.

## 4.2 Portfolio implementation

| Concept | Implementation (verified) |
|---|---|
| Default portfolio | `services/portfolio_service.py::seed_default_portfolio`, name `"Core Growth Paper Portfolio"`, $100,000, SPY 30% / QQQ 25% / NVDA 15% / MSFT 15% / AAPL 10% / GLD 5% (`DEFAULT_ALLOCATION`); unsupported symbols substituted with disclosure notes or converted to cash at 0% interest; idempotent seeding; default cannot be deleted |
| Custom creation | `POST /api/portfolios` (`PortfolioCreateRequest`: name, description, initialCapital>0, allocationMode `weight|quantity`, optional inceptionDate, 1–50 holdings; validator: no dup symbols; weight mode sums in (0,100%]; quantity mode all positive quantities). Duplicate **names** rejected 409 (`PortfolioConflictError`) |
| Quantities | Weight mode: `q_i = initialCapital × w_i / adjClose_i,inception` (adjusted closes, `portfolio_service.py::_build_frame`); quantity mode: explicit shares; cost above capital rejected |
| Cash | `cash = initialCapital × max(0, 1−Σw)`; unallocated cash earns 0% and is disclosed |
| Rebalancing | **None** — quantities fixed at inception; weights drift with prices (warning discloses) |
| Market value & series | `V_t = cash + Σ q_i × P_i,t` on inner-join aligned adjusted closes, `MAX_SERIES_POINTS=1000` (truncation flag), `cumulativeReturnPct` rebased to first point |
| Portfolio returns | `R_p = V_t/V_{t-1} − 1 = value_series.pct_change()` (equivalent to Σ w_{i,t-1} R_i,t for buy-and-hold sizing) |
| Performance metrics | `totalReturnPct=(V_T/V₀−1)*100`; **CAGR** `((V_T/V₀)^(1/years)−1)*100` with `years=(valuation−inception).days/365.25`; annualised vol `std(ddof=1)*√252*100`; max drawdown `min(V/cummax−1)*100`; best/worst daily %; **no Sharpe/Sortino computed** |
| Persistence | `portfolios(name UNIQUE, currency, initial_capital, allocation_mode, inception_date, cash_weight, is_default, timestamps)` + `portfolio_holdings(portfolio_id FK CASCADE, symbol UNIQUE-per-portfolio, weight?, quantity?)` in `database/models.py`; engines: `PORTFOLIO_DATABASE_URL` → `DATABASE_URL` → `sqlite:///data/app_state.db` |
| Portfolio risk | Value-series returns → losses → historical VaR/ES 95/99 → parametric Gaussian & Student-t → rolling/EWMA/252d vol → GARCH(1,1) ≤2,500 obs → rolling VaR (250 window, last 750) → Kupiec/Christoffersen/Basel → distribution histogram (30 bins, skew/excess kurtosis) → diversification: avg pairwise correlation, `weightedAverageAssetVolPct`, `diversificationBenefitPct`, engine-computed standalone vs portfolio VaR95, `herfindahlIndex=Σw²` |

## 4.3 Formulas actually used (data layer)

| Quantity | Formula as implemented | Where |
|---|---|---|
| Daily simple return of asset i | `R_t = (P_t − P_{t-1})/P_{t-1}` | `risk_engine/returns.py::compute_simple_returns`; `model_service` inline |
| Portfolio return (engine aggregation, daily rebalance) | `R_{p,t} = Σ_i w_i R_{i,t}` (matrix product) | `returns.py::compute_portfolio_return` |
| Buy-and-hold portfolio value | `V_t = cash + Σ_i q_i P_i,t`; return `V_t/V_{t-1}−1` | `portfolio_service.py::_build_frame` |
| Portfolio loss | `L_t = −R_{p,t}` (positive decimal = loss) | `returns.py::compute_portfolio_loss` |
| CAGR | `((V_T/V₀)^{1/years} − 1) × 100` | `portfolio_service.analyze` |
| Max drawdown | `D_t = V_t/cummax(V) − 1` (min = max DD) | `portfolio_service.analyze` (also per-window in regime features) |

---

# PART 5 — TIMESFM FORECASTING MODEL

## 5.1 What TimesFM is and why selected

TimesFM is a **pre-trained, decoder-style (patch-based) foundation model for time-series forecasting** released by Google Research. It consumes an arbitrary-length ("in-context") historical series and emits point (and optionally quantile) forecasts for a longer horizon **without task-specific training**, in the same spirit as LLM in-context learning but for numeric sequences. It was selected because:

1. Zero-shot inference works on daily-return context windows without fitting per asset.
2. `google/timesfm-2.5-200m-pytorch` (2.5 release, 200M parameters, PyTorch) is available via Hugging Face and integrates with `peft` for optional LoRA research.
3. A foundation model provides audit-canonical comparison against simple econometric baselines, which the app makes explicit (`zero-baseline`, `hist-mean-baseline`).

## 5.2 Implemented architecture and configuration

*From `models/config.py`, `models/model_manager.py`, `models/service.py` — verified against installed `timesfm 3.0.2`:*

| Aspect | Implemented value |
|---|---|
| Checkpoint | `google/timesfm-2.5-200m-pytorch` (env `BASE_MODEL_PATH` override) via `TimesFM_2p5_200M_torch.from_pretrained(..., torch_compile=False)` |
| Library | timesfm 3.0.2, `timesfm.timesfm_2p5.timesfm_2p5_torch` |
| Compile config | `tfm.compile(ForecastConfig(max_context=512, max_horizon=128))` |
| Device | `cuda` if available (env `MODEL_DEVICE`) else CPU; model moved only when device ≠ cpu |
| Loading | Lazy, thread-safe (`class _init_lock`), cached in `models/cache.py::ModelCache` singleton (never at startup/health check; gate `MODEL_LOADING_ENABLED`, default **true**) |
| Input | 1D array of historical daily decimal simple returns |
| Context length | **120** last returns (`DEFAULT_CONTEXT_LENGTH=120`); pad left with `mode="edge"` if 32≤len<120; truncate to last 512 if longer; min 32 enforced |
| Horizon | Model layer default 20 (`DEFAULT_FORECAST_HORIZON=20`), max 128; API accepts 1–90 (`MAX_HORIZON_DAYS=90`, advertised `SUPPORTED_HORIZONS=[7,14,30,60,90]`) |
| Output | **Point forecast of future daily returns** — `tfm.forecast(inputs, horizon)` returns `(point_forecast, quantile_backcast_tensor)` and the **quantile tensor is discarded** (`model_manager.forecast`, production branch disables adapters) |
| Max steps | equal to `horizon` (32-bottom bounded inputs) |
| Quantiles / intervals | Model quantiles **not consumed**. API 80%/95% bands are Gaussian: `mean ± 1.282·σ√t` and `± 1.960·σ√t` with σ = std(context_returns, ddf=1) (`services/model_service._forecast_path`) |

### Inference procedure (API path)

`services/model_service.TimesFMForecastAdapter.predict() → ModelManager.forecast(context, horizon, use_adapter=False)`:

1. `validate_context` (type coercion, finite check).
2. Windowing (padding edge / last-512 truncation) → float32.
3. `point_forecast, _ = self.tfm.forecast(inputs=processed_inputs, horizon=horizon)` — quantile output discarded.
4. Non-finite output raises `RuntimeError` → surfaced as explicit error, never simulated values.
5. Coerce to `(horizon,)` vector via `_as_forecast_vector` (torch tensor accepted via `detach().cpu().numpy()`).

### Output structure and visualisation

`run_forecast` → `ForecastResult` (`schemas/forecast.py`): `historicalPoints` (last ≤60 closes), `forecastPoints` (mean + optional 80/95 bands per future date, weekend-skipping calendar), `lastObservedValue`, `forecastEndpoint`, `percentChange`, optional `actualPoints` (true post-origin closes when `includeBacktestGroundTruth`), `regimeAtOrigin` decoration, `runId`/`executionTimeMs`/`warnings`. Frontend `ForecastChart` draws history line, forecast mean path, both confidence bands (filled gradients), a T₀ divider and a dashed **ground-truth overlay** when actuals exist (frontend/src/components/research/ForecastChart.tsx).

## 5.3 Baselines and shrinkage (registered methods)

| Method | Math (exactly as coded) | Kind |
|---|---|---|
| `zero-baseline` | all-zero returns | baseline |
| `hist-mean-baseline` | flat `mean(context_returns)` | baseline |
| `timesfm-shrunk-0.2` | `0.2 × mean(context_returns)` (historical mean shrunk toward zero by α=0.2; **no TimesFM output inside it**) | shrinkage |
| `timesfm-base` | true TimesFM point inference (lazy) | neural |
| `test-double` | `mean(last 20 context returns)×0.5`; reachable **only** with `allowSimulatedFallback=true` and always flagged `isSimulated=true` | simulated |

Inside the non-API `ModelLayerService` there is also a separate genuine-TimesFM shrinkage path `apply_shrinkage(raw_forecast, alpha=0.1)` (α locked on validation 2021–2023; `models/config.py:SHRINKAGE_ALPHA=0.1`).

## 5.4 Evaluation and results (evidence-based)

`evaluation/research_validation.py` ("Module 9") evaluates on a fixed chronologically-held-out test period (origins 2024-01-02→2026-03-02, 20-day forward horizon, stride 10, 120-day context; no look-ahead; frozen-tail guards; ≤3 zeros in context/forecast). Metrics per sample/day: daily MAE, daily RMSE, cumulative MAE, cumulative RMSE, cumulative directional accuracy (sign of the 20-day cumulative return), daily directional accuracy, mean bias. Statistical tests: paired t + Wilcoxon vs Zero baseline; Wilcoxon/Mann-Whitney reports in diagnostics.

**Recorded results — `evaluation/research_metrics_v2.json`** (n=258 windows, 5 tickers AAPL/MSFT/AMZN/JPM/XOM — pure Base/Neural + baselines, adapters disabled):

| Model | daily MAE | daily RMSE | cum MAE | cum RMSE | cum DirAcc |
|---|---|---|---|---|---|
| Base_TimesFM | 0.01153 | 0.01544 | 0.06469 | 0.08316 | 55.43% |
| Shrunk_TimesFM (α=0.1) | 0.01131 | 0.01528 | 0.05485 | 0.06964 | 55.43% |
| Zero_Baseline | 0.01131 | 0.01528 | 0.05499 | 0.06958 | 0.00% |
| Hist_Mean_Baseline | 0.01135 | 0.01530 | 0.05670 | 0.07289 | 53.49% |

Significant: Base vs Zero, t=3.817 p=0.00017; Wilcoxon p=0.00137. Shrunk vs Zero: t=−0.457 p=0.648 — **not significant** (equivalent in mean error; but it keeps directional accuracy, unlike Zero).

**`evaluation/research_metrics.json`** (n=260; the earlier full 8-model MoE benchmark, `General`=raw TimesFM): General 0.01151 / 0.01542 / cum 0.06340 / 0.08148 / DA 56.15%; Bull/Bear/Crisis experts cum MAE 0.0646–0.0647; Hard MoE 0.06419; Soft MoE 0.06419; Zero 0.05486; Hist-Mean 0.05665 (DA 53.08%). Hard MoE vs General is significant (t=3.33 p=0.00099; block bootstrap CI excludes 0) — i.e., **raw General is worse than MoE** — but MoE vs Zero is also significant in the same direction (+9.3 bps worse than zero), so **MoE routing does NOT beat the zero baseline**; `FINAL_EVALUATION.md` records the verdict "MoE Regime Routing Adds Measurable Value → REJECTED (collinear, adds error)". Raw General vs Zero: +85.4 bps, p=0.0004.

**Shrinkage α-grid (`SHRINKAGE_RESULTS.csv`, validated on 385 windows 2021→2023, then a test decision):** validation MAE strictly decreasing in α across 0.1..1.0; α=0.1 was selected on validation. Locked evaluation (260 test windows): α=0.1 → cum MAE **0.05472** / RMSE 0.06944 / DA 56.15%. Block bootstrap of α*=0.1 vs Zero spans 0 (B∈{2,4,6}; p=0.33–0.42); directional-accuracy block-bootstrap CI [48.5–62.8%] (B=6).

**Decomposition** (`diagnostics_metrics.json`): predictor/ground-truth correlation −0.086 (nearly collinear); condition to beat zero baseline ρ > 0.293 — TimesFM has not reached it; residuals non-normal (Jarque-Bera p≈1.1e-6, skew −0.45, kurt 1.31) and volatility-clustered (lag1 |resid| autocorr 0.24).

### Understanding training/validation/test results

- No TimesFM *training* occurs in this repo; the published checkpoint is used zero-shot. All results above are **out-of-sample (origin-stratified test period 2024–2026)** with **validation** used solely to tune the shrinkage α (2021–2023 grid, α*=0.1). API `/api/forecast` results are historical projections; `/api/forecast/compare` returns metrics from the held-out-tail or post-origin evaluation mode.

### Method results and known limitations

- The API-mode TimesFM bands are Gaussian, not model-quantile — the model's native quantile heads were available but discarded by design (point path only).
- The dashboard methods degrade gracefully: loading disabled or non-reachable → `503 model_not_available`; timesfm-base status surfaces as `unverified` until first load.
- `research_metrics*` sample includes ≤3-ticker frozen-tail guards (₃0 context/forecast zero caps) — a sample-affecting choice, disclosed in evaluation docs.

---

# PART 6 — HMM MARKET REGIME DETECTION

## 6.1 Concept and fit to finance

A Hidden Markov Model treats the market as a discrete latent process `S_t` (states) whose only observable evidence are correlated numeric features `X_t`. It is parameterised by transition probabilities `A_ij = P(S_t=j | S_{t-1}=i)`, emission distributions `p(X_t | S_t=j)` (Gaussian here), and initial state probabilities `π_j`. Markets are regime-switching (calm bull runs vs acute crashes) with different (mean return, volatility, drawdown); an HMM quantifies the probability that we are currently in each regime rather than making a hard categorical claim. This project intentionally uses the probabilities as **descriptive analytics**, not as trading signals (API warning states this).

## 6.2 Hidden states and observed features

Two models exist:

| | v1 (`regime_detection/pipeline.py`, an exploratory run) | **v2 (served, `train_leakage_free.py`)** |
|---|---|---|
| States | n=6, selected by BIC on full data | **n=4** (hard-coded) |
| Covariance | full | diagonal |
| n_iter / seed | 200 / 42 | 200 / 42 |
| Fitting data | **train+val+test concatenated (leaky)** | **train only 2004-05-31→2020-12-29 (2,691 windows)** |
| Artifacts | `regime_model.pkl`, `regime_scaler.joblib`, `regime_statistics.json`, `cluster_mapping.json`, `model_selection_report.json` (records BIC-selected best n=6, BIC −28077.09, LL 15040.81) | `regime_model_v2.pkl`, `regime_scaler_v2.joblib`, `regime_metadata_v2.json`, `regime_statistics_v2.json` |

The 7 observed features (per 20-day trailing return window; training used 120-day/monthly windows) (`regime_detection/regime_features.py::extract_regime_features` and `services/regime_service.py::_feature_row`):

1. `avg_return` — window mean daily return.
2. `rolling_volatility` — window std × √252 (annualised).
3. `max_drawdown` — max `cumprod(1+r)` path drawdown.
4. `vix_percentile` — percentile of window volatility against a **train-only VIX reference**; in production v2 there was no per-window VIX column so the proxy `clamp(vol/0.50, 0.05, 0.95)` was used (disclosed as a limitation in API warnings).
5. `trend_strength` = avg_return / max(vol, 1e-4).
6. `market_breadth` — fraction of window returns >0 (train) / window fraction >0 (API).
7. `cross_asset_corr` — average pairwise-equity correlation proxy; constant 0.5 at inference (training value; disclosed).

Preprocessing: fillna(0) on training frame, clip ±5σ, then StandardScaler **fit on train only** (`regime_scaler_v2.joblib`), val/test transform with the same scaler.

## 6.3 Training, inference, and labels (v2 served model)

- **Fit**: `GaussianHMM(n_components=4, covariance_type="diag", n_iter=200, random_state=42)` on `X_train` via hmmlearn Baum-Welch (expectation-maximisation over transition/emission/initial parameters). Convergence: `true`.
- **Split discipline**: train 2004-05-31→2020-12-29 (2,691 windows), validation 2021-01-01→2023-12-29 (481), test 2024-01-01→2026-07-13 (403) — scrapes no leakage: model fit on train only; scaler train-only; val/test predictions obtained with `.predict()` (Viterbi-ish), never fit; per-state val/test occupancy logged (`regime_statistics_v2.json`).
- **Interpretation**: states sorted by mean `rolling_volatility` ascending → labels "Low-Volatility Bull / Expansion" (state 0), "Baseline Market Drift" (state 2), "Elevated Volatility / Correction" (state 1), "Acute Crisis / Crash" (state 3). API headline aggregation collapses 4→3: **Bull = {0,2}, Bear = {1}, Crisis = {3}** (`services/regime_service.py:REGIME_STATE_GROUPS`). The contract test asserts the API refuses to serve v1 (`is_v2` guard) and that `isLeakageFree is True`.
- **Actual recorded state statistics** (`regime_statistics_v2.json`):

| State | Freq (train) | avg_vol | avg_drawdown | val_freq | test_freq |
|---|---|---|---|---|---|
| 0 Low-Vol Bull/Expansion | 0.364 | 0.161 | −0.087 | 0.227 | 0.424 |
| 1 Elevated Vol/Correction | 0.225 | 0.385 | −0.240 | 0.289 | 0.124 |
| 2 Baseline Drift | 0.284 | 0.249 | −0.148 | 0.405 | 0.427 |
| 3 Acute Crisis/Crash | 0.127 | 0.690 | −0.393 | 0.079 | 0.025 |

Transition matrix (4-state, rows must sum to 1):

```
      [0.501, 0.186, 0.244, 0.069]
      [0.282, 0.258, 0.320, 0.140]
      [0.325, 0.244, 0.347, 0.085]
      [0.187, 0.249, 0.201, 0.362]
```

- **Inference online**: strictly causal — `services/regime_service.py::_forward_filter` computes, per step, `P(S_t | X_{1:t})` via a normalised log-space recursion (matches the reference recursion bit-for-bit per `tests/services/test_regime_service.py`); **no smoothing, no `.predict_proba()` today's-row usage** — smoothed values only appear historically, not at today's step. Posteriors are aggregated from 4 states to Bull/Bear/Crisis and re-normalised (`probabilities{bull,bear,crisis}`).
- **Timeline**: contiguous argmax spans (max 40 shown, `timelineTruncated`), with per-span annualised mean return and vol computed **from the observed series itself** (`_build_timeline`), and a `transitionMatrix` collapsed 4→3 by averaging row-normalised blocks.
- **Health integration**: `regimes` service is ready iff the v2 artifacts load; otherwise health reports degraded with reason.

## 6.4 Era of provenance and leakage prevention

- Training-only scaler, training-only VIX reference (here: fallback proxy), chronological splits, no scoring-sample parameters, occupancy statistics exported, `isLeakageFree` exposed on the wire, tested. Remaining leakage caveats (documented as warnings in the API response): the two proxy features (vix_percentile via vol/0.5; cross_asset_corr fixed 0.5), out-of-sample application to a served, potentially newer period, and posteriors that can saturate (the "low-information" warning fires when >90% of steps exceed ~1.0 confidence).

---

# PART 7 — RISK ENGINE

`risk_engine/` is a self-contained, dependency-light library (NumPy/pandas/SciPy only; **no `arch` package**) of 6 modules + a result schema, with a full independent test suite (`tests/risk_engine/*`, 48 tests). Engine version: `1.0.0` (`risk_engine/result.py::ENGINE_VERSION`). Loss convention throughout: **positive loss = loss** (`L = −R`); engine outputs are positive decimals; the API converts them to **negative-return percentages** (`_to_loss_percent: -loss*100`).

## 7.1 Returns (`risk_engine/returns.py`)

- `compute_simple_returns`: `R_t = P_t/P_{t-1} − 1` (validates strictly positive prices; first element NaN).
- `compute_log_returns`: `r_t = ln(P_t/P_{t-1})`; `simple_to_log_requires R > −1`.
- Conversions and compounding: `ln(1+R)`, `expm1(r)`, `prod(1+R)−1` (tests verify `[+0.10, −0.10] → −0.01`).
- **Aggregation**: `compute_portfolio_return(annotation asset_returns, weights, missing_policy ∈ {raise, drop, ffill(limit 3)})` — always in simple-return space (`Σ w R`), with strict weight-normalisation/unity checks (tolerance 1e-4; 2-D weights allowed for time-varying paths, validated rows sum to 1).
- **Loss convention**: `compute_portfolio_loss = −portfolio_return` (verified by test `TestLossConventionAndDisplay`).

## 7.2 Volatility (`risk_engine/volatility.py`)

| Estimator | Formula as implemented |
|---|---|
| Rolling | `s_t = √[(1/(W−1)) Σ (r_{t-i} − r̄_t)²]` (`rolling(window).std(ddof=1)`), `× √252`; `lag` shifting prevents look-ahead |
| **EWMA (RiskMetrics)** | `σ²_t = λ σ²_{t-1} + (1−λ) r_t²`, **λ=0.94** default; seed = sample variance of first ≤30 obs; `demean=False` by default; the `lag=1` output is the one-step-ahead *predictive* estimate (verified step-wise by test) |
| **GARCH(1,1)** | `r_t = μ + ε_t`; `σ²_t = ω + α ε²_{t-1} + β σ²_{t-1}`; Gaussian QMLE; **fit via scipy SLSQP** with `α+β ≤ 0.9999` constraint, bounds α∈[1e-6,0.4], β∈[0.5,0.999]; T ≥ 30 required; returns μ, ω, α, β, persistence, unconditional vol `σ̄ = √(ω/(1−α−β))·√252`, log-likelihood, AIC/BIC, full conditional-vol path; `forecast_variance(h)` recursion `σ²_{t+h} = σ̄² + (α+β)^{h-1}(σ²_{t+1} − σ̄²)` |

## 7.3 VaR & ES (`risk_engine/var_calculator.py`)

Confidence levels: any α∈(0,1); defaults `(0.95, 0.99)`. History VaR is the **α-quantile of the loss series** `VaR_α = quantile(L, α)`. Historical ES is the **tail mean** of losses ≥ VaR (falls back to VaR if the tail is empty; ES ≥ VaR enforced). Parametric **Gaussian**: `z = Φ^{-1}(α)`; `VaR = −μ + σ·z`; `ES = −μ + σ·φ(z)/(1−α)` (verified analytically in tests). Parametric **Student-t**: `(ν, loc, scale)` fitted with `stats.t.fit` (N≥30, ν≥2.01); `VaR = −loc + scale·t^{-1}_ν(α)`; `ES = −loc + scale·f_t(t_q)/(1−α) · (ν + t_q²)/(ν−1)`. Time horizons: **no √H scaling** — multi-day risk comes from **FHS cumulative compounding** (below) or the input horizon itself; only √252 annualisation factors appear. Portfolio-level paths:

- `PortfolioRiskCalculator.calculate_portfolio_risk` — engine aggregation → per-level historical VaR/ES, per-asset reports, **diversification benefit** `max(0, Σ w_i VaR_i − VaR_p)` and its %.
- `PortfolioRiskCalculator.compute_rolling_risk(loses, window=250)` — strictly no look-ahead: the VaR/ES series at t uses the trailing window `[t−window, t)`; the series is what feeds the backtest (this is what "portfolio VaR backtesting" consumes).

## 7.4 Forecast interface (`risk_engine/forecast_interface.py`)

`RiskForecastInput` dataclass (`historical_returns`, `forecast_mean`, `residuals` (typed: out_of_sample/in_sample/historical_innovation), `volatility_forecast`, weights, horizon=20, provenance). Validation warnings (e.g., "mean forecast alone is NOT a predictive distribution", "in-sample residuals compromise integrity"). **`FilteredHistoricalSimulator`** (Barone-Adesi et al. style FHS; `num_simulations=5000, random_seed=42`): drift = `μ̂_{1:H}`; vol vector = `σ̂_{1:H}` (e.g., GARCH forecast) else historical σ; standardised residual pool `z = (residuals−mean)/σ`; bootstrap z* with replacement; per-path path equation `r_{t+h} = μ̂_{t+h} + σ̂_{t+h}·z*`; compounding `R_cum = ∏(1+r) − 1`, `L_cum = −R_cum`; VaR/ES computed on the **H-day cumulative loss** distribution (`method="filtered_historical"`). `is_calibrated` is **False** by design with a fixed disclaimer text; calibration must be verified through backtesting. Wired usage: `models/service.py` (the internal model layer) feeds TimesFM shrinkage drift + GARCH vol into FHS (5000 paths). The **web API never calls FHS**; risk_service's numbers are from the historical/parametric/GARCH/rolling backtest path only (disclosed via `methods[]` statuses).

## 7.5 Backtesting (`risk_engine/backtest.py`)

`VaRBacktester.evaluate(realized_losses, var_series, confidence, horizon=1, stride=1)`:

1. Hits: `I_t = 1[L_t > VaR_t]` (strictly greater); joint NaNs dropped; length mismatch → ValueError; `horizon>1 & stride<horizon` warning about `MA(H−1)` mechanical serial correlation.
2. **Kupiec POF**: `LR_uc = −2[ln L(p̂) − ln L(p)]` (binomial likelihood ratio on x exceptions over T), `p = 1−χ²₁.cdf(LR_uc)`.
3. **Christoffersen independence**: transition counts (T00/T01/T10/T11) on consecutive hits → Markov chain likelihood ratio, `p = 1−χ²₁.cdf(LR_ind)`; conditional coverage `LR_cc = LR_uc + LR_ind` with `df=2`; warns when `T11 == 0` (limited independence-test power).
4. **Basel traffic light**: exact zones at T=250 & α=0.99 (Green ≤4, Yellow 5–9, Red ≥10); otherwise the binomial-cumulative generalisation (`stats.binom.cdf(x−1, T, p)`: Green <0.95, Yellow <0.9999, Red beyond).

## 7.6 Result structure (`risk_engine/result.py`)

`RiskEngineResult(method, confidence_levels, metrics, provenance, data_type ("synthetic"|"real_market"), engine_version, calculation_timestamp UTC ISO, disclaimers, warnings)` — auto-injects a mandatory *synthetic-data disclaimer* when `data_type="synthetic"`, JSON-friendlies numbers (NaN/Inf→None, Series→list, DataFrames→records) and supports `to_json/from_json` roundtrips (tested).

## 7.7 What is exposed where (truth table)

| Capability | Engine module | Risk service (`/api/analysis/risk`) | Portfolio risk (`/api/portfolios/{id}/risk`) | Frontend |
|---|---|---|---|---|
| Historical VaR/ES 95/99 | var_calculator | computed | computed | KPIs + tables |
| Parametric Gaussian VaR/ES | var_calculator | computed (or `unavailable` + reason) | computed | Parametric card |
| Parametric Student-t VaR/ES | var_calculator | computed (optional) | computed | Parametric card |
| Rolling vol 20/60, EWMA λ=0.94, 252d realized | volatility | computed | computed | KPIs + rolling table |
| GARCH(1,1) fit + summary | volatility (from-scratch) | computed (`GarchSummary`) | computed | GARCH card |
| Rolling VaR/ES + Kupiec + Christoffersen + Basel | var_calculator + backtest | computed when ≥30 aligned obs | computed | Backtest card |
| FHS forecast-conditioned VaR/ES | forecast_interface | **not wired** (model layer internal) | not wired | unavailable |
| Return distribution summary | n/a (pandas in portfolio_service) | n/a | computed (30 bins, skew/kurtosis) | Reports section |
| Diversification summary | var_calculator (`calculate_portfolio_risk`) | n/a (asset-level only here) | computed | Reports |

---

# PART 8 — DATABASE AND BACKEND

## 8.1 Database

- **PostgreSQL (Neon)** for market prices via `postgresql+psycopg2://` (URL dialect-normalised from `postgres://` in `config/database.py::get_database_url`; `pool_pre_ping=True` for serverless reconnects; `NullPool` in config.database; `connect_timeout=10`).
- **SQLite fallbacks**: config.database builds an in-memory SQLite when no URL (safe imports); portfolio storage falls back to a persistent file `data/app_state.db` (warned, never silently).
- `PORTFOLIO_DATABASE_URL` isolates portfolio storage from DATABASE_URL (or points to the production PG; precedence: PORTFOLIO_DATABASE_URL → DATABASE_URL → SQLite file).
- **Schema creation** is two-track: `database/schema.sql` (5 price tables with `UNIQUE(ticker,date)`, indexes) executed idempotently by `initialize_database()` at ETL start; portfolio tables created by `PortfolioService.ensure_schema()` via `metadata.create_all` (portable Core, works for PG **and** SQLite). `database/migrations/` is reserved — **no Alembic is configured** despite requirements listing it.

### Schema diagram

```mermaid
erDiagram
    STOCK_PRICES { datetime id, varchar ticker, date date, float open, float high, float low, float close, float adj_close, bigint volume }  # noqa
    INDEX_PRICES     { datetime id, varchar ticker, date date, float open, ..., bigint volume }
    VOLATILITY_DATA  { id, ticker, date, open...volume }
    COMMODITY_PRICES { id, ticker, date, ... }
    FOREX_PRICES     { id, ticker, date, ... }
    PORTFOLIOS { int id PK, string name UNIQUE, string currency, float initial_capital, string allocation_mode, string inception_date, float cash_weight, bool is_default, datetimes }
    PORTFOLIO_HOLDINGS { int id PK, int portfolio_id FK-CASCADE, string symbol, float weight, float quantity, datetimes }
    PORTFOLIOS ||--o{ PORTFOLIO_HOLDINGS : "holds"
```

(5 price tables are independent; the only FK in the schema is portfolio_holdings.portfolio_id → portfolios.id ON DELETE CASCADE; portfolio symbol-per-portfolio is UNIQUE.)

## 8.2 FastAPI backend

- Entry: `api_server.py::create_app()` — FastAPI 1.0.0 metadata, `lifespan` startup (logs data coverage, seeds default portfolio, logs service statuses), **CORS** (`CORS_ORIGINS`, default localhost:5173 only, methods GET/POST/OPTIONS, credentials), exception handlers (`api/errors.py`), 6 routers → 17 routes.
- **Error contract**: everything non-2xx is `{"error": {"code", "message", "details"}}` with stable codes `invalid_request, asset_not_found, insufficient_data, model_not_available, service_unavailable, internal_error` (+ portfolio-specific `portfolio_not_found, portfolio_conflict`); validation errors 422 with sanitised details.
- **Service singleton layer**: market_data_service, model_service, regime_service, risk_service, portfolio_service, report_service, assistant_service.
- **Startup seeding**: the predefined portfolio is created on first use; no blocking model downloads.

## 8.3 API reference (all actual endpoints)

| Endpoint | Method | Purpose | Input | Output | Implementation status |
|---|---|---|---|---|---|
| `/api/health` | GET | Liveness + per-service readiness + model status | — | `HealthResponse` | Implemented; 200 even when degraded |
| `/api/readiness` | GET | Readiness checklist | — | `ReadinessResponse` | Implemented |
| `/api/assets` | GET | Authoritative asset universe + per-asset data audit | — | `AssetsResponse` | Implemented (503 if universe empty) |
| `/api/forecast/capabilities` | GET | Methods + static truthful availability + dataCoverage | — | `CapabilitiesResponse` | Implemented (503 on unavailable source) |
| `/api/forecast` | POST | Single-asset forecast path w/ optional bands & ground truth | `ForecastRequest` | `ForecastResponse{success,data}` | Implemented; 404/400/503/422 mappings |
| `/api/forecast/compare` | POST | Multi-model comparison (tail_holdout or forward) | `MultiModelCompareRequest` | `MultiModelComparisonResult` | Implemented; per-model not_available rows |
| `/api/analysis/regimes` | GET | HMM regime analytics (causal filter) | ?asset= | `RegimeAnalysisResponse` | Implemented (503 without v2 artifacts) |
| `/api/analysis/risk` | GET | Per-asset risk pack (VaR/ES, vol, GARCH, backtest) | ?asset= | `RiskAnalysisResponse` | Implemented |
| `/api/portfolios` | GET | List portfolios (auto-seed default) | — | `PortfolioListResponse` | Implemented |
| `/api/portfolios` | POST | Create portfolio | `PortfolioCreateRequest` | 201 `PortfolioResponse` | Implemented (409 dup name) |
| `/api/portfolios/{id}` | GET/PATCH/DELETE | Read / edit holdings / delete | body varies | `PortfolioResponse` etc. | Implemented (default not deletable → 400) |
| `/api/portfolios/{id}/analytics` | GET | Valuation, holdings, performance series | — | `PortfolioAnalyticsResponse` | Implemented (values never simulated) |
| `/api/portfolios/{id}/risk` | GET | Portfolio VaR/ES/vol/GARCH/backtest + diversification | — | `PortfolioRiskResponse` | Implemented |
| `/api/reports/{id}` | GET | Composed report (portfolio+risk+forecast+regime+comparison) | ?horizonDays∈[1,90] default 30 | `ReportResponse` | Implemented |
| `/api/assistant/chat` | POST | Grounded assistant (rules + optional Groq) | `AssistantChatRequest` | `AssistantChatResponse` | Implemented, retained internally (not workspace-linked) |

**Example request** (verified schema, `schemas/forecast.py`):

```json
POST /api/forecast
{
  "asset": "SPY",
  "historicalStart": "2023-10-01",
  "historicalEnd": "2025-10-01",
  "horizonDays": 30,
  "modelId": "timesfm-base",
  "includeConfidenceIntervals": true,
  "includeBacktestGroundTruth": false
}
```

**Example response** (verified shape): `{"success": true, "data": {"runId": "run_SPY_timesfm-base_…", "asset": "SPY", "modelId": "timesfm-base", "methodKind": "neural", "horizonDays": 30, "lastObservedValue": …, "forecastEndpoints"/"forecastPoints": [{"date": "…", "mean": …, "lower80": …, "upper80": …, "lower95": …}], "executionTimeMs": …, "warnings": []}}`.

**How frontend requests become results** — `client.ts.runForecast()` → `POST /api/forecast` → `api/forecast.py::run_forecast` → `services/model_service.ModelService.run_forecast` → (data: `market_data_service`; model: registered class or lazy `ModelManager`) → Pydantic schema → envelope. The identical chain applies for regimes/risk/portfolio/reports, with service functions composed without cross-service math.

---

# PART 9 — FRONTEND APPLICATION

Confirmed stack: **React 19.3.1**, TypeScript ~7.0.2, Vite 8.3.5, Vitest 5 + Testing Library 16, jsdom 27, oxlint 1.90 (`package.json`/`package-lock.json`). **No router** (App.tsx tab state), **no charting dependency** (hand-rolled SVG), **no query-cache library** (plain hooks + AbortController).

## 9.1 Architecture and state

- `App.tsx` loads health metadata on mount (`getAssets` + `getCapabilities` in parallel; failure → full-screen "Backend unavailable" with Retry), owns the active forecast configuration (asset, dates clamped to per-asset real coverage ± 2 years, horizonDays default 30, model preference order), the active portfolio id and the active workspace tab.
- State per workspace: local `useState/useEffect/useCallback/useMemo` with **abort-on-supersede** patterns for every reload; each workspace has independent loading/empty/error/retry panels.
- `api/client.ts`: base URL from `VITE_API_BASE_URL` (default `:8000`), 20 s timeout via `AbortController`, persistent `localStorage` override (`quant_backend_url`) managed by `SettingsModal`, transport-level `network_error`/`timeout`/`invalid_json` handling and the error-envelope parser. Pure "backend-only" client confirmed by tests (no fixtures outside `src/test/`, no Math.random in runtime).

## 9.2 Workspaces

| Workspace | What the user sees | API calls | Key rendered content |
|---|---|---|---|
| **1. Portfolio** | Portfolio selector + KPI strip (market value, total return, annualised return/vol, max DD, cash), full-width SVG value chart, holdings table, warnings, create/edit dialog with live allocated % and validation | `listPortfolios`, `getPortfolioAnalytics`, `create/update/deletePortfolio` | $0.00 *never* rendered on valuation failure (test-asserted); chart shows last 1,000 points when truncated |
| **2. Research** | Editorial masthead, regime-at-origin chip, config panel (asset, origin T₀ date presets, horizon 7/14/30/60/90, model select with statuses), forecast chart, summary tiles, technical audit card | `runForecast` (single), asset info from `props` | ForecastChart draws history, T₀ divider, forecast path, 80/95 bands, optional dashed ground-truth overlay, crosshair tooltip; SIMULATED badge only for backend-flagged output |
| **3. Models** | Capability cards grid (status, description, availabilityNote, horizons), comparison controls, trajectory overlay chart, evaluation table (MAE/RMSE/MAPE/directional accuracy, realized-vol labelled "measured, not forecast") | `compareModels` (asset, dates, horizon 7–60, held-out tail or forward) | unavailable models get their own row and reason; metrics only when observed prices exist |
| **4. Regimes & Risk** | HMM panel (current regime chip, posterior bars, transition matrix, timeline spans strip) + risk panel (KPI tiles, conventions strip, parametric/GARCH/backtest cards, drawdown under-water chart, rolling vol table) | `getRegimeAnalysis`, `getRiskAnalysis` (parallel, independent errors) | risk values in negative-return % per the backend conventions block |
| **5. Reports** | Composed report with 7 numbered sections, Regenerate + horizon selector, provenance/warnings/limitations, **Export CSV** (`toCsv`, Blob download) and **Print/Save as PDF** (`window.print()`) | `getReport(portfolioId, horizonDays)` | CSV only exports real values; unavailable rows stay empty (test-asserted) |

## 9.3 Real Mode and fixtures

`src/test/fixtures.ts` + `src/test/backend.ts` are **test-only** (vitest); `backend.ts` stubs `fetch` with route matching for component/client tests, including offline (`installOfflineBackend`) and `model_not_available` (503) paths. The client comments and tests assert: **no demo mode, no synthetic fallback**; `VITE_DATA_MODE` in `.env.example` is vestigial (never read). Unavailable services must display the backend's message; tests pin exact loading strings ("COMPUTING HMM FILTERED POSTERIORS", "COMPUTING RISK ENGINE METRICS").

---

# PART 10 — REPORT GENERATION

`services/report_service.py::ReportService.build(portfolio_id, horizon_days=30)` composes — using the same service functions the workspaces call — a single `ReportDocument`:

1. **Portfolio overview / allocation** — analysis KPIs and holdings table (mandatory; failure aborts the report).
2. **Risk metrics** — portfolio risk block (VaR/ES/parametric/GARCH/backtest/distribution/diversification) or `riskUnavailableReason`.
3. **Forecast summary** — focus asset (largest market-value holding) over a 2-year window; preferred model chain timesfm-base → primary fallback; explicit `fallbackReason` when TimesFM is unavailable and the request didn't pin a model (explicit pins are never substituted).
4. **Market regime** — currentRegime, confidence, probabilities, duration, modelVersion, trainingPeriod, dataTimestamp.
5. **Model comparison** — ≤4 models, `tail_holdout` evaluation; per-row status and metrics or reason.
6. **Provenance** — dataSource, asOf, staleness, databaseConfigured, counts, market-data warnings.
7. **Warnings & limitations** — merged warnings + four fixed disclaimers (no investment advice; forecasts are projections; HMM descriptive; VaR/ES are 1-day historical thresholds) + contextual notes.

**Export**: the frontend provides CSV export (`toCsv` builds Section/Field/Value/Unit rows; Blob + anchor download; `{reportId}.csv`) and Print-as-PDF (`window.print()`). Reports are **not persisted server-side** — each request recomposes them (`reportId` embeds the portfolio id and epoch timestamp). No external LLM is involved; the retained `/api/assistant/chat` is a separate grounded-text path (optional Groq), not part of the report.

---

# PART 11 — COMPLETE TECHNOLOGY STACK

Versions verified from the installed environment (`pip show`), `package-lock.json`, and `requirements.txt` (which pins only lower bounds).

| Technology | Version | Purpose | Where used |
|---|---|---|---|
| Python | 3.12+ (README) | backend language | all backend |
| timesfm | **3.0.2** (installed) | foundation forecasting model | models/model_manager, service |
| google/timesfm-2.5-200m-pytorch | (checkpoint) | TimesFM 2.5 200M weights (required for neural path) | lazy-loaded ModelManager |
| torch | ≥2.0 (installed 2.x) | deep-learning backend for TimesFM | model layer, live_model tests |
| peft | 0.21.2 installed | LoRA research adapters (inactive in prod) | expert_loader, research only |
| transformers | 5.21.0 installed | HF ecosystem dependency | model layer |
| hmmlearn | ≥0.3 | GaussianHMM | regime_detection, models/regime |
| scikit-learn | ≥1.3 | StandardScaler, GaussianMixture | feature_engineering, regime_detection |
| pandas / numpy | ≥2.0 / ≥1.24 | data + numerics | everywhere |
| scipy | ≥1.11 | SLSQP GARCH, t/N distributions, chi² tests | risk_engine, backtest |
| sqlalchemy | >=2.0,<3.0 | Core tables + engines | config/database, database/*, portfolio_service |
| psycopg2-binary | ≥2.9 | Postgres driver | DATABASE_URL |
| yfinance | ≥0.2.40 | market data fetch | etl, seed script |
| tenacity | ≥8.0 | retries | etl/_fetcher |
| pyarrow | ≥14.0 | Parquet IO | data snapshot, feature-engineering |
| joblib | ≥1.3 | scaler/HMM persistence | regime artifacts |
| pydantic / pydantic-settings | ≥2.0 / ≥2.0 | schemas + settings | api/*, config |
| python-dotenv | ≥1.0 | .env loading | settings |
| FastAPI | ≥0.110 | REST framework | api_server |
| uvicorn | ≥0.28 | ASGI server | run backend |
| pytest | ≥8.0 | backend tests | tests/ |
| httpx | ≥0.27 | TestClient transport, e2e script | tests, scripts |
| React / React-DOM | 19.3.1 | UI | frontend |
| TypeScript | ~7.0.2 | type-safe client | frontend |
| Vite | 8.3.5 (+ plugin-react 6.1.2) | dev/build | frontend |
| Vitest / RTL / jsdom | 5.0.5 / 16.3.3 / 27.4.0 | frontend tests | frontend/src/*.test.* |
| oxlint | 1.90 | lint | frontend |
| lucide-react | 1.62.0 | declared, **unused** | — |
| Charting | none (custom SVG) | all charts | ForecastChart etc. |
| Alembic | listed in requirements, **not configured** | migrations (reserved) | — |
| Groq SDK (optional Python pkg) | not in requirements | assistant LLM path (optional) | assistant_service |

---

# PART 12 — TESTING AND VALIDATION

## 12.1 Backend (pytest)

- `pytest.ini`: `testpaths=tests`; default run excludes `live_model` and `database` markers (`addopts = -m "not live_model and not database"`); `conftest.py` pins `MARKET_DATA_SOURCE=local`, `MODEL_LOADING_ENABLED=false` and a temp SQLite `PORTFOLIO_DATABASE_URL`, making the suite **fully offline and deterministic**.
- Recorded run (INTEGRATION_AUDIT.md): **126 passed, 17 deselected (live_model)** at that audit date; the suite has since grown: current static count = **144 default-selected tests** (6 root unit + 51 api + 48 risk_engine + 39 services) plus 17 `live_model` + 5 `database` opt-in. (Rerun locally with `python -m pytest` for the live count.)

| Category | Files (count) | Tests | Evidence |
|---|---|---|---|
| Root unit | test_data_validator (6) + live_model: test_model_manager (10), test_model_service (3), test_regime_service (4) | 6 default + 17 deselected | pytest.ini markers |
| API integration (TestClient) | health, capabilities, compare (incl. metrics), CORS/serialization, error contract, forecast (incl. contract), portfolio, regimes (incl. contract), risk, assistant | 51 | tests/api/* |
| Risk engine unit | returns, volatility, var_calculator, backtest, forecast_interface, result | **48** | tests/risk_engine/* |
| Services unit | market_data_service (8), model_service (7, with FakeModelManager), portfolio_service (15, real SQLite), regime_service (3, filter-equivalence), risk_service (6) | 39 | tests/services/* |
| Integration (opt-in, `-m database`) | test_live_database: 5 checks incl. portfolio persistence round-trip | 5 | needs DATABASE_URL |
| Live model (opt-in, `-m live_model`) | base ModelManager init/inference; condition risks (5000 paths) | 17 | needs torch + checkpoint |
| E2E script | `scripts/e2e_workflow.py` — 12 steps, exit 1 on failure | manual | against running backend |
| Live-verification script | `scripts/verify_live.py` — ~50 assertions incl. "0/50" regression checks | manual | against running backend |

**What key tests validate (selection)**

- `test_portfolio_service`: valuation math **independently recomputed** from the shipped parquet (buy-the-numbers check), VaR/ES sign & ordering conventions, parametric consistency with `norm.ppf`, default-portfolio seeding idempotency and GLD-substitution disclosure.
- `test_regime_service`: vectorised forward filter == reference recursion (atol 1e-10), features use only trailing windows, analysis causality and 2,000-observation cap.
- `test_regime_contract`: `isLeakageFree`, `modelVersion`, `trainingPeriod` provenance; timeline derived from observations (not hard-coded); engine-unavailable → 503.
- `test_model_service`: baselines horizon-exact and finite; adversarial model outputs (wrong length / non-finite) rejected; capabilities only mark TimesFM available when loaded; neural requests → explicit 503 when loading disabled; simulation requires explicit opt-in.
- `test_error_contract`: one envelope everywhere (404/422/400/503 paths incl. unknown endpoint).
- `test_risk_service`: VaR/ES matches engine on synthetic returns; conventions explicit; missing rolling windows appear as NULL not zeros; method statuses truthful.

## 12.2 Frontend (Vitest)

| File | Focus |
|---|---|
| `App.test.tsx` | loading strings, tab presence, absence of "demo"/"copilot" |
| `api/client.test.ts` | base-URL/timeout/override handling, envelope parsing, `model_not_available` propagation, empty-envelope rejection, "never substitutes synthetic values when the backend fails" |
| `PortfolioWorkspace.test.tsx` | valuation rendering, offline error, >100% validation blocking, weights persisted as fractions, create flow |
| `ReportsWorkspace.test.tsx` | real values rendered, unavailable reasons (never 0.00%), offline error, CSV row content |

No aggregated frontend count is committed in this checkout (run `npm run test` to produce one; the prior build passed with tsc + vite + vitest per INTEGRATION_AUDIT).

---

# PART 13 — RESULTS AND PERFORMANCE

Only sourced numbers below.

| # | Metric | Value | Dataset / period | Source | Split |
|---|---|---|---|---|---|
| R1 | Base TimesFM cum MAE | 0.06469 (6.47%) | 258 windows, 2024-01-02→2026-03-02 | evaluation/research_metrics_v2.json | out-of-sample test |
| R2 | Shrunk α=0.1 cum MAE | **0.05472 (5.47%)** | same | SHRINKAGE_RESULTS.csv row α=0.1 | locked test |
| R3 | Zero baseline cum MAE | 0.05486 (5.49%) | same | research_metrics_v2.json | test |
| R4 | Hist-mean cum MAE | 0.05665 (5.67%) | same | research_metrics_v2.json | test |
| R5 | DirAcc (TimesFM/Shrunk) | 56.15% (test, locked α grid), CI 48.5–62.8% (block bootstrap B=6) | 260 windows | FINAL_EVALUATION.md / SHRINKAGE_VERIFICATION.md | test |
| R6 | α=0.1 vs Zero significance | t=−0.507, p=0.613; bootstrap CIs span 0 (B∈{2,4,6}) | 260 windows | SHRINKAGE_VERIFICATION.md | test |
| R7 | α* selection | α=0.1 on validation (val MAE 0.06171 / 6.17%) | 385 windows 2021–2023 | FINAL_EVALUATION.md | validation |
| R8 | Predictor↔GT correlation | −0.086 (condition to beat zero: ρ>0.293) | 260 windows | diagnostics_metrics.json | test |
| R9 | Residual normality | JB p≈1.1e-6, skew −0.45, kurt 1.31; \|resid\| lag-1 autocorr 0.241 | 260 windows | diagnostics_metrics.json | test |
| R10 | Raw General (α=1.0) worst subgroup | Stress_Period MAE 0.1027 vs Calm 0.0513 | 260 windows | diagnostics_metrics.json | test |
| R11 | v1 HMM BIC selection | n=6 best: BIC −28077.09, LL 15040.81 (candidates 3,4,5,6) | 3,575 windows (leaky full history) | models/regime/model_selection_report.json | training (v1) |
| R12 | v2 HMM split sizes | train 2,691 / val 481 / test 403 windows | 2004-05-31→2020-12-29 / →2023-12-29 / →2026-07-13 | models/regime/regime_metadata_v2.json | splits |
| R13 | v2 state stats | see Part 6.3 table (e.g., Crisis state: 12.7% train freq, 6.90 avg vol, DD −39.3%) | train split | regime_statistics_v2.json | artifacts |
| R14 | Engine demo (synthetic) | hist VaR95 2.67%, ES95 3.33%, VaR99 3.59%, ES99 3.97%, GARCH unconditional 24.1%, FHS 20d VaR95 12.2%, backtest 14/250 exceptions, Kupiec p 0.669, Basel GREEN | synthetic 500-day 3-asset portfolio | risk_engine/example_output.json | synthetic demo |
| R15 | Suite size | 144 default-selected backend tests present; recorded run 126 passed / 17 deselected at audit date | — | INTEGRATION_AUDIT.md + test inventory | tests |
| R16 | Integration verification | "verifications passed 50/50" claims in the INTEGRATION_AUDIT | running backend | scripts/verify_live.py | live |
| R17 | E2E workflow | 12-step live workflow; WorkflowError on any check failure | running backend | scripts/e2e_workflow.py | live |

**Runtime/performance measurements available:** per-request `executionTimeMs` in every ForecastResult; bounding constants (GARCH ≤2,500 obs, rolling VaR ≤750, regime ≤2,000, series 1,000/180 points) documented in service code; a 54 s `import services.model_service` regression is cited (and fixed by lazy loading) in INTEGRATION_AUDIT.md. No formal throughput benchmarks exist.

**Do NOT cite as results:** anything from `MockTimesFMExpert` (removed), the α=0.2 claim from REPORT.md (flagged in FINAL_EVALUATION.md as test-set snooping; corrected α*=0.1), or any of the "MoE routing helps" — the opposite conclusion ("REJECTED") is recorded in FINAL_EVALUATION.md.

---

# PART 14 — IMPORTANT ENGINEERING DECISIONS

1. **TimesFM as the neural method.** A pretrained 200M model gives zero-shot daily-forecasting without a training loop in the repo; the honest capability contract means neural inference is an *upgrade* over baselines rather than a hard dependency (works offline as baselines; 503 otherwise).
2. **HMM (not GMM) for regimes.** hmmlearn GaussianHMM captured transitional dynamics; a GMM alternative exists (`gmm_model.py`) but was never shipped as an artifact. BIC state selection was used at v1 (3–6 candidates); v2 fixed n=4 for interpretability (Bull/Bear/Crisis aggregation).
3. **Risk Engine as a separate package.** A dependency-light (numpy/scipy) library with its own 48-test suite, unified loss convention and JSON-ready result schema — independently unit-testable and reusable by both the asset and portfolio services and (offline) by the model layer's FHS.
4. **MoE/LoRA retained but inactive at runtime.** Router (`models/router.py`) + experts (`models/expert_loader.py`) + adapter research surface exist and worked at research time (smoke test, `INFERENCE_INTEGRATION_REPORT.md`), but the evaluation (260 windows) concluded routing **adds error** (General ≥ MoE, p<0.001; experts never beat General even in their own regimes) — so the API path hardwires `use_adapter=False`, provenance states `moe_routing_active: false`, and `verify_live.py` asserts no MoE leftovers appear in the UI contract.
5. **Fail-truthful availability.** `MODEL_LOADING_ENABLED` gates a lazy model load; without weights the neural request is `503 model_not_available`, simulation is opt-in and labelled; frontend tests enforce "no synthetic substitution". *(Confirmed by code + tests.)*
6. **Real Mode is default.** The documents chronicle removing the earlier mock API layer (`AUDIT_REPORT_CURRENT.md` → INTEGRATION_AUDIT) in favour of services backed by real artifacts and the parquet/PG data layer, with `environment: live` in capabilities.
7. **Snapshot vs per-request fetching.** Data flows through script-seeded datasets/DB only; APIs are deterministic and offline-testable — the trade-off is staleness, surfaced via `isStale`.
8. **Why some things were not finished.** Alembic migrations, frontend URL routing, Sharpe/Sortino metrics, model-quantile bands and server-side report caching were deliberately left as future work (or recorded as roadmap), not silently claimed.

**Classification note:** items 1–3 are directly code-evidenced; item 4 mixes code evidence with the documented evaluation history; items 5–8 are architectural interpretations consistent with the audit trail.

---

# PART 15 — LIMITATIONS AND FUTURE WORK

## 15.1 Confirmed limitations (in code / artifacts)

- **Static dataset.** Served prices are a historical snapshot (default seed window; `isStale` after 7 days); the parquet's default seed window is 2020-01-01→2024-04-01 while the post-service validation adds later data for some assets — per-asset `historicalEnd` varies and is always disclosed via `/api/assets`.
- **Gaussian forecast bands.** The API's 80/95% bands use normal-theory volatility multiples (±1.282σ√t / ±1.960σ√t), not TimesFM native quantiles (discarded in `model_manager.forecast`) and ignore fat tails (skew −0.45, kurt 1.31 measured).
- **HMM proxy features.** `vix_percentile` is a clipped vol/0.50 proxy; `cross_asset_corr` is a constant 0.5; v2 `startprob` is degenerate; posteriors can saturate (low-information detection exists); trained period (2004→2020) is older than the served period (documented as out-of-sample warning).
- **Prediction-driven MoE rejected** — routing research artifacts persist but are intentionally dormant (no routed inference in prod).
- **No `arch` delegation** in risk_engine (module docstring mentions it; the GARCH is from-scratch SLSQP only). No √H-scaled multi-day VaR (H-day risk via FHS compounding only). ES-calibration flag is hard-coded False.
- **No trainer in-repo.** `training/` ships data-serving only; adapter training happened offline; `adapters/*.safetensors` and `LOAD_LORA_ADAPTERS` exist for research.
- **Portfolio:** no rebalancing, no Sharpe/Sortino, no transaction costs/tax, cash at 0%, inception-clamped histories, warnings for stale carries.
- **API:** single-process (no horizontal scaling story), CORS pinned to one dev origin set (no config file override beyond env), no pagination on asset lists, 50-observation disclosure floors for health.
- **Database:** no Alembic (schema managed idempotently), no stored analytics materialised for long histories beyond caps, price tables not in the SQLAlchemy metadata.
- **Frontend:** no URL routing/deep-linking; no virtualized large-table rendering (sampling used for rolling tables).
- **Deployment:** no Docker/k8s/cloud delivery in the repo (local dev only; `scripts/start_servers.py` orchestrates local servers).
- **Security note:** `scripts/start_servers.py` hardcodes a Neon `DATABASE_URL` (credential in code) — flagged during this documentation review as a repo-hygiene issue to fix before external release (reproduce locally; `.env.example` itself contains no secrets).

## 15.2 Known bugs / open issues

- `lucide-react` is declared but unused (icons are unicode) — dead dependency.
- `VITE_DATA_MODE` in frontend `.env.example` is never read — misleading leftover.
- `risk_engine/volatility.py` module docstring text about `arch` delegation and an `r_{t-1}²` EWMA variant does not literally match code (code is self-consistent and tested; docs only).
- README of the old ETL (`README.md` intro part 1) still describes a Module-1 state (Indian tickers remain in settings defaults for ETF/vol/comm/forex lists that are not part of the served catalogue).

## 15.3 Future improvements

Roadmap-level (from INTEGRATION_AUDIT and engineering analysis): upgrade to an √H/compound multi-horizon VaR surface; consume TimesFM native quantile heads (+ verify `fix_quantile_crossing`); extend FHS into the API as a first-class method with a calibration gate; Alembic migrations; streaming/live data feed + scheduler; depth-2 frontend routing; optimizations for large-series rendering; replace hardcoded credentials in dev scripts; multi-node deployment recipe (Docker compose) and mobile-responsive polish.

---

# PART 16 — PROJECT EXECUTION GUIDE

*All commands are from the paths shown; nothing here exposes secrets (placeholders only in `.env.example`).*

## Backend (quant-risk-forecast/)

```powershell
# 1) Environment
python -m venv .venv
.\.venv\Scripts\activate            # Windows
pip install -r requirements.txt

# 2) Configure (optional — all defaults work offline from the parquet snapshot)
Copy-Item .env.example .env
#   DATABASE_URL=postgresql+psycopg2://user:password@host/db?sslmode=require   # optional
#   MARKET_DATA_SOURCE=auto | local
#   MODEL_LOADING_ENABLED=true    # default; set false to force explicit 503 on neural
#   CORS_ORIGINS=http://localhost:5173
#   PORTFOLIO_DATABASE_URL=sqlite:///./data/portfolio_test.db   # isolates storage

# 3) (Optional) Full DB roundtrip via ETL into prepared Neon DB
python main.py                       # fetch → validate → transform → UPSERT to Postgres

# 4) Start backend
uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
```

## Data snapshot (offline source)

```powershell
python scripts/seed_market_data.py --validate-only   # validate & print coverage
python scripts/seed_market_data.py                   # (re)build data/market_data.parquet
```

## Frontend (Industry-Project/frontend/)

```powershell
npm install
Copy-Item .env.example .env.local     # VITE_API_BASE_URL=http://localhost:8000
npm run dev                           # → http://localhost:5173
npm run test / npm run build / npm run lint
```

## Tests

```powershell
python -m pytest                    # offline default suite
python -m pytest -m live_model      # real TimesFM (torch + checkpoint needed)
python -m pytest -m database        # real PostgreSQL (DATABASE_URL needed)
python scripts/e2e_workflow.py --base-url http://127.0.0.0.1:8000   # 12-step live E2E
python scripts/verify_live.py       # ~50 live assertions
python risk_engine/example.py       # synthetic integrated demo → example_output.json
```

**External artifacts for neural inference:** `google/timesfm-2.5-200m-pytorch` (downloaded by HF hub on first neural request, or via `BASE_MODEL_PATH` to a local folder). Without it, everything still works except `timesfm-base` forecasting (explicit 503). HMM artifacts (v2) and the Risk Engine are fully self-contained in the repo.

## Quick smoke route (demo-ready checklist)

`GET /api/health` → `GET /api/assets` → `POST /api/forecast` (`zero-baseline`) with `MODEL_LOADING_ENABLED=false` if the GPU/network models isn't ready → `GET /api/portfolios` (seeded default) → `GET /api/analysis/regimes?asset=SPY` → `GET /api/analysis/risk?asset=SPY` → open the dashboard workspaces in order.

---

# PART 17 — PRESENTATION AND VIVA PREPARATION

## A. Project in one minute

"Quant Risk Forecast is a full-stack financial analytics platform. FastAPI + React, with a PostgreSQL/Parquet market-data layer, a TimesFM foundation model (2.5-200M) for multi-asset forecasting plus honest baselines, a leakage-free 4-state Gaussian HMM delivering real-time regime probabilities via causal forward filtering, and a from-scratch risk engine producing historical/parametric VaR & ES, EWMA/GARCH volatility, Kupiec/Christoffersen backtests and Basel traffic-light zoning — for both single assets and user-defined portfolios. Everything runs through one truth contract: if a capability or data source is unavailable, the system tells you instead of faking it; 144 offline backend tests plus live opt-in suites and a 50-check verification script back the implementation."

## B. Project in five minutes

- **Problem** (30 s): integrate forecasting, regime awareness and tail-risk management into one inspectable application instead of scattered notebooks.
- **Architecture** (60 s): yfinance → validate/transform → PostgreSQL & Parquet → service layer over data → API schemas → React dashboard (diagram Part 3.1).
- **Data** (30 s): daily OHLCV/adj-close for ~20 served assets (equities, ETFs, indices, VIX, crypto, commodities, forex in ETL), per-asset quality audits, no imputation ever, 7-day staleness flag.
- **TimesFM** (75 s): foundation model; 120-return context, point forecasts; baselines & shrinkage α*=0.1 for unavailability-safe comparison; measured 20-day accuracies and the correlation finding (ρ=−0.086 → near-collinear forecasts; directional accuracy 56% with CI ~49–63%).
- **HMM** (75 s): 7 features per trailing 20-day window, 4 Gaussian states trained leakage-free (2004–2020), causal forward filter, Bull/Bear/Crisis aggregation with probabilities and transition matrix; disclose the two proxy features.
- **Risk Engine** (75 s): L=−R convention; historical + parametric VaR/ES; EWMA and from-scratch GARCH(1,1); rolling no-look-ahead VaR; Kupiec/Christoffersen tests; Basel zones; FHS available as an engine module.
- **Portfolio** (45 s): weight/quantity portfolios, adjusted-close inception sizing, valuation/perf/diversification, and portfolio-level risk with distribution summary.
- **Results & honesty** (30 s): measured metrics from evaluation files (Part 13); MoE routing tested and rejected; shrinkage α corrected by clean methodology.

## C. Recommended 12–15 slide structure

| # | Slide | Key points | Visual/evidence |
|---|---|---|---|
| 1 | Title & tagline | Project name, team, scope | Logo/masthead screenshot |
| 2 | Problem & objectives | Forecasting + regimes + risk in one app | Bullet list |
| 3 | System architecture | Layered diagram, fail-truthful design | Mermaid Part 3.1 |
| 4 | Data pipeline | yfinance ETL, validation rules, provenance | Part 4 table + /api/assets screenshot |
| 5 | TimesFM forecasting | Checkpoint, context/horizon logic, bands | ForecastChart screenshot (+ actualPoints overlay) |
| 6 | Baselines & honest comparison | 4 methods, capability statuses | ModelsWorkspace screenshot |
| 7 | Evaluation results | Metrics table (R1–R7), DA CI | research_metrics_v2 excerpt + PLOTS |
| 8 | HMM regimes | States, features, causal filter | RegimesRiskWorkspace screenshot |
| 9 | HMM evidence | Transition matrix + state stats (R12–R13) | regime_statistics_v2 table |
| 10 | Risk engine | VaR/ES formulas, GARCH, backtests | risk_engine README diagram + example JSON rows |
| 11 | Basel backtesting | Kupiec p, Christoffersen, traffic light | /api/analysis/risk screenshot |
| 12 | Portfolios | CRUD, valuation math, diversification | PortfolioWorkspace screenshot |
| 13 | Reports & provenance | Composition + CSV export | ReportsWorkspace screenshot |
| 14 | Testing & quality | 144-test suite, error-contract test, frontend tests | pytest output / verify_live RESULT line |
| 15 | Limitations & future work | Parts 15 categories | Bullet list |

## D. Viva questions (30+ with grounded answers)

1. **Why TimesFM and not an ARIMA/GARCH?** — TimesFM is a pretrained patch-decoder that forecasts in-context (zero-shot), no asset-specific fitting; we DID implement GARCH — inside the risk engine for volatility, not as the mean forecaster.
2. **Why is TimesFM output called "drift"?** — We forecast *returns* and compound them to prices; the horizon-mean return is the drift term fed to FHS in the risk-engine path.
3. **How many parameters does TimesFM 2.5-200M have?** — 200M class checkpoint (≈231.3M parameters measured in INFERENCE_INTEGRATION_REPORT.md, d_model 1280, 20 layers).
4. **Where do the API's 80/95 bands come from?** — Gaussian +-1.282σ√t and 1.960σ√t with σ = historical context-return std (not native model quantiles — disclosed limitation).
5. **Why is SUM-aggregation done in simple-return space?** — log returns are additive over time only; cross-sectionally they are not linearly additive, so portfolio aggregation uses simple returns (`risk_engine/returns.py` docstring "critical econometric rule").
6. **Explain EWMA volatility.** — σ²_t = λσ²_{t-1} + (1−λ)r²_t with λ=0.94 (RiskMetrics); implemented from scratch and unit-tested step-by-step.
7. **How is GARCH fitted?** — SLSQP MLE of Gaussian QMLE with α+β ≤ 0.9999 constraint, bounds on α/β, T≥30; returns μ, ω, α, β, persistence, unconditional vol, LL/AIC/BIC.
8. **Historical vs parametric VaR difference?** — empirical α-quantile of losses vs distributional formula (normal: −μ+σΦ⁻¹(α); t via fitted ν/scale). Engine reports both; API marks unavailable ones.
9. **Why ES over VaR?** — ES is the tail mean beyond VaR (coherent, sub-additive); our engine reports ES ≥ VaR normalized by the confidence level.
10. **How is backtesting performed?** — rolling no-look-ahead VaR (250 window) vs realized losses → hit sequence → Kupiec LR on exception rate, Christoffersen independence on consecutive-hit transitions, Basel traffic light (Green ≤4 exceptions @ T=250, α=0.99).
11. **What did the backtest conclude in the demo?** — synthetic demo: 14/250 exceptions, Kupiec p=0.669, GREEN (risk_engine/example_output.json).
12. **What data-level leakage did you watch for?** — scaler fitted train-only, VIX reference from training only, chronological val/test, frozen-tail trims, forward-filter inference never uses future data; HMM `isLeakageFree` asserted by tests.
13. **Why 4 HMM states?** — interpretability: Low-Vol Bull / Baseline Drift / Correction / Crisis, aggregated to Bull/Bear/Crisis (state 0+2→Bull, 1→Bear, 3→Crisis).
14. **Why causal filtering instead of forcast?** — Viterbi (argmax smoothing) uses future data; today's probability must be P(S_t|X_{1:t}); we did a log-space forward recursion, verified against the reference implementation at atol 1e-10.
15. **What is the transition matrix actually used?** — v2 4-state learned by Baum-Welch, collapsed to 3×3 by averaging row-normalised blocks.
16. **How are the regime labels assigned?** — states are ordered by mean volatility ascending; fixed economic labels assigned to that order (not by return thresholds); documented in regime_statistics_v2.json economic_labels.
17. **How does the API prevent a hard regime label on a probability artifact?** — no argmax-only output: posteriors per state (4) plus aggregated (3) are returned with confidence; warnings flag posterior saturation.
18. **What is an unavailable method?** — the risk service's method status contract: every listed technique is `computed` or `unavailable` with a reason (e.g., Student-t needs ≥30 obs).
19. **How is the portfolio sized?** — q_i = capital × w_i / adjusted price at inception; cash = remainder; no rebalancing (disclosed).
20. **Portfolio returns equal w'R?** — For buy-and-hold weights drift; the service computes returns from the value series (drifting weights equivalent).
21. **Why adjusted closes?** — proper total-return basis for valuations (display shows raw close); returnBasis is surfaced.
22. **Diversification math.** — weighted average standalone VaR vs portfolio VaR (engine) plus % benefit; also Herfindahl index and average pairwise correlation.
23. **What happens when a neural model isn't loaded?** — 503 model_not_available, no silent substitute; simulation requires explicit allowSimulatedFallback and returns isSimulated=true.
24. **Database design?** — 5 price tables (UNIQUE(ticker,date)) idempotent DDL; portfolios/holdings with FK-CASCADE; no full ORM relationship graph (Core-level FKs only); no Alembic configured.
25. **API error contract?** — {"error":{code,message,details}}; 6-8 stable codes; 422s sanitised; portfolio storage outage exposed as service unavailability.
26. **Frontend worst(test)?** — assert `$0.00` never appears on valuation failure; unavailable == backend message; SIMULATED badge only for backend-flagged output.
27. **Why no chart library?** — custom SVG lets us style bands/origin-mapping precisely and keep the bundle minimal (editorial aesthetic).
28. **What test evidence exists offline?** — 144 default-selected backend tests (unit+integration), frontend Vitest suites; live markers opt-in; recorded suite run of 126 passed in the audit, suite since appended.
29. **Is anything hard-coded/faked at runtime?** — MoE/LoRA residuals are research-only, test-double is strictly opt-in; no mock mode in the client (verified by importing fixtures only into tests).
30. **Biggest overall caveat of the system?** — snapshot data (may be stale, disclosed), Gaussian bands vs fat tails, HMM out-of-sample with proxy features, and the honest negative results around MoE & shrinkage significance (all documented).

## E. Important formulas (as implemented)

| Name | Formula | Variables | Used in |
|---|---|---|---|
| Simple return | R_t = P_t/P_{t-1} − 1 | prices | Returns module; model context |
| Log return | r_t = ln(P_t/P_{t-1}) | prices | Returns module |
| Cumulative return | R_{0,T} = ∏(1+R_t) − 1 | returns | price-path building (timeseries→prices) |
| Value series | V_t = cash + Σ q_i P_{i,t} | shares, price@t | portfolio valuation |
| Portfolio return (engine) | R_{p,t} = Σ_i w_{i,t−1} R_{i,t} | weights, asset returns | `compute_portfolio_return` (daily-rebalance weights) |
| Loss | L_t = −R_t | return | all risk modules |
| Rolling vol | σ_t = √[(1/(W−1)) Σ r_i² − …] (ddof=1) × √252 | returns, window | risk_service, portfolio_service |
| EWMA vol | σ²_t = λσ²_{t-1} + (1−λ)r²_t, λ=0.94 | returns | RiskMetrics vol |
| GARCH(1,1) | σ²_t = ω + αε²_{t-1} + βσ²_{t-1}; σ̄² = ω/(1−α−β) | μ residuals | conditional vol |
| Multi-step GARCH | σ²_{t+h} = σ̄² + (α+β)^{h} (σ²_{t+1} − σ̄²) | — | FHS vol vector |
| Historical VaR | VaR_α = Quantile(L, α) | losses | engine |
| Historical ES | ES_α = Mean{L : L ≥ VaR_α} (ES ≥ VaR) | losses | engine |
| Gaussian VaR/ES | VaR = −μ + σz; ES = −μ + σφ(z)/(1−α), z=Φ⁻¹(α) | returns | parametric block |
| Student-t VaR/ES | VaR = −loc + scale·t⁻¹_ν(α); ES = −loc + scale·f_t(t_q)/(1−α)·(ν+t_q²)/(ν−1) | fitted params | engine |
| FHS path | r_{t+h} = μ̂_{t+h} + σ̂_{t+h} z* ; R_cum = ∏(1+r) − 1 | drift, vol, bootstrapped z | forecast_interface |
| Diversification benefit | max(0, Σw·VaR_i − VaR_p) | per-asset and portfolio VaR | portfolio risk |
| Herfindahl | HHI = Σ w_i² | weights | portfolio risk |
| Kupiec LR | LR_uc = −2[(T−x)ln(1−p) + x ln p − (T−x)ln(1−p̂) − x ln p̂] ~ χ²(1) | hits | backtest |
| Christoffersen | LR_ind (Markov likelihood ratio on T00/T01/T10/T11) ~ χ²(1); LR_cc=LR_uc+LR_ind ~ χ²(2) | transitions | backtest |
| Basel zones | x≤4 green; 5–9 yellow; ≥10 red (T=250, α=0.99); else binomial cdf rule | exceptions | backtest |
| CAGR | (V_T/V₀)^{1/years} − 1 | values | portfolio analytics |
| Forward filter | α_{t,j} ∝ p(z_t|S_t=j) Σ_i α_{t-1,i} A_ij (log-space) | HMM params | regime_service |
| Aggregate regimes | P(Bull)=P(s₀)+P(s₂); P(Bear)=P(s₁); P(Crisis)=P(s₃) (normalised) | filtered posteriors | regime_service |
| Gaussian band | mean ± z·σ·√t (z=1.282/1.960; σ from context) | — | forecast bands |

---

# DOCUMENT STATUS AND EVIDENCE MAP

| Part | Fully evidenced? | Gaps / caveats stated |
|---|---|---|
| 1–2, 3 | Yes (code + routes + config) | — |
| 4–7 | Yes (module-level inspection + tests) | Student-t docstring/scale nuance; no √H VaR (documented) |
| 8–10 | Yes (routes verified; schemas) | frontend Vitest aggregate count not committed in repo |
| 11 | Mixed | pinned env versions verified via `pip show`; frontend pinned via lockfile |
| 12–13 | Yes for recorded artifacts (JSON/CSV/MD/audit) | best-effort 92: no fresh aggregate test run included in this doc |
| 14–15 | Yes with explicit classification of interpretations | — |
| 16 | Commands match README + scripts | GPU/PyTorch required for live_model suite |
| 17 | Content-grounded | Slides drawn from evidence tables above |

*Every numeric claim traces to: evaluation/research_metrics*.json, evaluation/diagnostics/**, models/regime/*.json, risk_engine/example_output.json, INTEGRATION_AUDIT.md, or the cited source file (function/class names). No result is invented.*

<!-- PROJECT_DOCUMENTATION autonomously generated; last verified 2026-10-30 -->
