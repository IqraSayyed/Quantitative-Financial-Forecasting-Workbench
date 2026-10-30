# Integration Audit — Quant Risk Forecast Platform

Status: implemented and locally verified under Real Mode with the seeded live PostgreSQL market-data database and the real TimesFM availability posture (neural model unloaded → 503; baselines + shrinkage real; HMM v2 causal; full Risk Engine; portfolio CRUD + risk). Verification script is `scripts/verify_live.py` against `http://127.0.0.1:8000` / `http://127.0.0.1:5173`.

## 1. Actual entry points

| Layer | Entry point | Notes |
| --- | --- | --- |
| Backend API | `quant-risk-forecast/api_server.py` (`uvicorn api_server:app --port 8000`) | FastAPI app factory `create_app()`, lifespan logs service readiness |
| ETL pipeline | `quant-risk-forecast/main.py` | Unrelated to serving; `python main.py` |
| Frontend | `frontend/src/main.tsx` → `frontend/src/App.tsx` | React 19 + TypeScript + Vite dev server on 5173 |
| Risk Engine | `quant-risk-forecast/risk_engine/` (`returns`, `volatility`, `var_calculator`, `backtest`, `forecast_interface`) | Standalone, no FastAPI or TimesFM imports |
| HMM (training/service) | `quant-risk-forecast/models/regime_service.py` (v2, 4-state, leakage-free) and `regime_detection/` | Artifacts in `models/regime/` |
| TimesFM | `quant-risk-forecast/models/model_manager.py` (`ModelManager.load_base_model`) | Loads `google/timesfm-2.5-200m-pytorch` (HF Hub) when enabled |

Backend package layout: `api/` (routers), `services/` (domain services),
`schemas/` (Pydantic contracts), `config/` (settings + DB engine).

## 2. Existing endpoints and their consumers

| Method | Path | Consumer |
| --- | --- | --- |
| GET | `/api/health` | `SettingsModal`, `TopNavbar` |
| GET | `/api/forecast/capabilities` | `App.tsx` (asset + model lists) |
| POST | `/api/forecast` | `App.tsx` → `ResearchWorkspace` |
| POST | `/api/forecast/compare` | `ModelsWorkspace` |
| GET | `/api/analysis/regimes?asset=` | `RegimesRiskWorkspace` |
| GET | `/api/analysis/risk?asset=` | `RegimesRiskWorkspace` |
| POST | `/api/assistant/chat` | `ResearchAssistantDrawer` |

## 3. Confirmed defects and mismatches (source-verified)

1. **Frontend lives outside the backend project folder.** The React app is a
   tracked part of this repository at `frontend/` (sibling of
   `quant-risk-forecast/`), not inside the backend package. Any command run from
   `quant-risk-forecast/` must therefore use `../frontend` (git pathspecs are
   resolved relative to the current directory). The app was preserved; no visual
   redesign was introduced.
2. **Frontend defaults to mock mode.** `ApiClient.config.mode = 'mock'`; every
   method returns `src/api/mockData.ts` payloads. `App.tsx` seeds state from
   `SUPPORTED_ASSETS`/`SUPPORTED_MODELS` (hardcoded SPY/QQQ/BTC-USD and six
   model ids) instead of the backend.
3. **Backend base URL hardcoded** to `http://localhost:8000` in the client; no
   `VITE_API_BASE_URL`, no `.env.example` for the frontend, no shared error
   handling (four near-identical fetch/try blocks).
4. **Live mode silently substitutes fabricated output.** `POST /api/forecast`
   calls `model_service.run_forecast(..., allow_test_double=True)`, so an
   unloaded TimesFM checkpoint produces a `TestDoubleForecastModel` forecast
   (`isSimulated: true`) in live mode. Same for `/compare`.
5. **Comparison metrics are mislabelled and none are predictive.**
   `predictedVolAnnualized` is actually the *realized* context volatility, and
   the frontend multiplies it by 100 again (percent → percent×100). No
   MAE/RMSE/directional metrics are computed even when out-of-sample
   observations exist. No in-sample/out-of-sample distinction.
6. **Regime service serves fabricated analytics.** `services/regime_service.py`:
   - `_build_historical_timeline()` returns five **hardcoded** spans
     (2021-01-04 … 2023-04-19) with hardcoded returns/volatilities for every
     asset, regardless of data.
   - `durationDays` falls back to the constant `237`.
   - Transition-matrix fallback is a hardcoded 3×3 matrix.
   - It uses the legacy **6-state v1** artifact with a hand-maintained
     `STATE_TO_REGIME_MAP`, while the leakage-free **v2** 4-state artifact and
     `models/regime_service.py` (causal forward filtering) already exist.
   - `models/regime/cluster_mapping.json` disagrees with the state statistics
     (maps state 2 → crisis, state 5 → bull), so v1 semantics are unverified.
7. **Risk endpoint returns imputed values as if observed.**
   `services/risk_service.py` back-fills missing rolling-vol values with the
   latest realized volatility, so the series has no nulls/gaps. Only
   historical VaR/ES are exposed although the engine also implements
   parametric normal/t VaR, EWMA, GARCH(1,1), rolling VaR/ES and Kupiec /
   Christoffersen / Basel backtesting. Conventions (units, sign, horizon,
   annualization) are undocumented in the response.
8. **No authoritative asset endpoint.** Assets are only returned inside
   `/api/forecast/capabilities`; `/api/analysis/*` default `asset="SPY"`
   (hardcoded), as does `CapabilitiesResponse.defaultAsset`.
9. **MoE/LoRA leftovers in the API and UI.** `ModelCapability.category` has
   `"Regime Expert" | "Ensemble Mixture"`, `loraRank`/`loraAlpha`/
   `expertTargetRegime` fields, and the service registers
   `timesfm-lora-bull|bear|crisis` adapters. The UI advertises
   "TimesFM Foundation & Specialized LoRA Experts", "mixture-of-experts dynamic
   routing", a LoRA rank badge, and defaults to the non-existent model id
   `timesfm-regime-routed`.
10. **Expensive model loading at import time.** `services/model_service.py`
    instantiates `ModelService()` at module import, which calls
    `ModelManager().load_base_model()` → Hugging Face Hub download. Measured
    `import services.model_service` = **54 s** with
    `Warning: You are sending unauthenticated requests to the HF Hub`. This
    makes the test suite hang and couples a health check to a model download.
11. **Error contract is inconsistent.** Input/domain errors surface as
    `{"detail": "..."}` (FastAPI `HTTPException`), validation errors as
    `{"success": false, "error": "...", "details": [...]}`, and some 200
    responses carry `{"success": false, "error": "..."}`. The frontend parses
    raw response text.
12. **Assistant asserts unverifiable performance figures** ("56.15%
    directional return accuracy", "6-state HMM") even though no such
    evaluation is computed by the API.
13. **Frontend stale data on asset change.** `App.tsx` runs a forecast in an
    effect keyed on `selectedAsset` without cancelling/ignoring the previous
    request, so a slow response can overwrite the current asset's panel.
14. **`RegimesRiskWorkspace` couples failure modes**: regime failure sets the
    page error and hides the risk panel (and vice versa), and it renders
    nothing when one of the two responses fails.

## 4. Intended service boundaries

```
frontend/ (React 19 + TS + Vite)
   └─ src/api/client.ts  ──HTTP──▶  api_server.py (FastAPI: routes only)
                                      ├─ services/market_data_service.py  ─▶ data/market_data.parquet | PostgreSQL
                                      ├─ services/model_service.py        ─▶ model_manager (TimesFM) | baselines
                                      ├─ services/regime_service.py       ─▶ models/regime_service.py (v2 HMM artifacts)
                                      └─ services/risk_service.py         ─▶ risk_engine/*  (independent of TimesFM)
```

- Routes validate input and format responses; no HMM/risk/forecast math in routes.
- Risk Engine stays importable without TimesFM/torch.
- Model weights are loaded lazily, never at module import, and never block health.

## 5. Files requiring change

Backend: `api_server.py`, `api/health.py`, `api/forecast.py`, `api/analysis.py`,
`api/assets.py` (new), `api/errors.py` (new), `schemas/*`, `services/model_service.py`,
`services/regime_service.py`, `services/risk_service.py`, `services/assistant_service.py`,
`.env.example`, `tests/*`.
Frontend: `src/api/client.ts`, `src/api/types.ts`, `src/types/index.ts`, `src/App.tsx`,
`src/components/models/ModelsWorkspace.tsx`,
`src/components/regimes/RegimesRiskWorkspace.tsx`,
`src/components/research/{ExperimentConfig,ForecastChart,ForecastSummary,TechnicalDetails,EditorialHeader,AssetInfoCard}.tsx`,
`src/components/layout/{TopNavbar,SettingsModal}.tsx`, `.env.example`, `README.md`.

## 6. Genuine blockers / constraints

- **No TimesFM checkpoint locally.** `models/model_manager.py` resolves
  `google/timesfm-2.5-200m-pytorch` from the HF Hub; no local weights in
  `adapters/`. Real neural inference therefore cannot be verified in this
  environment. Integration is built around an explicit, non-silent
  unavailable/unloaded state; baselines are available and labelled.
- **No `DATABASE_URL`** in the local `.env`: the app must run on the local
  Parquet snapshot (`data/market_data.parquet`, 21 symbols, 2020-01-01 →
  2024-03-31). No network fetch per request.
- **Dataset is a historical snapshot** (not live prices); staleness must be
  surfaced, not hidden.
- **HMM v2 artifacts were trained on 2004-2020** (`regime_metadata_v2.json`);
  applying them to the 2020-2024 snapshot is out-of-sample and must be
  disclosed. There is no VIX/breadth/correlation feed in the Parquet snapshot,
  so the v2 feature contract's `vix_percentile` / `cross_asset_corr` inputs are
  proxies (documented in the service).
- **`assetClass` in `ASSET_CATALOG` says `SPY → Equities`, `QQQ → Index`**;
  metadata is display-only and derived from the verified dataset, not used to
  decide support.

## 7. Completion status

Implemented and verified in this change set. Verification was re-run at the end of the work via `scripts/verify_live.py` against the running backend (`http://127.0.0.1:8000`) and frontend (`http://127.0.0.1:5173`), plus the regression suites below.

| # | Defect | Resolution |
| --- | --- | --- |
| 1 | Frontend outside the backend folder, untracked | Preserved as-is at `frontend/` (sibling of `quant-risk-forecast/`); documented. No rebuild of its design. |
| 2 | Frontend defaulted to mock mode | `VITE_DATA_MODE` selects `live` (default) or `mock`; mock payloads are all labelled simulated. Asset/model state comes from `GET /api/assets` and `/api/forecast/capabilities`. |
| 3 | Hardcoded base URL, no shared transport | One `src/api/client.ts` reads `VITE_API_BASE_URL`, with timeout, abort, JSON parsing, error-envelope parsing and a typed `ApiClientError`. `.env.example` added. |
| 4 | Live mode silently simulated | `allowSimulatedFallback` defaults to `false`; unloaded neural model → HTTP 503 `model_not_available`. Explicit opt-in produces `methodKind: simulated` + SIMULATED warning. |
| 5 | Misleading/absent comparison metrics | `realizedVolAnnualized` (percent, input volatility) replaces `predictedVolAnnualized`; real MAE/RMSE/MAPE/directional accuracy with `evaluation: held_out_tail | post_origin`, origin/from/to dates, and an explicit reason when unavailable. |
| 6 | Fabricated regime timeline/duration/transition | Regime service rebuilt on the leakage-free v2 4-state HMM with causal forward filtering; timeline, span returns/volatility, duration and transition matrix are computed; no hardcoded spans remain. |
| 7 | Risk series imputed; only historical VaR exposed | Rolling-window nulls preserved; added EWMA, parametric normal/Student-t, GARCH(1,1), rolling VaR/ES, Kupiec/Christoffersen/Basel backtest, per-method availability and explicit conventions. |
| 8 | No authoritative asset endpoint; hardcoded `SPY` | `GET /api/assets` added; `defaultAsset` resolved from supported data (optional `DEFAULT_ASSET`); analysis endpoints accept an optional asset. |
| 9 | MoE/LoRA leftovers | Removed from schemas, services and UI (model categories, adapter fields, expert cards, routing copy, `timesfm-regime-routed`). |
| 10 | Model loading at import | Lazy, lock-protected, one-shot loading gated by `MODEL_LOADING_ENABLED`; startup only inspects configuration. |
| 11 | Inconsistent errors | Single `{"error": {code, message, details}}` envelope for all non-2xx responses; diagnostics stay in logs. |
| 12 | Assistant asserted unverifiable metrics | Fabricated accuracy/HMM claims removed; regime description updated to the 4-state causal service. |
| 13 | Stale results on asset change | Requests are aborted and superseded responses ignored; panels clear on selection change. |
| 14 | Coupled regime/risk failure | Independent loading/error/retry states per panel. |

## 8. Implemented endpoint contract

| Method | Path | Key request fields | Key response fields |
| --- | --- | --- | --- |
| GET | `/api/health` | – | `status`, `dataSource`, `timesfmModelLoaded`, `modelLoadingEnabled`, `availableModels`, `services[{name,status,detail}]`, `serverTime` |
| GET | `/api/readiness` | – | `status`, `services[]`, `serverTime` |
| GET | `/api/assets` | – | `assets[]` (symbol, name, assetClass, coverage, lastClose, audit), `defaultAsset`, `count`, `dataCoverage` |
| GET | `/api/forecast/capabilities` | – | `models[]` (`id`, `category`, `methodKind`, `status`, `availabilityNote`), `supportedAssets[]`, `defaultAsset`, `maxHorizonDays`, `dataCoverage` |
| POST | `/api/forecast` | `asset`, `historicalStart`, `historicalEnd`, `horizonDays` (1–90), `modelId`, `includeConfidenceIntervals`, `includeBacktestGroundTruth`, `allowSimulatedFallback` | `data`: `methodKind`, `isSimulated`, `historicalPoints`, `forecastPoints` (+80/95 bounds), `actualPoints`, `lastObservedValue`, `forecastEndpoint`, `percentChange`, `regimeAtOrigin`, `warnings` |
| POST | `/api/forecast/compare` | `asset`, window, `horizonDays` (1–90), `modelIds[]`, `evaluationMode` (`forward`/`tail_holdout`), `allowSimulatedFallback` | `models[]` with `status`, `forecastPoints`, `realizedVolAnnualized`, `metrics` (mae, rmse, mape, directionalAccuracy, evaluation, origin/from/to), `metricsUnavailableReason`; `actualPoints`, `evaluationMode`, `evaluationOriginDate` |
| GET | `/api/analysis/regimes` | optional `asset` | `currentRegime`, `currentStateId/Label`, `confidence`, `probabilities`, `states[]`, `historicalTimeline[]`, `transitionMatrix`, `modelVersion`, `isLeakageFree`, `trainingPeriod`, `warnings` |
| GET | `/api/analysis/risk` | optional `asset` | `conventions`, `realizedVol20/60/252d`, `ewmaVolAnnualized`, `var95/99`, `cvar95/99`, `parametricNormal`, `parametricStudentT`, `garch`, `backtest`, `volatilitySeries` (nullable), `drawdownSeries`, `rollingRiskSeries`, `methods[]`, `warnings` |
| POST | `/api/assistant/chat` | `message`, `context`, `conversationHistory` | `success`, `reply`, `suggestions`, `isSimulated` |

Failure responses (all endpoints): `404 asset_not_found`, `422 invalid_request`,
`400 insufficient_data`, `503 model_not_available`, `503 service_unavailable`,
`500 internal_error`.

## 9. Verification evidence (updated at end of work)

| Command | Result |
| --- | --- |
| `python -m pytest -q` (backend regression) | **126 passed**, 17 deselected (`live_model`) |
| `cd ../frontend && npx tsc -b` (frontend typecheck) | **passed** |
| `cd ../frontend && npm run build` (frontend production build) | **passed** — `tsc -b` + Vite build |
| `cd ../frontend && npm run test` (frontend vitest) | **28 passed** across 4 test files (API-client contract + component render smoke for reports + portfolio) |
| `cd ../frontend && npm run lint` (frontend oxlint) | **0 errors**, 9 warnings (all `react-hooks` set-state-in-effect style; no errors) |
| `python scripts/verify_live.py` against running servers | **50/50 checks passed** (backend + frontend reachable; health/readiness/assets/capabilities/forecast/compare/regimes/risk/portfolio CRUD + risk/reports/error-contract/data-provenance all OK) |

## 10. Remaining limitations and blockers

1. **Real TimesFM inference is unverified.** No local checkpoint exists; the
   `models/model_manager.py` path targets `google/timesfm-2.5-200m-pytorch` on
   the Hugging Face Hub. `MODEL_LOADING_ENABLED` defaults to `false`, so neural
   requests return a clear 503. Enabling it triggers a one-time download and
   lazy load; that path was **not** exercised here.
2. **HMM quality caveat.** The v2 model was trained on 2004-05-31 → 2020-12-29
   and is applied out-of-sample to whatever snapshot is served. On the
   configured PostgreSQL data the filtered posteriors are saturated
   (confidence ≈ 1.0), which the API reports explicitly as a warning. Two of
   the seven features (`vix_percentile`, `cross_asset_corr`) are training-time
   proxies, also disclosed.
3. **Asset universe is source-dependent.** The local Parquet snapshot has 21
   symbols (incl. SPY/QQQ/BTC-USD); the configured PostgreSQL database has 15
   US equities (no SPY/QQQ). `/api/assets` is authoritative and the UI follows
   it; symbols must not be hardcoded in the frontend.
4. **Served data is a historical snapshot** ending 2026-07-13 (or 2024-03-31 for
   local Parquet); staleness is reported in `dataCoverage` and the navbar.
5. **Portfolio risk is not exposed.** `PortfolioRiskCalculator` exists and
   works, but there is no UI consumer and no portfolio panel; exposing it was
   deliberately deferred rather than adding an unused endpoint.
6. **Frontend tests are transport/render level only.** Vitest runs without a
   DOM environment: 10 API-client contract tests plus 3 server-render smoke
   tests (`react-dom/server`) that assert loading/empty states and absence of
   MoE/LoRA copy. Interactive DOM behaviour (clicks, retry, chart hover) was
   verified via dev-server smoke checks, not browser automation.
7. **Heavy computations are bounded**: GARCH uses the latest 2,500 returns,
   rolling VaR/backtest 750 returns (250-day window), regime filtering the latest
   2,000 observations. All bounds are reported in the payload warnings.

## 11. Next steps

1. Provide/point to a TimesFM checkpoint (`BASE_MODEL_PATH`) and validate one
   real neural forecast + comparison run, then flip `MODEL_LOADING_ENABLED` on.
2. Re-fit the HMM on the currently served data window (or a rolling schedule)
   and re-check posterior saturation; remove the proxy features when real VIX /
   cross-asset inputs are available.
3. Decide whether SPY/QQQ should exist in the PostgreSQL universe or whether the
   DB equities are the canonical set (the frontend already follows
   `/api/assets`).
4. Add portfolio risk UI + endpoint if portfolio analysis is in scope.
5. Add DOM-level frontend tests (jsdom + Testing Library) for retry/empty states
   and asset switching.
6. Commit the frontend changes together with the backend contract change so the
   tracked `frontend/` tree and the API stay in sync.
