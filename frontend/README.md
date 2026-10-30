# Quant Research Workbench — Frontend

React 19 + TypeScript + Vite client for the Quant Risk Forecast API
(`../quant-risk-forecast/api_server.py`).

## Setup

```bash
cd frontend
npm install
cp .env.example .env.local     # optional; defaults work for local development
npm run dev                    # http://localhost:5173
```

Environment variables (`.env.local`, all optional):

| Variable | Default | Meaning |
| --- | --- | --- |
| `VITE_API_BASE_URL` | `http://localhost:8000` | FastAPI base URL (no trailing slash) |
| `VITE_API_TIMEOUT_MS` | `20000` | Per-request timeout |

Never put secrets in `VITE_*` variables: they are embedded in the client bundle.

## Scripts

```bash
npm run dev      # Vite dev server (5173)
npm run build    # tsc -b && vite build
npm run test     # Vitest (jsdom): API-client, render and interaction tests
npm run lint     # oxlint
npm run preview  # serve the production build
```

## Workspaces

1. **Portfolio** (`components/portfolio/PortfolioWorkspace.tsx`) — predefined
   paper portfolio on open, portfolio selector, create/edit/delete, weight- or
   quantity-based holdings, live valuation and performance.
2. **Research** — price history, TimesFM forecast and confidence intervals.
3. **Models** — out-of-sample comparison against baselines.
4. **Regimes & Risk** — causal HMM regime timeline and Risk Engine metrics.
5. **Reports** (`components/reports/ReportsWorkspace.tsx`) — composed report for
   the selected portfolio with CSV export and print-to-PDF.

## Architecture

- `src/api/client.ts` — the only module that performs HTTP requests. Reads the
  base URL from `VITE_API_BASE_URL`, applies a timeout, supports
  `AbortSignal`, parses the backend error envelope
  (`{"error": {"code", "message"}}`), and throws a typed `ApiClientError`.
- `src/types/index.ts` — single source of truth for domain and API types; these
  mirror the backend Pydantic schemas.
- `src/test/` — test-only fixtures and a fake backend. No synthetic data ships
  in the application bundle; there is no demo mode.
- `src/App.tsx` — loads the authoritative asset universe from `/api/assets` and
  model capabilities from `/api/forecast/capabilities`, then runs forecasts for
  the selected asset. Superseded requests are aborted.

Every value shown comes from the backend. When a service is unavailable (for
example TimesFM without checkpoint weights, or a portfolio storage outage) the
UI shows the backend's explicit error or "unavailable" state instead of a
placeholder, a zero, or a synthetic series.

## Data expectations

- Assets, date ranges and observation counts all come from the backend; nothing
  is hardcoded in the UI.
- The API may serve a historical snapshot; staleness is shown in the top bar
  and Settings.
- Risk values are percentages with a negative-loss convention; the API includes
  a `conventions` block that the UI displays.
