# Quantitative Financial Forecasting Workbench
### Regime-Aware Financial Forecasting and Risk Analytics Using TimesFM and LoRA

A quantitative research terminal and time-series workbench designed for regime-aware financial asset forecasting, risk analytics, and model benchmarking. The application unites Google's **TimesFM** foundation model with **Low-Rank Adaptation (LoRA)** domain-specific fine-tuning and **Hidden Markov Model (HMM)** market regime routing.

Inspired by dark luxury automotive design studios and editorial art direction, the interface employs a high-contrast visual architecture:
- **Forest Green** (`#06110C`): Primary canvas, research workspaces, and major surfaces.
- **Charcoal Black** (`#171717`): Structural panels, persistent navigation, and contrast framing.
- **Crimson Red** (`#A31C1B`): Active navigation indicators, forecast trajectories, and tail-risk alerts.
- **Warm Ivory** (`#F1EAE1`), **Muted Sage** (`#A9BDB1`), and **Muted Border** (`#26362E`): Supporting typography and grid structure.

---

## Workspace Architecture

The application is structured into three primary research environments:

### 1. Research Workspace (`1. Research`)
- **Editorial Research Header**: High-contrast typography featuring active asset context, live price close, and active latent regime.
- **Experiment Configuration**: Select asset (`SPY`, `QQQ`, `AAPL`, `NVDA`, `BTC-USD`), adjust historical sample range with 1Y/2Y/3Y presets, choose forecast horizon (7D, 14D, 30D, 60D, 90D), and select from 6 model configurations.
- **Asset Profile & Audit Metrics**: Data frequency, observation count, split adjustment, and dividend verification badges.
- **Interactive Forecast Chart**: SVG plotting area with historical observed path, forecast origin divider ($T_0$), prominent crimson forecast trajectory, 80% and 95% uncertainty dispersion bands, and interactive crosshair tooltips.
- **Forecast Summary & Technical Audit**: Validated return estimations ($\Delta\%$), endpoint values, model identifiers, execution latency, and collapsible technical run diagnostics.

### 2. Models Workspace (`2. Models`)
- **6 Model Architecture Cards**:
  1. *TimesFM Base (200M)*: Zero-shot foundation model.
  2. *General Market LoRA*: Adapted across multi-cycle market histories ($r=16, \alpha=32$).
  3. *Bull Expert LoRA*: Low-volatility positive-drift specialist ($r=8, \alpha=16$).
  4. *Bear Expert LoRA*: Elevated-volatility downward-pressure specialist ($r=8, \alpha=16$).
  5. *Crisis & Tail-Risk Expert*: Tail drawdown and liquidity shock specialist ($r=16, \alpha=32$).
  6. *Regime-Routed Mixture of Experts*: Dynamic mixture routing based on HMM posterior state probabilities.
- **Comparative Forecast Studio**: Multi-model overlay forecast chart evaluating trajectory dispersion across models.
- **Evaluation & Endpoint Table**: Comparative table with individual model statuses, endpoints, expected return, and implied volatility.

### 3. Regimes & Risk Workspace (`3. Regimes & Risk`)
- **Latent Regime Classifier**: 3-state Gaussian Hidden Markov Model estimation identifying Bull, Bear, and Crisis regimes.
- **Posterior State Probabilities**: $P(S_t = k \mid Y_{1:t})$ posterior distribution breakdown.
- **Markov Transition Matrix**: $3 \times 3$ transition probability grid displaying regime persistence.
- **Historical Regime Timeline**: Interactive chronological segment bar mapping regime windows from 2021 to 2024.
- **Risk Analytics**: 20-day and 60-day realized volatility, maximum historical drawdown (-24.5%), 1-day 95%/99% Value-at-Risk (VaR), Expected Shortfall (CVaR), and underwater drawdown curve.

### 4. Quantitative Research Copilot & System Settings
- **Research Copilot Drawer**: Collapsible assistant offering contextual analysis, regime summaries, risk breakdowns, and suggested quantitative prompts.
- **System Settings Modal**: Seamless switching between **Deterministic Mock Engine** and **Live FastAPI Backend**, backend URL configuration, and latency simulation.

---

## Quickstart & Running Locally

### Prerequisites
- **Node.js**: v18+ (tested on Node v24.18.0)
- **Python**: 3.10+ (for optional backend server)

### 1. Launch the Frontend
```bash
cd frontend
npm install
npm run dev
```
The application will be available at: **`http://localhost:5173`**

### 2. Build for Production
```bash
cd frontend
npm run build
```

### 3. Run Validation / Linting
```bash
cd frontend
npm run lint
```

### 4. (Optional) Launch the Python FastAPI Backend
```bash
cd quant-risk-forecast
uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
```
Once the backend is running, click the **Settings (⚙)** icon in the top toolbar and switch the mode to **Live FastAPI Backend**.

---

## Integration API Contracts

The frontend communicates with backend services via typed REST endpoints:

- `GET /api/health` — Probes backend connectivity and model availability.
- `GET /api/forecast/capabilities` — Retrieves supported models, LoRA adapters, and assets.
- `POST /api/forecast` — Executes point forecast and confidence interval generation.
- `POST /api/forecast/compare` — Generates multi-model overlaid comparative paths.
- `GET /api/analysis/regimes?asset={asset}` — Returns HMM latent states and transition matrices.
- `GET /api/analysis/risk?asset={asset}` — Returns realized volatility, drawdowns, VaR, and CVaR.
- `POST /api/assistant/chat` — Context-aware quantitative copilot conversational interface.

---

## Project Structure

```
Industry-Project/
├── frontend/                     # Isolated React + Vite + TypeScript frontend
│   ├── src/
│   │   ├── api/                  # API client, types, and deterministic mock generator
│   │   │   ├── client.ts
│   │   │   ├── mockData.ts
│   │   │   └── types.ts
│   │   ├── components/
│   │   │   ├── assistant/        # Research Copilot drawer
│   │   │   ├── layout/           # TopNavbar & SettingsModal
│   │   │   ├── models/           # Models workspace & comparison studio
│   │   │   ├── regimes/          # HMM regime explorer & risk analytics
│   │   │   └── research/         # Main forecast chart, config, & summaries
│   │   ├── types/                # Core domain TypeScript definitions
│   │   ├── App.tsx               # Application orchestrator & workspace router
│   │   ├── index.css             # Design tokens & editorial CSS
│   │   └── main.tsx
│   ├── index.html
│   └── package.json
├── quant-risk-forecast/          # Existing Python ETL and ML forecasting project
│   ├── config/
│   ├── data_pipeline/
│   ├── database/
│   ├── models/
│   ├── api_server.py             # Optional FastAPI REST service implementing API contract
│   └── requirements.txt
└── README.md
```