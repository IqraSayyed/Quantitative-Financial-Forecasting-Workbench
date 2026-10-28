# Quant Risk Forecast — Risk Engine (Module 7)

A modular, mathematically rigorous, and decoupled quantitative risk engine designed for equity return analytics, volatility estimation, Value-at-Risk (VaR), Expected Shortfall (ES), Filtered Historical Simulation (FHS), and statistical backtesting.

---

## 1. Architectural Overview & Design Principles

The Risk Engine is designed to operate **independently** from the underlying foundation forecasting models (Google TimesFM 2.5), PEFT LoRA adapters, and HMM regime routers. It acts as the downstream consumer of conditional drift signals, volatility projections, and forecast residuals.

```mermaid
flowchart TD
    subgraph DataInputs["1. Market & Portfolio Data"]
        Prices["Asset Prices / Returns"] --> PortCalc["Module 1: Portfolio Aggregation<br/>(returns.py)"]
        Weights["Portfolio Weights w_i"] --> PortCalc
    end

    subgraph VolatilityEngine["2. Volatility Estimation"]
        PortCalc --> RollVol["Rolling Historical Std<br/>(ddof=1, √252)"]
        PortCalc --> EWMA["EWMA / RiskMetrics<br/>(λ = 0.94)"]
        PortCalc --> GARCH["GARCH(1,1) QMLE<br/>(σ_t^2 = ω + αε^2 + βσ^2)"]
    end

    subgraph StaticRisk["3. Tail Risk Engine"]
        PortCalc --> HistVaR["Historical Simulation VaR / ES<br/>(95% & 99% Confidence)"]
        PortCalc --> ParamVaR["Parametric Normal & Student-t<br/>(Leptokurtic Tail Mapping)"]
        PortCalc --> DivBen["Diversification Benefit<br/>(Σ w_i VaR_i - VaR_p)"]
    end

    subgraph ForwardSimulation["4. Forecast Interface & FHS"]
        TFM["TimesFM Conditional Drift<br/>(μ_1 ... μ_H)"] --> FHS["Module 4: Filtered Historical Simulation<br/>r_(t+h) = μ_h + σ_h * z*"]
        GARCH --> FHS
        OOSRes["OOS Forecast Residuals<br/>(Provenanced Residual Pool)"] --> FHS
    end

    subgraph Backtesting["5. Statistical Backtesting Suite"]
        HistVaR --> Backtest["Module 5: Backtester<br/>(backtest.py)"]
        FHS --> Backtest
        Backtest --> Kupiec["Kupiec POF Test (LR_uc ~ χ²(1))"]
        Backtest --> Christoffersen["Christoffersen Independence (LR_ind ~ χ²(1))"]
        Backtest --> BaselZone["Basel Traffic Lights (Green / Yellow / Red)"]
    end

    subgraph Output["6. Machine-Readable Export"]
        Backtest --> JSONOut["Module 6: RiskEngineResult<br/>(ISO 8601, Provenance, Warnings)"]
    end
```

---

## 2. Mathematical Definitions & Explicit Conventions

### 2.1 Return Conventions (Module 1)
- **Simple Return (Discrete):**
  $$R_t = \frac{P_t - P_{t-1}}{P_{t-1}} = \frac{P_t}{P_{t-1}} - 1$$
- **Log Return (Continuously Compounded):**
  $$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right) = \ln(1 + R_t)$$
- **Conversions:**
  $$R_t = \exp(r_t) - 1, \quad r_t = \ln(1 + R_t)$$
- **Compounding:**
  - Simple cumulative return over $T$ periods:
    $$R_{0,T} = \prod_{t=1}^T (1 + R_t) - 1$$
  - Log cumulative return over $T$ periods:
    $$r_{0,T} = \sum_{t=1}^T r_t, \quad R_{0,T} = \exp(r_{0,T}) - 1$$

### 2.2 Portfolio Aggregation & Non-Additivity of Log Returns
- **Portfolio simple return** is strictly linear in portfolio weights:
  $$R_{p,t} = \sum_{i=1}^N w_{i,t} R_{i,t} = \mathbf{w}_t^\top \mathbf{R}_t$$
- **CRITICAL ECONOMETRIC RULE:** Log returns are **NOT** linearly additive across assets:
  $$\ln\left(\sum_{i=1}^N w_i \frac{P_{i,t}}{P_{i,t-1}}\right) \neq \sum_{i=1}^N w_i \ln\left(\frac{P_{i,t}}{P_{i,t-1}}\right)$$
  Therefore, multi-asset portfolio returns are always aggregated in **simple return space**. If portfolio log returns are needed, they are computed from the aggregated portfolio simple return: $r_{p,t} = \ln(1 + R_{p,t})$.

### 2.3 Loss Sign Convention
- **Portfolio Loss ($L_t$):** Defined as the negative of portfolio return:
  $$L_t = -R_{p,t}$$
- **Interpretation:**
  - A negative return ($R_t = -0.04$) corresponds to a **positive loss** ($L_t = +0.04$).
  - A positive return ($R_t = +0.02$) corresponds to a **negative loss** ($L_t = -0.02$).
  - This convention matches standard financial risk literature: positive VaR thresholds represent capital at risk.

### 2.4 Decimal Units vs Percentage Formatting
- All internal computations, attributes, data structures, and outputs are strictly in **decimal format** ($0.05$ denotes $5.0\%$).
- Percentage formatting is handled via `to_percent(value, precision=2)` strictly for UI presentation and display logs.

### 2.5 Assumptions on Weights & Missing Data
- **Rebalancing:** Constant weights assume daily end-of-period rebalancing back to initial target weights $\mathbf{w}$. Dynamic weight matrices $\mathbf{W} \in \mathbb{R}^{T \times N}$ allow buy-and-hold or time-varying allocations.
- **Missing Data:** Three explicit alignment policies:
  - `"raise"`: Raises an exception if any asset has missing/NaN entries.
  - `"drop"`: Synchronizes dates via an inner join across all assets.
  - `"ffill"`: Forward-fills stale observations (up to 3 trading days), then drops remaining NaNs.

---

## 3. Volatility Estimation (Module 2)

### 3.1 Rolling Historical Volatility
- Sample standard deviation over lookback window $W$ (default $W=20$):
  $$s_t = \sqrt{\frac{1}{W - 1} \sum_{i=0}^{W-1} (r_{t-i} - \bar{r}_t)^2}$$
- Annualized with factor $\sqrt{252}$: $\sigma_{\text{ann}, t} = s_t \times \sqrt{252}$.
- Unbiased sample variance with degrees of freedom `ddof=1`.

### 3.2 Exponentially Weighted Moving Average (EWMA / RiskMetrics)
- Recursive variance updating:
  $$\sigma_t^2 = \lambda \sigma_{t-1}^2 + (1 - \lambda) r_t^2$$
- Default decay factor $\lambda = 0.94$ (J.P. Morgan RiskMetrics standard for daily horizons).
- Initial variance seeded using unconditional sample variance of early observations.

### 3.3 GARCH(1,1) Specification
- Mean equation: $r_t = \mu + \epsilon_t, \quad \epsilon_t = \sigma_t z_t, \quad z_t \sim \text{iid}(0, 1)$.
- Variance equation:
  $$\sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$
- Stationarity & positivity constraints enforced during SLSQP numerical optimization:
  $$\omega > 0, \quad \alpha \ge 0, \quad \beta \ge 0, \quad \alpha + \beta < 1.0$$
- Unconditional long-run variance:
  $$\bar{\sigma}^2 = \frac{\omega}{1 - \alpha - \beta}$$
- Multi-step forward variance forecast:
  $$\mathbb{E}_t[\sigma_{t+h}^2] = \bar{\sigma}^2 + (\alpha + \beta)^{h-1} (\sigma_{t+1}^2 - \bar{\sigma}^2)$$

### 3.4 Look-Ahead Bias Prevention
Every volatility estimator at index $t$ uses information strictly through $t$:
- `lag=0`: Contemporaneous estimate utilizing information $\mathcal{F}_t$.
- `lag=1`: Predictive one-step-ahead estimate using information strictly through $\mathcal{F}_{t-1}$, preventing lookahead bias in forward risk conditioning.

---

## 4. Value-at-Risk & Expected Shortfall (Module 3)

### 4.1 Historical Simulation VaR
- At confidence level $\alpha \in \{0.95, 0.99\}$, $\text{VaR}_\alpha$ is the $\alpha$-quantile of the empirical loss distribution:
  $$\text{VaR}_\alpha = Q_L(\alpha) = -Q_R(1 - \alpha)$$
- Linear quantile interpolation is used by default.

### 4.2 Expected Shortfall (ES / Conditional VaR)
- Average loss conditional on the loss exceeding the VaR threshold:
  $$\text{ES}_\alpha = \mathbb{E}[L \mid L \ge \text{VaR}_\alpha]$$
- Coherent risk measure satisfying subadditivity: $\text{ES}(X + Y) \le \text{ES}(X) + \text{ES}(Y)$.

### 4.3 Tail Observation Rules & Sample-Size Warnings
- For $\alpha = 0.95$, $N=100$ gives on average only 5 tail observations.
- For $\alpha = 0.99$, $N=100$ gives on average only 1 tail observation.
- **Minimum sample size requirement:** $N \ge 250$ for 95% VaR and $N \ge 500$ for 99% VaR.
- If $N \times (1 - \alpha) < 5$, the engine issues an explicit `Small sample warning`.

### 4.4 Parametric Benchmarks (Normal & Student-t)
- Parametric Normal: $\text{VaR}_\alpha = -\mu + \sigma \Phi^{-1}(\alpha)$.
- Parametric Student-t: Accounts for empirical leptokurtosis (observed kurtosis $+1.31$ in `REPORT.md`):
  $$\text{VaR}_\alpha = -\mu + \sigma \sqrt{\frac{\nu - 2}{\nu}} t_\nu^{-1}(\alpha)$$

### 4.5 Portfolio Diversification Benefit
- Quantifies risk reduction from non-perfect correlation:
  $$\Delta_{\text{div}} = \sum_{i=1}^N w_i \text{VaR}_{i,\alpha} - \text{VaR}_{p,\alpha} \ge 0$$
  $$\% \Delta_{\text{div}} = \frac{\Delta_{\text{div}}}{\sum w_i \text{VaR}_i}$$

---

## 5. Forecast & Residual Interface (Module 4)

### 5.1 Decoupled Interface (`RiskForecastInput`)
Accepts:
- Historical returns.
- Forecast mean returns from TimesFM ($\hat{\mu}_{1:H}$).
- Forecast residuals ($e_t$).
- Volatility forecasts ($\hat{\sigma}_{1:H}$).
- Portfolio weights ($\mathbf{w}$).

### 5.2 Econometric Guardrail: Point Forecasts vs Predictive Distributions
> [!WARNING]
> TimesFM point forecasts predict conditional mean drift $\mathbb{E}[R_{t+h} \mid \mathcal{F}_t]$, NOT the full predictive distribution. Point forecasts contain zero information about tail variance, skewness, or excess kurtosis. Computing VaR or ES from unaugmented point predictions causes severe tail risk underestimation.

### 5.3 Filtered Historical Simulation (FHS)
1. Demeans and standardizes empirical residuals: $z_t = (r_t - \hat{\mu}_t) / \sigma_t$.
2. Bootstraps standardized innovations $z^{*(s)} \sim \text{Bootstrap}(\{z_t\})$.
3. Scales by forward conditional volatility and shifts by forward conditional mean:
   $$r_{t+h}^{(s)} = \hat{\mu}_{t+h} + \hat{\sigma}_{t+h} \cdot z^{*(s)}$$
4. Evaluates cumulative return and loss distributions over $H=20$ trading days:
   $$R_{0,H}^{(s)} = \prod_{h=1}^H (1 + r_{t+h}^{(s)}) - 1$$
5. **Pre-Evaluation Status:** All FHS outputs carry `is_calibrated = False` and the disclaimer:
   *"Filtered Historical Simulation result: uncalibrated simulation. Calibration must be verified via out-of-sample backtesting."*

### 5.4 Residual Provenance Tracking
- `residual_type = 'out_of_sample'`: Genuine held-out test prediction errors.
- `residual_type = 'in_sample'`: Triggers an integrity warning because in-sample residuals artificially understate forecast variance due to model fitting.

---

## 6. Risk Backtesting Suite (Module 5)

### 6.1 Exception Counting & Hit Sequence
$$I_t = \mathbb{I}[L_t > \text{VaR}_{t|t-1}], \quad x = \sum_{t=1}^T I_t, \quad \hat{p} = \frac{x}{T}, \quad p = 1 - \alpha$$

### 6.2 Kupiec (1995) POF Unconditional Coverage Test
Likelihood ratio test:
$$LR_{\text{uc}} = -2 \ln \left[ \frac{(1 - p)^{T - x} p^x}{(1 - \hat{p})^{T - x} \hat{p}^x} \right] \sim \chi^2(1)$$
- Null hypothesis $H_0: \hat{p} = p$. Rejects model if exceptions are significantly too high or too low.

### 6.3 Christoffersen (1998) Independence Test
Evaluates whether exceptions cluster using a first-order Markov transition matrix:
$$LR_{\text{ind}} = -2 \ln \left[ \frac{(1 - \pi)^{T_{00} + T_{10}} \pi^{T_{01} + T_{11}}}{(1 - \pi_{01})^{T_{00}} \pi_{01}^{T_{01}} (1 - \pi_{11})^{T_{10}} \pi_{11}^{T_{11}}} \right] \sim \chi^2(1)$$

### 6.4 Christoffersen Conditional Coverage Test
Joint test of coverage and independence:
$$LR_{\text{cc}} = LR_{\text{uc}} + LR_{\text{ind}} \sim \chi^2(2)$$

### 6.5 Basel Traffic Light Classification (99% VaR, 250 Days)
- **Green Zone:** $0 \le x \le 4$ exceptions (Model accepted).
- **Yellow Zone:** $5 \le x \le 9$ exceptions (Supervisory monitoring / capital add-on).
- **Red Zone:** $x \ge 10$ exceptions (Model rejected).
- Generalized to arbitrary sample sizes via binomial cumulative probabilities ($p_{\text{bin}} < 0.95$ for Green, $0.95 \le p_{\text{bin}} < 0.9999$ for Yellow, $\ge 0.9999$ for Red).

### 6.6 Overlapping Horizon Diagnostic
When testing multi-day holding periods ($H > 1$) with daily strides ($\text{stride} < H$):
> [!IMPORTANT]
> Overlapping returns induce moving average correlation $MA(H-1)$, violating the independent-trial assumption of Kupiec and Christoffersen tests. The backtester automatically detects this and appends a methodological warning.

---

## 7. Machine-Readable Schema & Reproducibility (Module 6)

Results are emitted via `RiskEngineResult`:
```json
{
  "method": "integrated_risk_pipeline",
  "confidence_levels": [0.95, 0.99],
  "metrics": {
    "historical_var_95": 0.0267,
    "historical_es_95": 0.0333,
    "backtest_observed_rate": 0.0560,
    "backtest_kupiec_pvalue": 0.6691,
    "backtest_basel_zone": "GREEN"
  },
  "provenance": {
    "assets": ["SYNTH_AAPL", "SYNTH_MSFT", "SYNTH_GOOG"],
    "weights": {"SYNTH_AAPL": 0.4, "SYNTH_MSFT": 0.35, "SYNTH_GOOG": 0.25},
    "sample_size": 500,
    "horizon": 20
  },
  "data_type": "synthetic",
  "engine_version": "1.0.0",
  "calculation_timestamp": "2026-10-28T15:07:24.745716+00:00",
  "disclaimers": [
    "SYNTHETIC DATA DISCLAIMER: Results were produced using synthetic or simulated data. These metrics do NOT represent real-market performance or realized portfolio risk."
  ],
  "warnings": []
}
```

---

## 8. Quickstart & Verification

Run the end-to-end reproducible example:
```bash
python risk_engine/example.py
```

Run all unit tests:
```bash
python -m pytest -p no:cacheprovider -p no:langsmith_plugin -p no:anyio tests/risk_engine/
```
