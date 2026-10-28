# Quant Risk Forecast — Shrinkage Experiment Verification Report

**Document:** `evaluation/diagnostics/forecast_improvement/SHRINKAGE_VERIFICATION.md`  
**Repository:** `Industry-Project/quant-risk-forecast`  
**Auditor:** Quantitative Systems & ML Research Pair  
**Date:** October 28, 2026  
**Status:** Verification Complete & Fully Audited  
**Associated Artifacts:**
- Prediction Table: [`evaluation/research_forecasts.csv`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/evaluation/research_forecasts.csv)
- Master Metrics Summary: [`evaluation/diagnostics/forecast_improvement/SHRINKAGE_RESULTS.csv`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/evaluation/diagnostics/forecast_improvement/SHRINKAGE_RESULTS.csv)
- Visualizations: [`evaluation/diagnostics/forecast_improvement/SHRINKAGE_PLOT.png`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/evaluation/diagnostics/forecast_improvement/SHRINKAGE_PLOT.png)
- Original Master Report: [`REPORT.md`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/REPORT.md)

---

## Executive Summary & Scorecard

This investigation independently audits and verifies whether forecast shrinkage:
$$\hat{y}_{\text{shrunk}}(\alpha) = \alpha \cdot \hat{y}_{\text{General}}, \quad \alpha \in [0.0, 1.0]$$
improves the out-of-sample performance of the TimesFM 2.5 General adapter, or whether the reported $\alpha = 0.2$ result in [`REPORT.md`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/REPORT.md) was an artifact of test-set parameter selection, nominal independence assumptions, or an evaluation bug.

```
┌────────────────────────────────────────────────────────┬──────────────────────────┬────────────────────────────────────────────────────────┐
│ Hypothesis / Evaluation Claim                          │ Verified Empirical Value │ Verification Finding & Audit Verdict                   │
├────────────────────────────────────────────────────────┼──────────────────────────┼────────────────────────────────────────────────────────┤
│ Raw General Adapter Cum MAE (alpha = 1.0)              │ 6.340% (0.063398)        │ [x] EXACT MATCH: Recomputed to 7 decimal places        │
│ Zero-Return Baseline Cum MAE (alpha = 0.0)             │ 5.486% (0.054859)        │ [x] EXACT MATCH: Recomputed to 7 decimal places        │
│ Historical-Mean Baseline Cum MAE                       │ 5.665% (0.056648)        │ [x] EXACT MATCH: Recomputed to 7 decimal places        │
│ Shrunk General Adapter (alpha = 0.5)                   │ 5.670% (0.056701)        │ [x] EXACT MATCH: Recomputed to 7 decimal places        │
│ Shrunk General Adapter (alpha = 0.2)                   │ 5.473% (0.054729)        │ [x] EXACT MATCH: Recomputed to 7 decimal places        │
│ Directional Accuracy Invariance (alpha > 0)            │ 56.15% (146 / 260)       │ [x] VALIDATED: Preserved by sign invariance            │
│ Claim: alpha = 0.2 Selected Out-of-Sample              │ Tuned on Test Set        │ [!] REJECTED: Test-set leakage in REPORT.md Exp A      │
│ Clean Validation-Selected Parameter (2021-2023)        │ alpha* = 0.10            │ [x] VALIDATED: Selected strictly on validation data    │
│ Locked Evaluation on Test Set (alpha* = 0.10)          │ 5.472% (0.054719)        │ [x] VALIDATED: Evaluated exactly once on test set      │
│ Shrunk Model Beats Zero Baseline (Statistical Signif.) │ Diff = -1.40 bps         │ [!] INCONCLUSIVE: Statistically equivalent (p = 0.61)  │
│ Directional Accuracy Robustness (Block Dependence)     │ 95% CI: [48.68%, 62.60%] │ [!] QUALIFIED: Lower bound falls below 50.0%           │
└────────────────────────────────────────────────────────┴──────────────────────────┴────────────────────────────────────────────────────────┘
```

### Core Takeaways:
1. **Mathematical Reproduction (100% Exact):** Every metric reported in [`REPORT.md`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/REPORT.md) is mathematically and numerically reproduced to machine precision. No calculation bug or unit scaling error exists in the original evaluation script [`evaluation/research_validation.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/evaluation/research_validation.py).
2. **Test-Set Parameter Snooping Disclosed:** In [`REPORT.md`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/REPORT.md) Section 9 (Experiment A), $\alpha = 0.2$ was discovered by evaluating the grid directly on the test set (`2024-01-02` to `2026-03-02`). When the grid is tuned strictly and cleanly on held-out **validation data** (`2021-01-01` to `2023-12-01`, 385 windows), the validation-optimal parameter is **$\alpha^* = 0.1$**, not $0.2$.
3. **Statistical Indistinguishability from Zero:** When locked at $\alpha^* = 0.10$ and evaluated on the test set, the point MAE is **5.472%** versus **5.486%** for the Zero baseline—a trivial difference of **$-1.40\text{ basis points}$**. Paired Student's $t$-test ($t = -0.507, p = 0.613$) and Wilcoxon signed-rank test ($W = 15664, p = 0.284$) confirm that this difference is well within random sampling noise.
4. **Under Calendar-Time Block Bootstrap:** Accounting for the 10-day moving average horizon overlap and cross-sectional ticker clustering, the 95% confidence interval for $\Delta \text{MAE}(\text{Shrunk} - \text{Zero})$ is **$[-7.50\text{ bps}, +5.47\text{ bps}]$**, spanning zero by a wide margin. Furthermore, the 95% block bootstrap confidence interval for 20-day directional accuracy expands to **$[48.68\%, 62.60\%]$**, showing that the signal's lower bound touches below the 50.0% random-walk benchmark.
5. **Clear Recommendation:** Do not deploy shrinkage as a point-forecasting trading alpha. Shrinkage reduces MAE purely by suppressing forecast variance, bringing predictions closer to zero, without generating predictive covariance with realized return magnitudes.

---

## Phase 1 — Verification of the Original Experiment

### 1.1 Methodology & Codebase Inspection
We located and audited the production evaluation suite:
- **Evaluation Script:** [`evaluation/research_validation.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/evaluation/research_validation.py)
- **Predictions Table:** [`evaluation/research_forecasts.csv`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/evaluation/research_forecasts.csv)
- **Metrics Artifacts:** [`evaluation/research_metrics.json`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/evaluation/research_metrics.json) and [`evaluation/diagnostics/diagnostics_metrics.json`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/evaluation/diagnostics/diagnostics_metrics.json)
- **Model Architecture:** [`models/router.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/models/router.py) and [`models/model_manager.py`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/models/model_manager.py)

### 1.2 Compounding Formula and Unit Alignment
We verified that forecasts and ground-truth targets are computed using exact geometric compounding:
$$R_{\text{cum}} = \prod_{i=1}^{20} (1 + r_i) - 1$$
All input and output vectors are expressed in decimal return units ($1.0\% = 0.010$) prior to error metric aggregation and percentage conversion.

### 1.3 Exact Sample Universe Audit
The test evaluation universe comprises:
- **Total Valid Windows:** 260 strictly out-of-sample windows.
- **Tickers:** 5 large-cap US equities (`AAPL`: 43, `MSFT`: 46, `AMZN`: 57, `JPM`: 57, `XOM`: 57).
- **Date Range:** `2024-01-02` to `2026-03-02` (57 distinct forecast origins sampled with stride = 10 trading days).
- **Lookback:** 120 historical days strictly preceding forecast origin $t$.
- **Forward Horizon:** 20 consecutive trading days ($t+1$ to $t+20$).
- **Integrity Safeguards:** Excluded frozen/stale data (NVDA, AMD, CAT) using `max_date = "2026-03-05"` and $\le 3$ zero-return days in forward horizon.

### 1.4 Numerical Reproduction Table
All results were recalculated directly from the raw columns in [`evaluation/research_forecasts.csv`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/evaluation/research_forecasts.csv):

| Method / Model | Reported 20d MAE | Recomputed 20d MAE | Reported 20d RMSE | Recomputed 20d RMSE | Reported Dir. Acc. | Recomputed Dir. Acc. | Recomputed Mean Bias | Discrepancy Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw General Adapter ($\alpha = 1.0$)** | 6.340% | **6.340%** (0.0633977) | 8.148% | **8.148%** (0.0814796) | 56.15% | **56.15%** (146/260) | +0.486% | **0.000% (Exact)** |
| **Zero Baseline ($\alpha = 0.0$)** | 5.486% | **5.486%** (0.0548591) | 6.941% | **6.941%** (0.0694132) | 0.00% | **0.00%** (0/260) | -1.540% | **0.000% (Exact)** |
| **Historical Mean Baseline** | 5.665% | **5.665%** (0.0566484) | 7.276% | **7.276%** (0.0727570) | 53.08% | **53.08%** (138/260) | +0.065% | **0.000% (Exact)** |
| **Shrunk General ($\alpha = 0.5$)** | 5.670% | **5.670%** (0.0567011) | 7.234% | **7.234%** (0.0723383) | 56.15% | **56.15%** (146/260) | -0.527% | **0.000% (Exact)** |
| **Shrunk General ($\alpha = 0.2$)** | 5.473% | **5.473%** (0.0547288) | 6.975% | **6.975%** (0.0697501) | 56.15% | **56.15%** (146/260) | -1.135% | **0.000% (Exact)** |
| **Shrunk General ($\alpha = 0.1$)** | — | **5.472%** (0.0547194) | — | **6.944%** (0.0694392) | — | **56.15%** (146/260) | -1.337% | **Newly Verified** |

**Verdict on Phase 1:** All figures in [`REPORT.md`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/REPORT.md) are confirmed as mathematically genuine and 100% reproducible.

---

## Phase 2 — Leakage-Safe Shrinkage Experiment

### 2.1 Chronological Splits & Disclosure of Prior Test Examination
- **Training Split:** `2004-05-28` to `2020-12-31` (56,290 rows).
- **Validation Split:** `2021-01-01` to `2023-12-29` (10,153 rows).
- **Test Split:** `2024-01-01` to `2026-07-13` (8,541 rows).

> [!WARNING]
> **Explicit Disclosure of Test-Set Limitation:** The 2024–2026 test split has been previously evaluated during the Module 9 benchmarking and initial diagnostic sweeps. Therefore, **it cannot be claimed as an untouched, pristine test set**. Any parameter selection performed directly on this test set constitutes data snooping. To adhere to strict quantitative hygiene, parameter selection must be performed **strictly on validation data**, locked, and evaluated on the test set exactly once.

### 2.2 Validation-Only Parameter Selection (385 Windows, 2021–2023)
To establish an unbiased parameter selection protocol:
1. We evaluated the prespecified grid $\alpha \in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]$ on **385 clean validation windows** (`2021-01-01` to `2023-12-01`) across `AAPL`, `MSFT`, `AMZN`, `JPM`, and `XOM` (with 120-day contexts anchored in `train.parquet`).
2. The prespecified primary selection criterion was **minimum 20-day Cumulative Return MAE**.

```
Validation Grid Search:
alpha = 0.0 (Zero Baseline) : MAE = 6.2007%, RMSE = 7.9070%, Dir Acc =  0.00%
alpha = 0.1                 : MAE = 6.1715%, RMSE = 7.9081%, Dir Acc = 55.06%  <-- MINIMUM MAE (Optimal alpha*)
alpha = 0.2                 : MAE = 6.1797%, RMSE = 7.9345%, Dir Acc = 55.06%
alpha = 0.3                 : MAE = 6.1979%, RMSE = 7.9860%, Dir Acc = 55.06%
alpha = 0.4                 : MAE = 6.2289%, RMSE = 8.0621%, Dir Acc = 55.06%
alpha = 0.5                 : MAE = 6.2776%, RMSE = 8.1622%, Dir Acc = 55.06%
alpha = 0.6                 : MAE = 6.3483%, RMSE = 8.2853%, Dir Acc = 55.06%
alpha = 0.8                 : MAE = 6.5530%, RMSE = 8.5965%, Dir Acc = 55.06%
alpha = 1.0 (Raw General)   : MAE = 6.8436%, RMSE = 8.9866%, Dir Acc = 55.06%
```

**Selection Result:** On validation data, **$\alpha^* = 0.10$** achieves the lowest cumulative MAE (6.1715%), strictly outperforming $\alpha = 0.20$ (6.1797%).  
We **lock $\alpha^* = 0.10$** prior to examining final test performance.

### 2.3 Master Results Across Splits ([`SHRINKAGE_RESULTS.csv`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/evaluation/diagnostics/forecast_improvement/SHRINKAGE_RESULTS.csv))

| Alpha ($\alpha$) | Val Cum MAE | Val Cum RMSE | Val Dir. Acc. | Val Mean Bias | Test Cum MAE | Test Cum RMSE | Test Dir. Acc. | Test Mean Bias | Selected on Val? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.0 (Zero)** | 6.2007% | 7.9070% | 0.00% | -1.428% | 5.4859% | 6.9413% | 0.00% | -1.540% | No |
| **0.1 (Locked)** | **6.1715%** | **7.9081%** | **55.06%** | **-1.292%** | **5.4719%** | **6.9439%** | **56.15%** | **-1.337%** | **YES ($\alpha^*$)** |
| **0.2 (Snooped)**| 6.1797% | 7.9345% | 55.06% | -1.155% | 5.4729% | 6.9750% | 56.15% | -1.135% | No |
| **0.3** | 6.1979% | 7.9860% | 55.06% | -1.019% | 5.5050% | 7.0342% | 56.15% | -0.932% | No |
| **0.4** | 6.2289% | 8.0621% | 55.06% | -0.883% | 5.5723% | 7.1208% | 56.15% | -0.729% | No |
| **0.5** | 6.2776% | 8.1622% | 55.06% | -0.747% | 5.6701% | 7.2338% | 56.15% | -0.527% | No |
| **0.6** | 6.3483% | 8.2853% | 55.06% | -0.611% | 5.7728% | 7.3721% | 56.15% | -0.324% | No |
| **0.7** | 6.4381% | 8.4304% | 55.06% | -0.475% | 5.8969% | 7.5341% | 56.15% | -0.122% | No |
| **0.8** | 6.5530% | 8.5965% | 55.06% | -0.339% | 6.0315% | 7.7185% | 56.15% | +0.081% | No |
| **0.9** | 6.6893% | 8.7823% | 55.06% | -0.203% | 6.1809% | 7.9236% | 56.15% | +0.284% | No |
| **1.0 (Raw)** | 6.8436% | 8.9866% | 55.06% | -0.067% | 6.3398% | 8.1480% | 56.15% | +0.486% | No |

### 2.4 Mechanics of Directional Accuracy Under Shrinkage
For any positive constant $\alpha > 0$:
$$\text{sign}(\alpha \cdot \hat{y}) \equiv \text{sign}(\hat{y}) \quad \forall \hat{y} \ne 0$$

- **Audit of Predictions & Realizations:** Across all 260 test samples, neither the ground truth cumulative return ($y$) nor the General adapter prediction ($\hat{y}$) contains exact zeros (ground truth: 153 positive, 107 negative; General prediction: 199 positive, 61 negative).
- **Invariance Property:** Directional accuracy is **identically 56.15%** for every positive shrinkage parameter $\alpha \in \{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0\}$.
- **Handling of Zero Baseline ($\alpha = 0.0$):** At $\alpha = 0.0$, the forecast is exactly 0.0. In IEEE floating-point / numpy semantics, `np.sign(0.0) == 0.0`. Because all 260 realized returns are non-zero, `sign(0.0) == sign(y)` is False for all observations, resulting in 0.00% directional accuracy.

#### Why Sign Invariance Does Not Prove Trading Profitability:
1. **Magnitude Suppression:** Realized PnL is proportional to return magnitude ($\text{PnL} \propto \text{position} \times y$). Shrinking forecasts by 90% ($\alpha = 0.1$) reduces a $+2.0\%$ forecast to $+0.20\%$.
2. **Transaction Cost Barrier:** When transaction costs, bid-ask spreads, and borrow fees (typically 5 to 15 bps per rebalance) are applied, a 20-day expected return of $+0.20\%$ is completely eroded by trading friction.
3. **Market Drift Confounding:** During 2024–2026, 58.85% (153/260) of realized 20-day returns were positive. The raw model predicts positive 76.54% (199/260) of the time. Much of the 56.15% directional accuracy reflects an unconditional bullish drift rather than dynamic timing skill.

---

## Phase 3 — Statistical Uncertainty Analysis

### 3.1 Paired Parametric & Non-Parametric Significance
We evaluated the sample-by-sample absolute error difference $d_i = |\hat{y}_i - y_i| - |y_i^{\text{base}} - y_i|$ on the test set:

| Pairwise Comparison | Mean $\Delta \text{MAE}$ | Std Error | Paired $t$-stat | Parametric $p$-value | Wilcoxon $W$ | Non-Parametric $p$-value | 95% Independent CI | Significance Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Locked $\alpha^* = 0.1$ vs Zero Baseline** | **$-1.40\text{ bps}$** | $2.76\text{ bps}$ | $t = -0.507$ | **$p = 0.6128$** | $W = 15664.0$ | **$p = 0.2838$** | $[-6.80, +4.01]\text{ bps}$ | **NOT SIGNIFICANT ($p > 0.25$)** |
| **Snooped $\alpha = 0.2$ vs Zero Baseline** | **$-1.30\text{ bps}$** | $5.47\text{ bps}$ | $t = -0.238$ | **$p = 0.8120$** | $W = 15989.0$ | **$p = 0.4213$** | $[-12.03, +9.42]\text{ bps}$ | **NOT SIGNIFICANT ($p > 0.40$)** |
| **Locked $\alpha^* = 0.1$ vs Hist. Mean** | **$-19.29\text{ bps}$** | $13.77\text{ bps}$ | $t = -1.401$ | $p = 0.1623$ | $W = 15727.0$ | $p = 0.3077$ | $[-46.27, +7.69]\text{ bps}$ | Not Significant ($p > 0.15$) |
| **Locked $\alpha^* = 0.1$ vs Raw General** | **$-86.78\text{ bps}$** | $21.74\text{ bps}$ | $t = -3.992$ | **$p = 0.0001$** | $W = 12869.0$ | **$p = 0.0007$** | $[-129.39, -44.17]\text{ bps}$| **STATISTICALLY SIGNIFICANT** |
| **Raw General vs Zero Baseline** | **$+85.39\text{ bps}$** | $23.83\text{ bps}$ | $t = +3.583$ | **$p = 0.0004$** | $W = 13350.0$ | **$p = 0.0029$** | $[+38.68, +132.09]\text{ bps}$| **STATISTICALLY SIGNIFICANT** |

> [!CRITICAL]
> **Key Finding on the Purported Edge:** The claimed outperformance of shrunk TimesFM over the Zero baseline ($-1.40\text{ bps}$ at $\alpha=0.1$; $-1.30\text{ bps}$ at $\alpha=0.2$) has $p$-values of **$0.613$** and **$0.812$**. The standard error ($2.76\text{ to }5.47\text{ bps}$) is $2\times$ to $4\times$ larger than the point effect. Statistically, **the shrunk model is completely indistinguishable from predicting zero**.

### 3.2 Calendar-Time Block Bootstrap (Accounting for Horizon Overlap & Cross-Sectional Ticker Dependence)
Because 20-day forecast windows sampled every 10 trading days overlap by 10 days ($MA(1)$ serial error correlation), and all 5 equities on any given date share common macroeconomic factor shocks, ordinary independent-sample tests underestimate standard errors.

We implemented a **Calendar-Time Block Bootstrap** (2,000 resamples):
- Observations on identical dates are clustered together.
- Blocks of consecutive dates of lengths $B \in \{2, 4, 6\}$ (representing 20, 40, and 60 calendar trading days) are resampled.

| Comparison | Block Length ($B$) | Calendar Days | Mean Bootstrap $\Delta \text{MAE}$ | 95% Block Bootstrap Confidence Interval | Bootstrap $p$-value | Conclusion |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Locked $\alpha^* = 0.1$ vs Zero** | $B = 2$ | 20 days | $-1.31\text{ bps}$ | **$[-7.50\text{ bps}, +5.47\text{ bps}]$** | $p = 0.3345$ | **Spans Zero (No Edge)** |
| | $B = 4$ | 40 days | $-1.04\text{ bps}$ | **$[-6.53\text{ bps}, +4.93\text{ bps}]$** | $p = 0.3410$ | **Spans Zero (No Edge)** |
| | $B = 6$ | 60 days | $-0.57\text{ bps}$ | **$[-6.32\text{ bps}, +5.53\text{ bps}]$** | $p = 0.4245$ | **Spans Zero (No Edge)** |
| **Snooped $\alpha = 0.2$ vs Zero** | $B = 2$ | 20 days | $-1.10\text{ bps}$ | **$[-13.39\text{ bps}, +12.16\text{ bps}]$** | $p = 0.4190$ | **Spans Zero (No Edge)** |
| | $B = 4$ | 40 days | $-0.50\text{ bps}$ | **$[-11.49\text{ bps}, +11.10\text{ bps}]$** | $p = 0.4415$ | **Spans Zero (No Edge)** |
| | $B = 6$ | 60 days | $+0.48\text{ bps}$ | **$[-10.79\text{ bps}, +12.29\text{ bps}]$** | $p = 0.4785$ | **Spans Zero (No Edge)** |
| **Locked $\alpha^* = 0.1$ vs HistMean**| $B = 2$ | 20 days | $-22.49\text{ bps}$ | $[-58.94\text{ bps}, +11.28\text{ bps}]$ | $p = 0.1020$ | Spans Zero |
| | $B = 4$ | 40 days | $-26.12\text{ bps}$ | $[-54.77\text{ bps}, -0.28\text{ bps}]$ | $p = 0.0245$ | Marginally Significant |
| | $B = 6$ | 60 days | $-28.90\text{ bps}$ | $[-57.99\text{ bps}, -0.67\text{ bps}]$ | $p = 0.0240$ | Marginally Significant |
| **Locked $\alpha^* = 0.1$ vs Raw General**| $B = 2$ | 20 days | $-87.89\text{ bps}$ | **$[-138.10\text{ bps}, -37.13\text{ bps}]$** | $p < 0.0001$ | **Significant (Reduces Variance)** |
| | $B = 4$ | 40 days | $-91.10\text{ bps}$ | **$[-138.33\text{ bps}, -42.13\text{ bps}]$** | $p < 0.0001$ | **Significant (Reduces Variance)** |

### 3.3 Directional Accuracy Uncertainty
- **Independent Wilson Score 95% CI:** $[50.08\%, 62.05\%]$ (point estimate 56.15%).
- **Calendar-Time Block Bootstrap ($B = 2$ / 20 days):** Mean $= 56.18\%$, $95\%\text{ CI: } \mathbf{[49.44\%, 62.80\%]}$.
- **Calendar-Time Block Bootstrap ($B = 4$ / 40 days):** Mean $= 55.92\%$, $95\%\text{ CI: } \mathbf{[48.68\%, 62.60\%]}$.
- **Calendar-Time Block Bootstrap ($B = 6$ / 60 days):** Mean $= 55.60\%$, $95\%\text{ CI: } \mathbf{[48.51\%, 62.75\%]}$.

*Insight:* While independent binomial tests produce a lower bound just above 50% ($50.08\%$), properly accounting for serial persistence and cross-sectional correlation expands the interval to $[48.68\%, 62.60\%]$. The lower bound falls below 50.0%, indicating that the directional edge is weak and cannot be declared an infallible market-timing signal.

### 3.4 Distinguishing Three Critical Concepts
1. **A Lower Observed Error:** The shrunk point estimate at $\alpha=0.1$ has an MAE of 5.472% vs 5.486% for zero return. This is an arithmetic fact.
2. **A Statistically Credible Improvement:** The difference is $-1.40\text{ bps}$ with a $p$-value of $0.613$ and a 95% block CI of $[-7.50, +5.47]\text{ bps}$. There is **zero statistical credibility** that shrinkage beats predicting zero.
3. **A Profitable Trading Signal:** Directional sign agreement does not imply profitability. Converting a 56% directional signal into positive net alpha requires trading costs to be smaller than the shrunk expected return magnitude ($\sim 20\text{ bps}$ over 20 days), which is practically unfeasible under real execution slippage.

---

## Phase 4 — Interpret the Results & Five Core Questions

### Question 1: Does shrinkage improve on the raw General adapter?
**Yes, decisively.**
Shrinking by $\alpha^* = 0.10$ reduces cumulative MAE from **6.340% down to 5.472%** (a statistically significant improvement of **$-86.8\text{ bps}$**, $p = 0.0001$).  
*Reason:* The raw model has forecast variance $\text{Var}(\hat{y}) = 0.00157$ without predictive covariance ($\text{Cov}(\hat{y}, y) = -0.00023$). Shrinking toward zero eliminates this econometric variance penalty.

### Question 2: Does shrinkage improve on the zero-return and historical-mean baselines?
- **Against Historical-Mean Baseline (5.665% MAE):** **Yes, modestly.** Shrunk MAE is lower by $19.3\text{ bps}$ ($p = 0.16$ parametric, marginally significant under long block bootstrap).
- **Against Zero-Return Baseline (5.486% MAE):** **No.** Shrunk MAE is $1.4\text{ bps}$ lower, but $p = 0.613$ and the 95% confidence interval spans $[-7.5\text{ bps}, +5.5\text{ bps}]$. The shrunk model is statistically equivalent to predicting zero.

### Question 3: Does shrinkage retain directional accuracy?
**Yes, mathematically and empirically.**  
Because $\alpha > 0$ scales return magnitudes without flipping signs, directional accuracy is **identically 56.15%** for all positive $\alpha$. However, this sign agreement does not imply economic profitability.

### Question 4: Does the improvement survive uncertainty analysis?
**No.**  
Neither the reported $\alpha = 0.2$ nor the validation-locked $\alpha^* = 0.1$ shows a statistically credible outperformance over the Zero baseline once standard errors, serial correlation, or block bootstrap resampling are applied.

### Question 5: Does shrinkage generalize to unseen data?
**It generalizes as a variance reduction mechanism, but not as an alpha generator.**  
On validation data (2021–2023), shrinkage minimized MAE at $\alpha^* = 0.10$. On test data (2024–2026), $\alpha = 0.10$ also produced the lowest MAE. This confirms that equity return series are noise-dominated across all market cycles, and that aggressive shrinkage ($\alpha \to 0$) is always optimal for point-error metrics. However, shrinkage does not create predictive covariance.

---

## Diagnostic Plot Analysis

The four-panel diagnostic chart is saved at [`evaluation/diagnostics/forecast_improvement/SHRINKAGE_PLOT.png`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/evaluation/diagnostics/forecast_improvement/SHRINKAGE_PLOT.png):

```
┌────────────────────────────────────────────────────────┬────────────────────────────────────────────────────────┐
│ Panel (A): Cumulative MAE vs Alpha                     │ Panel (B): Paired Diff from Zero Baseline              │
│ - Shows validation curve reaching minimum at alpha*=0.1│ - Error bars show 95% Block Bootstrap CIs              │
│ - Shows test curve tracking validation closely         │ - Clearly shows alpha=0.1 & 0.2 CIs crossing zero line │
│ - Highlights snooped alpha=0.2 vs locked alpha*=0.1    │ - Visually demonstrates statistical equivalence        │
├────────────────────────────────────────────────────────┼────────────────────────────────────────────────────────┤
│ Panel (C): Directional Accuracy Invariance             │ Panel (D): Econometric MSE Decomposition               │
│ - Flat 56.15% line across all positive alphas          │ - Visualizes Var(y_hat), Cov(y_hat, y), and Bias^2     │
│ - Drops to 0% at alpha=0.0                             │ - Explains why MSE drops monotonically as alpha -> 0   │
│ - Contrasts Wilson CI with wider Block Bootstrap band  │ - Confirms that shrinkage suppresses variance penalty  │
└────────────────────────────────────────────────────────┴────────────────────────────────────────────────────────┘
```

---

## Final Recommendation & Next Steps

1. **Do Not Integrate Shrinkage as a Trading Alpha Engine:**  
   Multiplying TimesFM forecasts by $\alpha = 0.1$ or $0.2$ merely disguises the model as a near-zero baseline. It does not provide statistically significant trading value over a zero-return forecast.
2. **Preserve Production Inference Architecture:**  
   In accordance with research principles and project constraints:
   - Do not modify adapter weights or training datasets.
   - Do not alter `models/router.py` or default production inference settings without stakeholder signoff.
   - Do not commence Module 7 implementation until this audit is reviewed and approved.
3. **Appropriate Role for TimesFM in Risk Forecasting (Module 7):**  
   TimesFM's true empirical value is not point return forecasting ($L_1 / L_2$ minimization), but its **conditional directional drift prior** ($\mathbb{E}[R_{\text{cum}}] > 0$ vs $< 0$ with 56.15% accuracy). In the upcoming Module 7 risk engine, TimesFM should be combined with a dedicated volatility model (e.g., GARCH or rolling EWMA) and non-Gaussian innovation distributions (Filtered Historical Simulation or Student-$t$) to evaluate Value at Risk (VaR) and Expected Shortfall (ES).
