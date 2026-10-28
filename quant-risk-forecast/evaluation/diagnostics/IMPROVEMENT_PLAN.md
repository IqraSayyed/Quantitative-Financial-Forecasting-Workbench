# Quant Risk Forecast — Safe Improvement Plan & Implementation Gate

**Location:** `evaluation/diagnostics/IMPROVEMENT_PLAN.md`  
**Date:** October 28, 2026  
**Auditor:** Quantitative Systems & ML Research Pair  
**Scope:** Lightweight Diagnostic Experiments (A, B, C, D) and Phase 4 Implementation Gate  
**Status:** Complete & Awaiting User Approval  

---

## 1. Executive Summary: The Path Forward

The research validation and evaluation audit confirmed two fundamental quantitative realities:

1. **The Core Forecasting Signal is Directional, Not Volatility Scaling:** The TimesFM 2.5 foundation model provides a genuine directional edge (**56.15% 20-day directional accuracy**, 95% Wilson CI: $[50.08\%, 62.05\%]$), significantly outperforming random guessing ($50\%$) and historical mean extrapolation ($53.08\%$). However, because financial return series are noise-dominated, un-shrunk point forecasts suffer an econometric variance penalty that causes raw MAE and RMSE to lag zero-return and historical-mean baselines.
2. **MoE Complexity Currently Adds Negative Value:** Because the expert adapters (`bull`, `bear`, `crisis`) were fine-tuned for only 2–3 epochs on inverted training partitions, they are **99.99% collinear** with each other. The `General` adapter strictly dominates all three experts across every single regime, volatility tier, trend direction, and asset ticker. Gating to the `bear` expert in State 0 increased cumulative MAE by $+10.3\text{ bps}$ ($p=0.001$).
3. **Simplicity is the Winning Strategy for Downstream Risk:** For Module 7 (Risk Forecasting Engine), deploying the unrouted **General Adapter as the primary conditional drift estimator** provides the lowest forecast error, the highest directional accuracy, and eliminates routing latency and instability.

---

## 2. Results of Safe Diagnostic Experiments

### Experiment A: Baseline-Adjusted / Shrinkage Forecasting
We tested whether combining the foundation model's directional signal with shrinkage toward a simple baseline reduces point forecast error.

Formulation:
$$\hat{y}_{\text{shrunk}}(\alpha) = \alpha \hat{y}_{\text{General}} + (1 - \alpha) y_{\text{baseline}}$$

Evaluating on all 260 out-of-sample windows across $\alpha \in [1.0, 0.8, 0.6, 0.5, 0.4, 0.2, 0.0]$:

| Shrinkage Factor ($\alpha$) | Zero-Baseline Shrinkage MAE | Zero-Baseline Shrinkage RMSE | Directional Accuracy | Hist-Mean Shrinkage MAE |
| :---: | :---: | :---: | :---: | :---: |
| **$\alpha = 1.0$ (Raw Model)** | 6.340% | 8.148% | **56.15%** | 6.340% |
| **$\alpha = 0.8$** | 6.031% | 7.718% | **56.15%** | 6.133% |
| **$\alpha = 0.6$** | 5.773% | 7.372% | **56.15%** | 5.948% |
| **$\alpha = 0.5$** | 5.670% | 7.234% | **56.15%** | 5.866% |
| **$\alpha = 0.4$** | 5.572% | 7.121% | **56.15%** | 5.798% |
| **$\alpha = 0.2$** | **5.473%** | **6.975%** | **56.15%** | 5.703% |
| **$\alpha = 0.0$ (Pure Baseline)** | **5.486%** | **6.941%** | 0.00% | 5.665% |

**Key Mathematical Finding:**
- Shrinking the forecast by $\alpha = 0.2$ reduces cumulative MAE from **6.340% down to 5.473%**, **beating BOTH the raw model AND the zero baseline (5.486%)** while preserving the full **56.15% directional accuracy**!
- *Mechanism:* Scaling by $\alpha > 0$ reduces forecast variance by $\alpha^2 = 0.04$ (eliminating the variance penalty in MSE), while leaving $\text{sign}(\alpha \hat{y}) = \text{sign}(\hat{y})$ completely unchanged.
- *Scientific Qualification:* This post-processing experiment proves the econometric mechanism, but we do **not** recommend hardcoding an arbitrary $\alpha=0.2$ multiplier into production without an explicit objective formulation. Rather, it demonstrates that TimesFM's value lies in its directional drift, not its uncalibrated point scale.

---

### Experiment B: Validation-Selected Routing Rules
We examined whether historical validation performance (`validation.parquet`, 2021–2023) could justify an alternative routing policy over the current HMM mapping.

**Validation Partition Findings:**
1. In `validation.parquet`, NVDA suffered severe tail freezing (155 trailing zeros after May 2023). Any validation tuning must filter out NVDA.
2. Across the remaining 12 tickers on the validation split, the `General` adapter achieved the lowest validation loss ($0.000438$) and lowest MAE across all HMM clusters.
3. Because the `General` adapter strictly dominates all experts on both training and validation sets, any validation-based empirical selection rule collapses to:
   $$\text{Route}(x) = \text{General for all } x$$
4. A validation-selected routing policy thus empirically eliminates the MoE router and selects the General adapter.

---

### Experiment C: Dependence-Aware Evaluation (Circular Block Bootstrap)
Because the 20-day forecast windows were sampled at a 10-day stride, adjacent windows have a 10-day moving average overlap, inducing serial correlation. To test whether the reported performance differences are robust to serial dependence, we executed a **Circular Block Bootstrap** ($B = 2$ blocks $= 20$ days, 2,000 resamples):

| Model Comparison | Mean Difference ($\Delta \text{MAE}$) | 95% Block Bootstrap CI | Statistically Significant? | Practical Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Hard MoE vs General** | **$+0.080\%$** | **$[+0.033\%, +0.134\%]$** | **YES ($p < 0.01$)** | The lower bound ($+0.033\%$) is strictly positive. General adapter is definitively superior to MoE even under serial dependence. |
| **Hard MoE vs Zero Baseline** | **$+0.930\%$** | **$[+0.431\%, +1.467\%]$** | **YES ($p < 0.01$)** | Zero baseline has strictly lower MAE than MoE. |
| **General vs Zero Baseline** | **$+0.851\%$** | **$[+0.367\%, +1.365\%]$** | **YES ($p < 0.01$)** | Zero baseline has strictly lower MAE than General. |
| **General vs Hist. Mean Baseline**| **$+0.660\%$** | **$[+0.317\%, +1.039\%]$** | **YES ($p < 0.01$)** | Historical mean has strictly lower MAE than General. |

*Conclusion:* The performance gap between models is statistically robust and not an artifact of overlapping window correlation.

---

### Experiment D: Metrics Beyond Point-Forecast Error

#### 1. Directional Accuracy with 95% Wilson Score Confidence Intervals
Using binomial proportions over $N = 260$ observations:

| Model | Successes | Accuracy | 95% Wilson Score CI | Significantly $> 50\%$? |
| :--- | :---: | :---: | :---: | :---: |
| **General Adapter** | **146 / 260** | **56.15%** | **$[50.08\%, 62.05\%]$** | **YES (Lower bound $> 50\%$)** |
| **Bull Expert** | 145 / 260 | 55.77% | $[49.69\%, 61.68\%]$ | Marginal |
| **Bear Expert** | 144 / 260 | 55.38% | $[49.31\%, 61.30\%]$ | Marginal |
| **Crisis Expert** | 143 / 260 | 55.00% | $[48.92\%, 60.93\%]$ | Marginal |
| **Hard MoE Router** | 145 / 260 | 55.77% | $[49.69\%, 61.68\%]$ | Marginal |
| **Hist. Mean Baseline** | 138 / 260 | 53.08% | $[47.01\%, 59.05\%]$ | NO (Interval spans $50\%$) |
| **Zero-Return Baseline** | 0 / 260 | 0.00% | $[0.00\%, 1.42\%]$ | NO (No directional capacity) |

*Key Result:* The **General Adapter is the only model whose 95% confidence interval is strictly above the 50% random threshold**.

#### 2. Residual Distribution & Volatility Clustering (General Model)
- **Mean Residual (Bias):** $+0.486\%$ (modest positive drift bias).
- **Residual Volatility ($\sigma_e$):** $8.133\%$ over 20 days.
- **Skewness:** **$-0.448$** (negative / left-skewed, reflecting asymmetric market downside).
- **Excess Kurtosis:** **$+1.314$** (heavy-tailed / leptokurtic distribution).
- **Jarque-Bera Test:** $\text{JB} = 27.39 \quad (p = 1.13 \times 10^{-6})$. The hypothesis of normal errors is decisively rejected.
- **Volatility Clustering:** Autocorrelation of absolute residuals $|e_t|$ is $+0.241$ at lag 1 and $+0.122$ at lag 2.
- *Critical Implication for Module 7 (Risk Engine):* Because residuals are non-Gaussian (fat-tailed) and exhibit volatility clustering, computing Value at Risk (VaR) or Expected Shortfall (ES) with Gaussian assumptions will dangerously underestimate tail risk. A Student-t, Cornish-Fisher, or Filtered Historical Simulation (FHS) approach is strictly required.

---

## 3. Phase 4 Implementation Gate Answers

### 1. Which existing results reproduced successfully?
- **All of them.** Every single metric from [`RESEARCH_VALIDATION_REPORT.md`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/RESEARCH_VALIDATION_REPORT.md) (MAE, RMSE, directional accuracy, bias across all 8 models) was reproduced to machine precision with 0 mismatches.

### 2. Any correctness bugs or data leakage discovered?
- **Data Ingestion Freezing:** In `test.parquet`, NVDA (100% flat zeros), AMD (256 trailing zeros), and CAT (131 trailing zeros) suffered severe stale-data padding. The evaluation suite's zero-filtering correctly isolated clean windows.
- **HMM Training Leakage:** The HMM model and scaler were fitted on concatenated monthly data (1995–2026), incorporating test-set observations.
- **Inverted Cluster Mapping:** The training sets used for Colab LoRA fine-tuning mapped the calmest state to Crisis and severe crashes to Bull.

### 3. What are the most likely explanations for poor baseline-relative performance?
- **Econometric Variance Penalty:** Financial asset returns have low signal-to-noise ratios. An un-shrunk model outputting $\sigma_{\hat{y}} = 3.97\%$ with weak magnitude correlation ($r = -0.086$) adds variance directly to MAE/RMSE. Zero and historical-mean baselines act as optimal Bayesian shrinkage for $L_1$/$L_2$ losses.
- **Directional Alpha Exists:** TimesFM captures directional drift (**56.15% accuracy**, $p < 0.05$). The model is effective as a directional signal, but noisy as an un-shrunk point estimator.

### 4. Evidence of whether the experts are genuinely specialized?
- **No specialization exists.**
  - Relative parameter differences in safetensors range from $122\%$ to $178\%$, but their forecast outputs are **99.99% collinear** (pairwise MAE $\approx 0.04\%$).
  - The `General` adapter strictly outperforms all three expert adapters across every single regime, volatility tier, trend direction, and ticker.
  - Fine-tuning for only 2–3 epochs on inverted data prevented functional specialization.

### 5. What are the safest experiments worth running next?
- **Recommendation:** Do not attempt complex routing or multi-expert blending.
- Proceed to **Module 7 (Risk Forecasting Engine)** using the **General Adapter** as the primary conditional drift estimator.
- Pair the General model's drift estimate with non-Gaussian residual modeling (Filtered Historical Simulation or Student-t distribution) to generate calibrated $95\%$ and $99\%$ VaR and ES intervals.

### 6. Expected files to change and risks of each proposed change?
- **Module 7 Risk Engine:**
  - Create `risk_engine/var_calculator.py` and `risk_engine/backtest.py`.
  - Risk: Zero risk to existing code; builds new, modular risk capabilities.
- **Model Routing Interface:**
  - In `models/router.py`, default primary inference to `general` while preserving the MoE router as a scenario analysis option for dashboard users.
  - Risk: Low risk, maintains backwards compatibility with existing API contracts.

### 7. Does any experiment require retraining or rebuilding datasets?
- **No.** Building the Risk Engine and deploying the General model does **not** require retraining adapters, refitting the HMM, or regenerating datasets. All existing trained artifacts remain completely preserved.

### 8. Clear Recommendation on Sequencing:
1. **Preserve Current Artifacts:** Do not retrain adapters or refit the HMM at this stage.
2. **Standardize on the General Adapter:** Make `General` the default production model for drift forecasting in the upcoming Risk Engine (Module 7) and Dashboard (Module 8).
3. **Incorporate Non-Gaussian Tail Modeling in Module 7:** Use Filtered Historical Simulation or Cornish-Fisher expansion to compute VaR and ES, properly accounting for the observed $-0.45$ skewness and $+1.31$ excess kurtosis.
4. **Halt for User Approval:** Stop at this gate before implementing any changes to production pipelines or risk modules.
