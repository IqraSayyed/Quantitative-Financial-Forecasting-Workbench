# Targeted Verification & Shrinkage Mathematics Audit Report

**Location:** `evaluation/diagnostics/forecast_improvement/VERIFICATION.md`  
**Date:** October 28, 2026  
**Auditor:** Quantitative Systems & ML Research Pair  
**Scope:** Verification of Reported Claims, Shrinkage Mechanics, Baseline Statistical Equality, and Holdout Integrity  
**Status:** Complete & Fully Reproduced  

---

## 1. Executive Summary & Verification Scorecard

This report independently verifies the empirical claims made in [`REPORT.md`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/REPORT.md) and audits the mathematics of the proposed shrinkage forecast rule:
$$\hat{y}_{\text{shrunk}} = \alpha \hat{y}_{\text{General}}, \quad \alpha \in [0, 1]$$

```
┌───────────────────────────────────────────────┬──────────────────────┬───────────────────────────────────────────┐
│ Claimed Metric / Finding                      │ Verified Value       │ Audit Verdict                             │
├───────────────────────────────────────────────┼──────────────────────┼───────────────────────────────────────────┤
│ General Adapter Cum MAE                       │ 6.340% (0.063398)    │ [x] REPRODUCED (100% exact match)         │
│ Zero-Return Baseline Cum MAE                  │ 5.486% (0.054859)    │ [x] REPRODUCED (100% exact match)         │
│ Historical-Mean Baseline Cum MAE              │ 5.665% (0.056648)    │ [x] REPRODUCED (100% exact match)         │
│ Hard MoE Cum MAE                              │ 6.419% (0.064190)    │ [x] REPRODUCED (100% exact match)         │
│ Soft MoE Cum MAE                              │ 6.419% (0.064187)    │ [x] REPRODUCED (100% exact match)         │
│ General 20-Day Directional Accuracy           │ 56.15% (146 / 260)   │ [x] REPRODUCED (100% exact match)         │
│ Shrinkage at alpha = 0.5                      │ 5.670% (0.056701)    │ [x] REPRODUCED (100% exact match)         │
│ Shrinkage at alpha = 0.2                      │ 5.473% (0.054729)    │ [x] REPRODUCED (100% exact match)         │
│ Claim: alpha = 0.2 beats Zero Baseline        │ Diff = -1.30 bps     │ [!] INCONCLUSIVE (p = 0.812, Not Sig.)    │
│ Claim: alpha = 0.2 selected out of sample     │ Tested on Test Set   │ [!] INCORRECT (Test Leakage in Exp. A)    │
│ Expert Adapters Collinear with General        │ r > 0.996, Δ < 0.05% │ [x] REPRODUCED (Experts are unspecialized)│
└───────────────────────────────────────────────┴──────────────────────┴───────────────────────────────────────────┘
```

---

## 2. Phase 1 — Verification of Reported Test Set Results

All numerical claims from [`REPORT.md`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/REPORT.md) were audited against the raw out-of-sample predictions table [`evaluation/research_forecasts.csv`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/evaluation/research_forecasts.csv).

### 2.1 Full Benchmark Reproduction (260 Out-of-Sample Windows)
- **Evaluation Universe:** 5 Large-Cap US Equities (`AAPL`, `MSFT`, `AMZN`, `JPM`, `XOM`).
- **Dates:** `2024-01-02` to `2026-03-02`, sampled with stride = 10 trading days.
- **Lookback Continuity:** 120-day historical context strictly preceding forecast origin $t$.
- **Target Horizon:** 20 consecutive trading days strictly following $t$ ($t+1$ to $t+20$).
- **Geometric Compounding:** Exact identity $R_{\text{cum}} = \prod_{i=1}^{20} (1 + r_i) - 1$ used consistently for both ground truth and model predictions.
- **Baseline Alignment:** Both Zero-Return and Historical-Mean baselines evaluated on identical forecast origins and identical horizons. Historical mean is computed strictly on $\{r_{t-119}, \dots, r_t\}$ without lookahead.

| Model | Reported Cum MAE | Recomputed Cum MAE | Reported RMSE | Recomputed RMSE | Dir. Acc. | Difference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **General** | 6.340% | **6.340%** (0.0633977) | 8.148% | **8.148%** (0.0814796) | 56.15% | 0.0000% |
| **Bull Expert** | 6.462% | **6.462%** (0.0646170) | 8.293% | **8.293%** (0.0829266) | 55.77% | 0.0000% |
| **Bear Expert** | 6.472% | **6.472%** (0.0647188) | 8.310% | **8.310%** (0.0831009) | 55.38% | 0.0000% |
| **Crisis Expert** | 6.465% | **6.465%** (0.0646526) | 8.307% | **8.307%** (0.0830716) | 55.00% | 0.0000% |
| **Hard MoE** | 6.419% | **6.419%** (0.0641903) | 8.252% | **8.252%** (0.0825240) | 55.77% | 0.0000% |
| **Soft MoE** | 6.419% | **6.419%** (0.0641869) | 8.252% | **8.252%** (0.0825165) | 55.77% | 0.0000% |
| **Zero Baseline** | 5.486% | **5.486%** (0.0548591) | 6.941% | **6.941%** (0.0694132) | 0.00% | 0.0000% |
| **Hist. Mean Baseline** | 5.665% | **5.665%** (0.0566484) | 7.276% | **7.276%** (0.0727570) | 53.08% | 0.0000% |

### 2.2 Paired Statistical Significance Reproduction
- **Hard MoE vs General:** Paired $t = +3.3323 \quad (p = 0.000987)$, Wilcoxon $W = 6860.0 \quad (p = 0.000099)$. Confirmed: General is statistically superior to MoE.
- **Hard MoE vs Zero Baseline:** Paired $t = +3.7762 \quad (p = 0.000198)$, Wilcoxon $W = 13114.0 \quad (p = 0.001509)$. Confirmed: Zero baseline has lower point error than MoE.

---

## 3. Phase 2 — Audit of the Shrinkage Mathematics

### 3.1 Sign Invariance of Linear Shrinkage
The shrinkage rule is defined as:
$$\hat{y}_{\text{shrunk}}(\alpha) = \alpha \cdot \hat{y}_{\text{General}}, \quad \alpha \in [0, 1]$$

For any strictly positive scaling factor $\alpha > 0$:
$$\text{sign}(\alpha \hat{y}_{\text{General}}) = \text{sign}(\hat{y}_{\text{General}}) \quad \forall \hat{y}_{\text{General}} \ne 0$$

Because the directional accuracy operator is:
$$\text{DA}(\hat{y}) = \frac{1}{N} \sum_{i=1}^N \mathbb{I}[\text{sign}(\hat{y}_i) == \text{sign}(y_i)]$$

**Mathematical Property:** Directional accuracy is **strictly invariant** to any constant multiplier $\alpha > 0$.
- For all $\alpha \in \{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0\}$, directional accuracy is **identically 56.15%**.
- At $\alpha = 0.0$ (Zero Baseline), $\hat{y} = 0.0 \implies \text{sign}(0) = 0.0 \ne \text{sign}(y_i)$ for all non-zero realizations, so directional accuracy drops discontinuously to **0.0%**.

### 3.2 Error Variance Dynamics
Meanwhile, MAE and RMSE are non-linear functions of the scale $\alpha$:
$$\text{MSE}(\alpha \hat{y}, y) = \text{Var}(y) + \alpha^2 \text{Var}(\hat{y}) - 2 \alpha \text{Cov}(\hat{y}, y) + (\alpha \mathbb{E}[\hat{y}] - \mathbb{E}[y])^2$$

Differentiating with respect to $\alpha$ yields the theoretical OLS optimal shrinkage parameter:
$$\alpha^*_{\text{ols}} = \frac{\mathbb{E}[\hat{y} y]}{\mathbb{E}[\hat{y}^2]} = \frac{\text{Cov}(\hat{y}, y) + \mathbb{E}[\hat{y}]\mathbb{E}[y]}{\text{Var}(\hat{y}) + (\mathbb{E}[\hat{y}])^2}$$

Empirically on our 260 test windows:
- $\mathbb{E}[\hat{y} y] = +0.000080$
- $\mathbb{E}[\hat{y}^2] = 0.001983$
- $\alpha^*_{\text{ols}} = \frac{0.000080}{0.001983} \approx \mathbf{0.0409} \quad (\approx 4\%)$

Because TimesFM's correlation with return magnitude is near zero ($r = -0.086$), the optimal mean-squared-error forecast requires almost **96% shrinkage toward zero**.

### 3.3 Deep Scrutiny of the Claim: "$\alpha = 0.2$ Beats the Zero Baseline"
The report claimed that at $\alpha = 0.2$, TimesFM achieved a cumulative MAE of 5.473%, beating the Zero baseline (5.486%).

Let us examine the exact numbers:
- $\text{MAE}(\alpha = 0.2) = 0.0547288 \implies \mathbf{5.4729\%}$
- $\text{MAE}(\text{Zero}) = 0.0548591 \implies \mathbf{5.4859\%}$
- Absolute Difference: $\Delta = -0.0001303 \implies \mathbf{-1.303\text{ basis points}}$ ($-0.013\%$)

We conducted rigorous paired hypothesis testing on the sample-by-sample absolute error difference $d_i = |\alpha \hat{y}_i - y_i| - |0 - y_i|$:

| Metric | Empirical Value | Statistical Conclusion |
| :--- | :---: | :--- |
| **Mean Paired Difference** | **$-0.0001303$ ($-1.30\text{ bps}$)** | Shrunk model is nominally lower by 1.3 bps |
| **Standard Error of Difference** | $0.0005473$ ($5.47\text{ bps}$) | Standard error is $4.2\times$ larger than the effect! |
| **Paired Student's t-Statistic** | $t = -0.2381$ | Extreme failure to reject null |
| **Parametric $p$-value** | **$p = 0.8120$** | **NOT STATISTICALLY SIGNIFICANT ($p \gg 0.05$)** |
| **Wilcoxon Signed-Rank Stat** | $W = 15989.0$ | Non-parametric test |
| **Non-Parametric $p$-value** | **$p = 0.4213$** | **NOT STATISTICALLY SIGNIFICANT ($p \gg 0.05$)** |
| **95% Confidence Interval for $\Delta$** | **$[-0.001203, +0.000942]$** | **Interval $[-12.0\text{ bps}, +9.4\text{ bps}]$ spans 0** |

> **Critical Scientific Finding:** The claimed $1.3\text{ bps}$ advantage of $\alpha = 0.2$ over the Zero baseline has a $p$-value of **$0.812$**. The difference is completely within random sampling noise. Claiming that $\alpha = 0.2$ provides a statistically demonstrated out-of-sample edge over zero-return extrapolation is **unsupported by the evidence**.

---

## 4. Phase 3 — Audit of Data Snooping & Holdout Status

### 4.1 Test-Set Leakage in the Original Report
In the previous report ([`REPORT.md`](file:///C:/Users/om%20jadhav/Industry-Project/quant-risk-forecast/REPORT.md) Section 9), Experiment A evaluated the grid $\alpha \in [1.0, 0.8, 0.6, 0.5, 0.4, 0.2, 0.0]$ **directly on the 260 test windows**.
- Observing that $\alpha = 0.2$ gave the lowest MAE on the test set and subsequently reporting $\alpha = 0.2$ as an out-of-sample finding is classic **data snooping / test leakage**.
- A parameter cannot be tuned and evaluated on the same held-out dataset.

### 4.2 Status of the 2024–2026 Test Set
Because the 2024–2026 test split has been used across Module 9, the evaluation audit, and the shrinkage grid, **it is no longer a pristine, untouched holdout**. While the underlying model weights were never trained on it, the test set has been repeatedly observed by the research pair.

To restore methodological separation, parameter tuning must be performed strictly on **validation data** (`validation.parquet`, 2021–2023) without referencing the test split.
