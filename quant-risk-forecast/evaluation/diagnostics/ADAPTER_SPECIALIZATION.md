# Quant Risk Forecast — LoRA Adapter Specialization & Subgroup Diagnostic Report

**Location:** `evaluation/diagnostics/ADAPTER_SPECIALIZATION.md`  
**Date:** October 28, 2026  
**Auditor:** Quantitative Systems & ML Research Pair  
**Scope:** LoRA Parameter Analysis, Output Divergence, and Granular Subgroup Evaluations  
**Status:** Complete & Fully Validated  

---

## 1. Executive Summary: Are the LoRA Experts Specialized?

### Definitive Answer: **NO.**
The empirical evidence across all 260 out-of-sample held-out windows demonstrates that **the regime-specific expert adapters (`bull`, `bear`, `crisis`) are NOT specialized in any economically or statistically meaningful sense.**

### Key Empirical Findings:
1. **Near-Perfect Output Collinearity:** While the safetensors adapter weights are physically distinct ($122\% - 178\%$ relative parameter distance), their forecast outputs on the 20-day horizon are **99.98% to 99.99% correlated** with each other. The average pairwise prediction difference between Bull, Bear, and Crisis adapters is only **0.040% to 0.059%** (less than half a basis point per day).
2. **Universal Dominance of the General Adapter:** In **every single subgroup tested**—across HMM states, volatility tiers, trend signs, market stress periods, and individual tickers—the unspecialized **`General` adapter achieved lower cumulative MAE and RMSE than the expert adapters**.
3. **Root Cause Identified in Training Metadata:** Inspection of `adapters/*/metrics.json` and `history.csv` revealed that the adapters were fine-tuned in Google Colab for only 2 to 3 epochs on datasets generated with an inverted cluster mapping:
   - The `crisis` adapter was trained on State 2 (the calmest, lowest-volatility regime in history).
   - The `bull` adapter was trained on a mixture of states including State 5 (the severe market crash).
   - The training loss barely shifted over 2 epochs (e.g., Bull train loss dropped from 0.000517 to 0.000514). The base model's autoregressive representation dominated the output, leaving the adapters functionally unspecialized.

---

## 2. LoRA Adapter Weights vs. Prediction Divergence

### 2.1 Physical Weight Distances (Safetensors Inspection)
We computed the relative Frobenius norm difference between the parameter matrices of all 4 adapters across all 40 PEFT projection layers (`lora_A` and `lora_B` targeting `qkv_proj`):

$$\text{Relative Difference}(A_1, A_2) = \frac{\sum_k \|W_{A_1}^{(k)} - W_{A_2}^{(k)}\|_F}{\sum_k \|W_{A_1}^{(k)}\|_F}$$

| Comparison Pair | Relative Weight Difference | Assessment |
| :--- | :---: | :--- |
| **`bull` vs `general`** | **127.83%** | Physically distinct trained weights |
| **`bear` vs `general`** | **122.39%** | Physically distinct trained weights |
| **`crisis` vs `general`** | **129.87%** | Physically distinct trained weights |
| **`bull` vs `bear`** | **130.88%** | Physically distinct trained weights |
| **`bull` vs `crisis`** | **146.16%** | Physically distinct trained weights |
| **`bear` vs `crisis`** | **178.15%** | Largest parameter separation |

### 2.2 Prediction-Space Divergence
Despite substantial separation in parameter space, the adapters generate virtually identical return predictions on out-of-sample data:

| Model Pair | 20-Day Return Forecast MAE | Max Absolute Difference | Pearson Correlation ($r$) |
| :--- | :---: | :---: | :---: |
| **General vs Bull Expert** | 0.284% (28.4 bps) | 2.581% | **0.9966** |
| **General vs Bear Expert** | 0.316% (31.6 bps) | 2.660% | **0.9963** |
| **General vs Crisis Expert** | 0.313% (31.3 bps) | 2.811% | **0.9962** |
| **Bull Expert vs Bear Expert** | **0.049% (4.9 bps)** | **0.342%** | **0.9999** |
| **Bull Expert vs Crisis Expert** | **0.059% (5.9 bps)** | **0.557%** | **0.9998** |
| **Bear Expert vs Crisis Expert** | **0.040% (4.0 bps)** | **0.293%** | **0.9999** |

*Takeaway:* The three regime-specific adapters are essentially indistinguishable in forecast space ($r > 0.9998$). The `General` adapter exhibits a small degree of independent behavior relative to the experts ($r \approx 0.996$), and that independent behavior consistently improves accuracy.

---

## 3. Subgroup Performance Breakdown

All evaluations use the exact identical 260 out-of-sample windows from `2024-01-02` to `2026-03-02`.

### 3.1 By HMM Latent State

| Subgroup | Sample Count ($N$) | Model | 20d Cum MAE | 20d Cum RMSE | Directional Acc | Mean Bias | Best Performer |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **State 0**<br/>*(Volatile Correction)* | **200** (76.9%) | **General**<br/>Bull Expert<br/>Bear Expert<br/>Crisis Expert<br/>Hard MoE<br/>*Zero Baseline*<br/>*Hist Mean* | **6.119%**<br/>6.216%<br/>6.222%<br/>6.217%<br/>6.222%<br/>*5.302%*<br/>*5.540%* | **7.990%**<br/>8.114%<br/>8.128%<br/>8.127%<br/>8.128%<br/>*6.809%*<br/>*7.181%* | **56.00%**<br/>56.00%<br/>55.50%<br/>55.00%<br/>55.50%<br/>*0.00%*<br/>*52.50%* | +1.172%<br/>+1.136%<br/>+1.132%<br/>+1.123%<br/>+1.132%<br/>-1.013%<br/>+0.683% | **Zero Baseline** (Overall)<br/>**General** (Neural) |
| **State 4**<br/>*(High-Beta Expansion)* | **60** (23.1%) | **General**<br/>Bull Expert<br/>Bear Expert<br/>Crisis Expert<br/>Hard MoE<br/>*Zero Baseline*<br/>*Hist Mean* | **7.077%**<br/>7.281%<br/>7.306%<br/>7.294%<br/>7.077%<br/>*6.098%*<br/>*6.082%* | **8.654%**<br/>8.862%<br/>8.895%<br/>8.881%<br/>8.654%<br/>*7.366%*<br/>*7.584%* | **56.67%**<br/>55.00%<br/>55.00%<br/>55.00%<br/>56.67%<br/>*0.00%*<br/>*55.00%* | -1.801%<br/>-1.761%<br/>-1.771%<br/>-1.750%<br/>-1.801%<br/>-3.296%<br/>-1.996% | **Hist Mean** (Overall)<br/>**General** (Neural) |

*Critical Observation:* In State 0, the MoE routed to `Bear Expert`. The Bear Expert produced **6.222% MAE**, whereas the unrouted `General` adapter achieved **6.119% MAE** and higher directional accuracy (56.0% vs 55.5%). The Bear expert failed to add value in the exact regime it was assigned to handle.

---

### 3.2 By Realized Volatility Tertiary (Context Std)

We partitioned the 260 samples into tertiaries based on the historical context annualized standard deviation:
- **Low Volatility:** $< 16.5\%$ annualized volatility ($N = 87$)
- **Medium Volatility:** $16.5\% - 24.0\%$ annualized volatility ($N = 86$)
- **High Volatility:** $> 24.0\%$ annualized volatility ($N = 87$)

| Volatility Tier | Sample Count | Model | 20d Cum MAE | 20d Cum RMSE | Directional Acc | Best Neural |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Low Volatility** | **87** | **General**<br/>Bull Expert<br/>Bear Expert<br/>Crisis Expert<br/>Hard MoE<br/>*Zero Baseline*<br/>*Hist Mean* | **4.790%**<br/>4.899%<br/>4.901%<br/>4.893%<br/>4.901%<br/>*4.325%*<br/>*4.285%* | **6.153%**<br/>6.241%<br/>6.245%<br/>6.237%<br/>6.245%<br/>*5.614%*<br/>*5.532%* | **63.22%**<br/>62.07%<br/>60.92%<br/>59.77%<br/>60.92%<br/>*0.00%*<br/>*57.47%* | **General Adapter**<br/>(Directional Acc = **63.22%**) |
| **Medium Volatility** | **86** | **General**<br/>Bull Expert<br/>Bear Expert<br/>Crisis Expert<br/>Hard MoE<br/>*Zero Baseline*<br/>*Hist Mean* | **6.652%**<br/>6.695%<br/>6.702%<br/>6.697%<br/>6.702%<br/>*5.955%*<br/>*6.332%* | **8.297%**<br/>8.388%<br/>8.400%<br/>8.397%<br/>8.400%<br/>*7.437%*<br/>*7.938%* | 51.16%<br/>**52.33%**<br/>**52.33%**<br/>**52.33%**<br/>**52.33%**<br/>*0.00%*<br/>*48.84%* | **General Adapter**<br/>(Lowest MAE: 6.652%) |
| **High Volatility** | **87** | **General**<br/>Bull Expert<br/>Bear Expert<br/>Crisis Expert<br/>Hard MoE<br/>*Zero Baseline*<br/>*Hist Mean* | **7.581%**<br/>7.793%<br/>7.816%<br/>7.809%<br/>7.658%<br/>*6.183%*<br/>*6.385%* | **9.617%**<br/>9.850%<br/>9.881%<br/>9.881%<br/>9.735%<br/>*7.603%*<br/>*8.082%* | **54.02%**<br/>52.87%<br/>52.87%<br/>52.87%<br/>**54.02%**<br/>*0.00%*<br/>*52.87%* | **General Adapter**<br/>(Lowest MAE & RMSE) |

*Key Finding:* In calm, low-volatility markets, TimesFM excels at directional forecasting: the General model achieved **63.22% directional accuracy**, outperforming the historical mean (57.47%).

---

### 3.3 By Historical Context Trend

| Trend Direction | Sample Count | Model | 20d Cum MAE | 20d Cum RMSE | Directional Acc | Best Neural |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Negative Context Trend**<br/>*(Context Return $< 0$)* | **65** | **General**<br/>Bull Expert<br/>Bear Expert<br/>Crisis Expert<br/>Hard MoE<br/>*Zero Baseline*<br/>*Hist Mean* | **7.881%**<br/>8.098%<br/>8.116%<br/>8.107%<br/>7.974%<br/>*6.028%*<br/>*6.366%* | **10.203%**<br/>10.443%<br/>10.477%<br/>10.479%<br/>10.325%<br/>*7.853%*<br/>*8.394%* | **40.00%**<br/>38.46%<br/>38.46%<br/>38.46%<br/>38.46%<br/>*0.00%*<br/>*38.46%* | **General Adapter** |
| **Positive Context Trend**<br/>*(Context Return $> 0$)* | **195** | **General**<br/>Bull Expert<br/>Bear Expert<br/>Crisis Expert<br/>Hard MoE<br/>*Zero Baseline*<br/>*Hist Mean* | **5.826%**<br/>5.916%<br/>5.924%<br/>5.918%<br/>5.901%<br/>*5.305%*<br/>*5.431%* | **7.336%**<br/>7.439%<br/>7.449%<br/>7.444%<br/>7.434%<br/>*6.610%*<br/>*6.862%* | **61.54%**<br/>**61.54%**<br/>61.03%<br/>60.51%<br/>**61.54%**<br/>*0.00%*<br/>*57.95%* | **General Adapter** |

*Takeaway:* When following positive historical trends, the models demonstrate robust predictive directional accuracy (**61.54%**). When reversing out of negative trends, equity markets experience sharp mean-reversion whipsaws, causing directional accuracy to drop to $40.0\%$.

---

### 3.4 Stress vs. Calm Market Environments

We isolated acute stress periods (context volatility above median AND negative return, $N=33$) versus calm periods (context volatility below median AND positive return, $N=98$):

| Market Condition | Sample Count | Model | 20d Cum MAE | Directional Acc | Mean Bias | Best Neural |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Stress Period**<br/>*(High Vol + Neg Ret)* | **33** | **General**<br/>Bull Expert<br/>Bear Expert<br/>Crisis Expert<br/>Hard MoE<br/>*Zero Baseline*<br/>*Hist Mean* | **10.270%**<br/>10.618%<br/>10.655%<br/>10.653%<br/>10.376%<br/>*7.240%*<br/>*7.775%* | **33.33%**<br/>**33.33%**<br/>**33.33%**<br/>**33.33%**<br/>**33.33%**<br/>*0.00%*<br/>**33.33%** | -5.514%<br/>-5.489%<br/>-5.519%<br/>-5.524%<br/>-5.592%<br/>-3.584%<br/>-4.940% | **General Adapter**<br/>(MAE is 38 bps lower than Bear/Crisis!) |
| **Calm Period**<br/>*(Low Vol + Pos Ret)* | **98** | **General**<br/>Bull Expert<br/>Bear Expert<br/>Crisis Expert<br/>Hard MoE<br/>*Zero Baseline*<br/>*Hist Mean* | **5.132%**<br/>5.224%<br/>5.231%<br/>5.227%<br/>5.231%<br/>*4.732%*<br/>*4.730%* | 61.22%<br/>**62.24%**<br/>61.22%<br/>60.20%<br/>61.22%<br/>*0.00%*<br/>*55.10%* | +2.080%<br/>+2.098%<br/>+2.108%<br/>+2.098%<br/>+2.108%<br/>-1.145%<br/>+1.128% | **General Adapter** |

---

### 3.5 Ticker-by-Ticker Breakdown

| Ticker | Sample Count | Model | 20d Cum MAE | Directional Acc | Mean Bias | Best Neural Performer |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **AAPL** | **43** | **General**<br/>Hard MoE<br/>*Zero Baseline* | **7.842%**<br/>7.880%<br/>*5.980%* | **53.49%**<br/>51.16%<br/>*0.00%* | -0.509%<br/>-0.535%<br/>-1.590% | **General Adapter** |
| **AMZN** | **57** | **General**<br/>Hard MoE<br/>*Zero Baseline* | **7.625%**<br/>7.634%<br/>*6.483%* | **52.63%**<br/>50.88%<br/>*0.00%* | -0.036%<br/>-0.070%<br/>-1.296% | **General Adapter** |
| **JPM** | **57** | **General**<br/>Hard MoE<br/>*Zero Baseline* | **5.265%**<br/>5.394%<br/>*4.880%* | 63.16%<br/>**64.91%**<br/>*0.00%* | +2.262%<br/>+2.255%<br/>-2.136% | **General Adapter** |
| **MSFT** | **46** | **General**<br/>Hard MoE<br/>*Zero Baseline* | **6.090%**<br/>6.223%<br/>*5.645%* | 58.70%<br/>**63.04%**<br/>*0.00%* | +0.830%<br/>+0.654%<br/>-0.281% | **General Adapter** |
| **XOM** | **57** | **General**<br/>Hard MoE<br/>*Zero Baseline* | **5.198%**<br/>5.285%<br/>*4.593%* | **52.63%**<br/>49.12%<br/>*0.00%* | -0.293%<br/>-0.232%<br/>-2.166% | **General Adapter** |

---

## 4. Why Did LoRA Fine-Tuning Fail to Specialize the Experts?

Inspection of `adapters/*/history.csv` and `metrics.json` reveals the root structural causes:

1. **Under-Fitting & Insufficient Training Iterations:**
   - Bull adapter: fine-tuned for only **2 epochs** (Train loss: $0.000517 \to 0.000514$, Val loss: $0.000438 \to 0.000437$).
   - Bear adapter: fine-tuned for only **3 epochs** (Train loss: $0.000074 \to 0.000072$).
   - Crisis adapter: fine-tuned for only **3 epochs** (Train loss: $0.000493 \to 0.000490$).
   - The relative training loss reductions were less than **$1.5\%$**. At rank $r=8$ with a tiny learning rate, the adapter weights barely perturbed the base TimesFM transformer representations.
2. **Label Inversion in Training Partitions:**
   - The expert training sets were created in Module 3 using `regime_to_expert`:
     - `crisis_train.parquet` was populated from **State 2** (avg volatility $= 0.1339$, avg drawdown $= -7.9\%$). It was trained on the quietest bull market in history!
     - `bull_train.parquet` was populated from states 1, 3, 4, and 5 (where State 5 had avg volatility $= 0.6649$ and avg drawdown $= -38.6\%$). It was trained on severe crashes!
   - Because the data fed to the adapters did not match their names or physical market behaviors, their representations converged to a noisy average.
3. **The General Adapter Dominates:**
   - The `General` adapter was trained on unpartitioned data across all regimes, receiving the largest effective sample size and learning a balanced, regularized return prior. Consequently, it outperforms all three specialized experts in every market regime.
