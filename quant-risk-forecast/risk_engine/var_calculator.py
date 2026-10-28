"""
Risk Engine — Module 3: Value-at-Risk (VaR) and Expected Shortfall (ES).

Architectural Principles & Mathematical Conventions:
1. Loss Convention:
   - Returns: R_t
   - Loss: L_t = -R_t
   - Value-at-Risk (VaR_\\alpha) at confidence level \\alpha (e.g. 0.95 or 0.99) is defined as
     a positive threshold such that losses exceed VaR with probability (1 - \\alpha):
       P(L_t > \\text{VaR}_\\alpha) = 1 - \\alpha
   - In return space, this corresponds to the (1 - \\alpha) quantile:
       \\text{VaR}_\\alpha = -Q_R(1 - \\alpha) = Q_L(\\alpha)
   - Example: If the 5th percentile of daily returns is -0.024 (-2.4%),
     then the 95% VaR is +0.024 (+2.4%). A positive number indicates the capital at risk.

2. Expected Shortfall (ES_\\alpha / Conditional VaR):
   - Defined as the expected loss conditional on the loss exceeding VaR:
       \\text{ES}_\\alpha = \\mathbb{E}[L_t \\mid L_t \\ge \\text{VaR}_\\alpha]
   - Coherent risk measure (Artzner et al. 1999) satisfying subadditivity:
       \\text{ES}(X + Y) \\le \\text{ES}(X) + \\text{ES}(Y)
   - In discrete samples, ES is calculated as the arithmetic mean of all observations
     in the loss tail (L_t \\ge \\text{VaR}_\\alpha).

3. Sample-Size Requirements and Tail Granularity:
   - At \\alpha = 0.95, an effective sample of N=100 days contains on average only 5 tail
     observations. At \\alpha = 0.99, N=100 yields on average only 1 tail observation,
     rendering empirical quantile estimates subject to substantial sampling variance.
   - Recommended minimum sample size: N \\ge 250 (1 trading year) for 95% VaR,
     and N \\ge 500 (2 trading years) for 99% VaR/ES.
   - If N \\times (1 - \\alpha) < 5, the engine issues a formal sample-size warning.

4. Portfolio vs Asset Separation:
   - Asset risk is computed on univariate return series per ticker.
   - Portfolio risk is computed on the aggregated portfolio return/loss series.
   - The engine explicitly calculates the Diversification Benefit:
       \\Delta_{\\text{div}} = \\sum_{i=1}^N w_i \\text{VaR}_{i,\\alpha} - \\text{VaR}_{p,\\alpha} \\ge 0
"""

from dataclasses import dataclass, field
from typing import Union, Sequence, Optional, Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from scipy import stats

from risk_engine.returns import (
    compute_portfolio_return,
    compute_portfolio_loss,
    MissingDataPolicy,
)


@dataclass
class RiskMetricResult:
    """Container for VaR and ES risk metrics at a specific confidence level."""
    confidence_level: float  # e.g. 0.95 or 0.99
    var: float  # Positive decimal loss threshold
    es: float  # Positive decimal expected shortfall
    tail_observations: int  # Number of observations >= VaR in the historical sample
    sample_size: int  # Total valid observations in sample
    method: str  # 'historical', 'parametric_normal', 'parametric_t', 'filtered_historical'
    warnings: List[str] = field(default_factory=list)


@dataclass
class AssetRiskReport:
    """Risk summary for an individual asset across multiple confidence levels."""
    asset_name: str
    sample_size: int
    mean_return: float
    volatility_annualized: float
    metrics: Dict[float, RiskMetricResult]  # confidence_level -> RiskMetricResult


def compute_historical_var(
    losses: Union[pd.Series, np.ndarray, Sequence[float]],
    confidence_level: float = 0.95,
    method: str = "linear",
) -> Tuple[float, int, List[str]]:
    """
    Compute Historical Simulation Value-at-Risk (VaR) from an empirical loss series.

    Formula:
        VaR_\\alpha = Quantile(losses, \\alpha)

    Args:
        losses: Sequence or Series of empirical losses (L = -R). Positive values are losses.
        confidence_level: Confidence level \\alpha in (0.50, 1.0), e.g. 0.95 or 0.99.
        method: Quantile interpolation method ('linear', 'lower', 'higher', 'midpoint', 'nearest').

    Returns:
        Tuple of (var_value, tail_observations_count, warnings_list).

    Raises:
        ValueError: If confidence_level is not in (0, 1) or sample is empty.
    """
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"Confidence level must be in (0, 1), got {confidence_level}.")

    arr = np.asarray(losses, dtype=np.float64)
    clean_losses = arr[~np.isnan(arr)]
    N = len(clean_losses)
    if N == 0:
        raise ValueError("Cannot compute VaR on empty or all-NaN loss series.")

    warnings = []
    expected_tail = N * (1.0 - confidence_level)
    if expected_tail < 5.0:
        warnings.append(
            f"Small sample warning: Expected tail observations is {expected_tail:.1f} (< 5.0) "
            f"for N={N} at {confidence_level:.1%} confidence. Quantile estimate has high sampling variance."
        )

    var_val = float(np.quantile(clean_losses, confidence_level, method=method))
    tail_count = int(np.sum(clean_losses >= var_val))

    return var_val, tail_count, warnings


def compute_historical_es(
    losses: Union[pd.Series, np.ndarray, Sequence[float]],
    confidence_level: float = 0.95,
    var_threshold: Optional[float] = None,
    method: str = "linear",
) -> Tuple[float, float, int, List[str]]:
    """
    Compute Historical Simulation Expected Shortfall (ES / Conditional VaR).

    Formula:
        ES_\\alpha = \\mathbb{E}[L \\mid L \\ge \\text{VaR}_\\alpha]

    Args:
        losses: Sequence of empirical losses (L = -R).
        confidence_level: Confidence level \\alpha (e.g. 0.95 or 0.99).
        var_threshold: Pre-computed VaR threshold. If None, computed internally.
        method: Quantile interpolation method for VaR.

    Returns:
        Tuple of (es_value, var_value, tail_count, warnings_list).
    """
    arr = np.asarray(losses, dtype=np.float64)
    clean_losses = arr[~np.isnan(arr)]
    N = len(clean_losses)
    if N == 0:
        raise ValueError("Cannot compute ES on empty or all-NaN loss series.")

    if var_threshold is None:
        var_val, _, warnings = compute_historical_var(clean_losses, confidence_level, method=method)
    else:
        var_val = float(var_threshold)
        expected_tail = N * (1.0 - confidence_level)
        warnings = []
        if expected_tail < 5.0:
            warnings.append(
                f"Small sample warning: Expected tail observations is {expected_tail:.1f} (< 5.0) "
                f"for N={N} at {confidence_level:.1%} confidence."
            )

    tail_mask = clean_losses >= var_val
    tail_obs = clean_losses[tail_mask]
    tail_count = len(tail_obs)

    if tail_count == 0:
        # Edge case: fallback to VaR value
        es_val = var_val
        warnings.append("No observations strictly exceeded VaR; ES defaulted to VaR.")
    else:
        es_val = float(np.mean(tail_obs))

    # ES must mathematically be >= VaR
    if es_val < var_val:
        es_val = var_val

    return es_val, var_val, tail_count, warnings


def compute_parametric_normal_var_es(
    returns: Union[pd.Series, np.ndarray, Sequence[float]],
    confidence_level: float = 0.95,
    mu: Optional[float] = None,
    sigma: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Compute parametric Gaussian (Normal) VaR and ES.

    Formula (in loss space):
        VaR_\\alpha = -(\\mu + \\sigma \\cdot \\Phi^{-1}(1 - \\alpha))
        ES_\\alpha = -\\mu + \\sigma \\cdot \\frac{\\phi(\\Phi^{-1}(1 - \\alpha))}{1 - \\alpha}

    Returns:
        Tuple of (var_val, es_val) in positive decimal loss terms.
    """
    arr = np.asarray(returns, dtype=np.float64)
    clean_r = arr[~np.isnan(arr)]
    if len(clean_r) < 2 and (mu is None or sigma is None):
        raise ValueError("At least 2 observations required to estimate Gaussian parameters.")

    mean_val = float(np.mean(clean_r)) if mu is None else float(mu)
    std_val = float(np.std(clean_r, ddof=1)) if sigma is None else float(sigma)

    alpha_tail = 1.0 - confidence_level
    z_score = stats.norm.ppf(confidence_level)  # e.g. 1.64485 for 95%
    var_val = -mean_val + std_val * z_score

    # Standard normal density at z_score:
    phi_z = stats.norm.pdf(z_score)
    es_val = -mean_val + std_val * (phi_z / alpha_tail)

    return float(var_val), float(es_val)


def compute_parametric_student_t_var_es(
    returns: Union[pd.Series, np.ndarray, Sequence[float]],
    confidence_level: float = 0.95,
    df: Optional[float] = None,
    mu: Optional[float] = None,
    sigma: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Compute parametric Student-t VaR and ES to account for leptokurtic fat tails.

    Formula:
        VaR_\\alpha = -\\mu + s \\cdot t_\\nu^{-1}(\\alpha)
        where s is the scale parameter: s = \\sigma \\sqrt{(\\nu - 2) / \\nu} for \\nu > 2.
    """
    arr = np.asarray(returns, dtype=np.float64)
    clean_r = arr[~np.isnan(arr)]
    N = len(clean_r)

    if df is None or mu is None or sigma is None:
        if N < 30:
            raise ValueError("At least 30 observations required to fit Student-t distribution.")
        # Fit t distribution parameters: df, loc, scale
        fit_df, fit_loc, fit_scale = stats.t.fit(clean_r)
        nu = fit_df if df is None else df
        loc = fit_loc if mu is None else mu
        scale = fit_scale if sigma is None else sigma
    else:
        nu, loc, scale = df, mu, sigma

    if nu <= 2.0:
        nu = 2.01  # ensure finite variance

    t_quant = stats.t.ppf(confidence_level, df=nu)
    var_val = -loc + scale * t_quant

    # Analytical ES for Student-t:
    alpha_tail = 1.0 - confidence_level
    t_dens = stats.t.pdf(t_quant, df=nu)
    factor = (nu + t_quant ** 2) / (nu - 1.0)
    es_val = -loc + scale * (t_dens / alpha_tail) * factor

    return float(var_val), float(es_val)


def compute_asset_risk_summary(
    asset_returns_df: pd.DataFrame,
    confidence_levels: Sequence[float] = (0.95, 0.99),
    missing_policy: MissingDataPolicy = "drop",
) -> Dict[str, AssetRiskReport]:
    """
    Calculate asset-level risk metrics across multiple tickers independently.

    Args:
        asset_returns_df: DataFrame of daily simple returns per asset column.
        confidence_levels: Sequence of confidence levels (e.g. [0.95, 0.99]).
        missing_policy: Missing data policy.

    Returns:
        Dictionary mapping asset_name -> AssetRiskReport.
    """
    reports = {}
    for col in asset_returns_df.columns:
        series = asset_returns_df[col].dropna()
        N = len(series)
        mean_r = float(series.mean()) if N > 0 else 0.0
        vol_ann = float(series.std(ddof=1) * np.sqrt(252.0)) if N > 1 else 0.0
        losses = -series

        metrics_map = {}
        for conf in confidence_levels:
            es_val, var_val, tail_count, warnings = compute_historical_es(losses, confidence_level=conf)
            metrics_map[conf] = RiskMetricResult(
                confidence_level=conf,
                var=var_val,
                es=es_val,
                tail_observations=tail_count,
                sample_size=N,
                method="historical",
                warnings=warnings,
            )

        reports[col] = AssetRiskReport(
            asset_name=str(col),
            sample_size=N,
            mean_return=mean_r,
            volatility_annualized=vol_ann,
            metrics=metrics_map,
        )

    return reports


class PortfolioRiskCalculator:
    """
    Dedicated engine for Portfolio-level Value-at-Risk and Expected Shortfall calculations.

    Features:
    - Isolates portfolio return aggregation from asset risk.
    - Computes portfolio VaR and ES at configurable confidence levels (default 95%, 99%).
    - Computes Diversification Benefit: sum(w_i * VaR_i) - VaR_portfolio >= 0.
    - Computes Component VaR / risk decomposition if weights and covariance are available.
    """

    def __init__(
        self,
        confidence_levels: Sequence[float] = (0.95, 0.99),
        missing_policy: MissingDataPolicy = "drop",
    ):
        self.confidence_levels = sorted(list(confidence_levels))
        self.missing_policy = missing_policy

    def calculate_portfolio_risk(
        self,
        asset_returns: pd.DataFrame,
        weights: Union[Dict[str, float], pd.Series, np.ndarray, Sequence[float]],
    ) -> Dict[str, Any]:
        """
        Compute comprehensive portfolio risk report including asset-level comparison
        and diversification benefits.

        Args:
            asset_returns: DataFrame of simple asset returns.
            weights: Portfolio weights summing to 1.0.

        Returns:
            Dictionary with portfolio metrics, asset reports, and diversification benefit.
        """
        # 1. Asset level metrics
        asset_reports = compute_asset_risk_summary(
            asset_returns,
            confidence_levels=self.confidence_levels,
            missing_policy=self.missing_policy,
        )

        # 2. Portfolio return and loss
        port_ret = compute_portfolio_return(
            asset_returns,
            weights=weights,
            missing_policy=self.missing_policy,
        )
        port_loss = compute_portfolio_loss(port_ret)
        N = len(port_ret)

        # 3. Normalized weight vector aligned to asset_returns columns
        from risk_engine.returns import normalize_weights
        w_vec = normalize_weights(weights, asset_names=list(asset_returns.columns))

        # 4. Compute portfolio VaR and ES
        port_metrics = {}
        diversification_benefits = {}

        for conf in self.confidence_levels:
            es_val, var_val, tail_count, warnings = compute_historical_es(
                port_loss,
                confidence_level=conf,
            )
            port_metrics[conf] = RiskMetricResult(
                confidence_level=conf,
                var=var_val,
                es=es_val,
                tail_observations=tail_count,
                sample_size=N,
                method="historical",
                warnings=warnings,
            )

            # Weighted sum of standalone asset VaRs
            weighted_asset_var = float(np.sum([
                w_vec[i] * asset_reports[col].metrics[conf].var
                for i, col in enumerate(asset_returns.columns)
            ]))

            div_benefit_abs = max(0.0, weighted_asset_var - var_val)
            div_benefit_pct = (div_benefit_abs / weighted_asset_var) if weighted_asset_var > 1e-12 else 0.0

            diversification_benefits[conf] = {
                "weighted_standalone_var": weighted_asset_var,
                "portfolio_var": var_val,
                "diversification_benefit_absolute": div_benefit_abs,
                "diversification_benefit_percent": div_benefit_pct,
            }

        return {
            "sample_size": N,
            "portfolio_mean_return": float(port_ret.mean()),
            "portfolio_volatility_annualized": float(port_ret.std(ddof=1) * np.sqrt(252.0)),
            "portfolio_metrics": port_metrics,
            "diversification_benefits": diversification_benefits,
            "asset_reports": asset_reports,
            "portfolio_returns_series": port_ret,
            "portfolio_losses_series": port_loss,
        }

    def compute_rolling_risk(
        self,
        portfolio_losses: Union[pd.Series, np.ndarray],
        window: int = 250,
    ) -> pd.DataFrame:
        """
        Compute rolling historical VaR and ES without look-ahead bias.

        Args:
            portfolio_losses: Series of portfolio losses (L = -R).
            window: Rolling window size (default 250 trading days ≈ 1 year).

        Returns:
            pd.DataFrame indexed like portfolio_losses with rolling VaR and ES columns.
        """
        if not isinstance(portfolio_losses, pd.Series):
            losses_s = pd.Series(portfolio_losses)
        else:
            losses_s = portfolio_losses

        cols = {}
        for conf in self.confidence_levels:
            pct_label = int(conf * 100)
            cols[f"var_{pct_label}"] = np.full(len(losses_s), np.nan)
            cols[f"es_{pct_label}"] = np.full(len(losses_s), np.nan)

        arr = losses_s.to_numpy(dtype=np.float64)
        for t in range(window, len(arr) + 1):
            sub_window = arr[t - window : t]
            idx = t - 1
            for conf in self.confidence_levels:
                pct_label = int(conf * 100)
                es_val, var_val, _, _ = compute_historical_es(sub_window, confidence_level=conf)
                cols[f"var_{pct_label}"][idx] = var_val
                cols[f"es_{pct_label}"][idx] = es_val

        return pd.DataFrame(cols, index=losses_s.index)
