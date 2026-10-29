"""
Risk Engine — Module 5: Risk Model Backtesting Suite.

Architectural Principles & Econometric Rigor:
1. VaR Exception Process:
   - Realized Loss: L_t = -R_t
   - VaR Forecast: \\text{VaR}_{t|t-1}
   - Hit Sequence (Exception Indicator):
       I_t = 1  if L_t > \\text{VaR}_{t|t-1} else 0
   - Number of exceptions: x = \\sum_{t=1}^T I_t
   - Observed exception rate: \\hat{p} = x / T
   - Expected exception rate: p = 1 - \\alpha (e.g. 0.05 for 95% VaR, 0.01 for 99% VaR).

2. Kupiec (1995) Proportion of Failures (POF) Unconditional Coverage Test:
   - Null Hypothesis H0: The true exception probability equals p (\\hat{p} = p).
   - Likelihood Ratio Test:
       LR_{\\text{uc}} = -2 \\ln \\left( \\frac{(1 - p)^{T - x} p^x}{(1 - \\hat{p})^{T - x} \\hat{p}^x} \\right) \\sim \\chi^2(1)
   - Rejects the model if exceptions are significantly too frequent (under-estimation of risk)
     OR significantly too infrequent (overly conservative capital lockup).

3. Christoffersen (1998) Independence Test:
   - Tests whether exceptions cluster in time (conditional coverage).
   - Transition matrix counts:
       T_{ij} = count(I_{t-1} = i \\text{ and } I_t = j) \\quad for \\quad i, j \\in {0, 1}
       \\pi_{01} = T_{01} / (T_{00} + T_{01})
       \\pi_{11} = T_{11} / (T_{10} + T_{11})
       \\pi = (T_{01} + T_{11}) / (T_{00} + T_{01} + T_{10} + T_{11})
   - Likelihood Ratio:
       LR_{\\text{ind}} = -2 \\ln \\left( \\frac{(1 - \\pi)^{T_{00} + T_{10}} \\pi^{T_{01} + T_{11}}}{(1 - \\pi_{01})^{T_{00}} \\pi_{01}^{T_{01}} (1 - \\pi_{11})^{T_{10}} \\pi_{11}^{T_{11}}} \\right) \\sim \\chi^2(1)

4. Christoffersen Conditional Coverage Test:
   - Joint test of correct coverage and independence:
       LR_{\\text{cc}} = LR_{\\text{uc}} + LR_{\\text{ind}} \\sim \\chi^2(2)

5. Basel Traffic Light Framework:
   - Established by the Basel Committee on Banking Supervision for 99% VaR over 250 days:
       * Green Zone: 0 to 4 exceptions (Valid model).
       * Yellow Zone: 5 to 9 exceptions (Monitoring / provisional supervisory add-on).
       * Red Zone: 10+ exceptions (Rejected model).
   - Generalized to arbitrary sample sizes via binomial cumulative probabilities:
       * Green: p-value(Binomial cumulative) < 95%
       * Yellow: 95% <= p-value < 99.99%
       * Red: p-value >= 99.99%

6. Overlapping Horizon & Small Sample Warnings:
   - Overlapping forward horizons (e.g. 20-day returns evaluated every day) introduce an
     MA(H-1) moving average serial correlation. This directly violates the independent trial
     assumption of Kupiec and Christoffersen tests. The backtester automatically flags
     overlapping horizons and documents test invalidity.
   - Sample sizes where T < 100 or T * p < 5 are flagged for sampling unreliability.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Union, Sequence, Optional, Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class VaRBacktestResult:
    """Comprehensive container for VaR backtesting statistics."""
    total_observations: int
    confidence_level: float
    expected_rate: float
    observed_exceptions: int
    expected_exceptions: float
    observed_rate: float
    ratio_observed_to_expected: float
    
    # Kupiec POF Unconditional Coverage
    kupiec_pof_stat: float
    kupiec_pof_pvalue: float
    kupiec_pof_reject_null: bool  # True if p-value < 0.05
    
    # Christoffersen Independence Test
    christoffersen_ind_stat: float
    christoffersen_ind_pvalue: float
    christoffersen_ind_reject_null: bool
    transition_counts: Dict[str, int]  # T00, T01, T10, T11
    
    # Christoffersen Conditional Coverage
    christoffersen_cc_stat: float
    christoffersen_cc_pvalue: float
    christoffersen_cc_reject_null: bool
    
    # Basel Classification
    basel_zone: str  # 'GREEN', 'YELLOW', 'RED'
    
    # Qualitative Diagnostics & Warnings
    warnings: List[str] = field(default_factory=list)
    exception_indices: List[Any] = field(default_factory=list)


class TrafficLightZone(str, Enum):
    """Basel regulatory zone assigned to a VaR model by exception count."""
    GREEN = "Green"
    YELLOW = "Yellow"
    RED = "Red"


@dataclass
class BaselTrafficLightResult:
    """Standalone Basel traffic light classification for an exception count."""
    zone: TrafficLightZone
    exceptions: int
    total_observations: int
    expected_rate: float
    observed_rate: float
    cumulative_probability: float


class VaRBacktester:
    """
    Backtesting engine for Value-at-Risk forecasting models.

    Evaluates hit rates, coverage tests, independence tests, and regulatory zones.
    """

    def __init__(self, significance_level: float = 0.05):
        self.significance_level = significance_level

    def evaluate(
        self,
        realized_losses: Union[pd.Series, np.ndarray, Sequence[float]],
        var_forecasts: Union[pd.Series, np.ndarray, Sequence[float]],
        confidence_level: float = 0.95,
        horizon: int = 1,
        stride: int = 1,
    ) -> VaRBacktestResult:
        """
        Evaluate VaR forecasts against realized losses.

        Args:
            realized_losses: Sequence or Series of realized losses (L = -R).
            var_forecasts: Sequence or Series of forecasted VaR thresholds.
            confidence_level: VaR confidence level (e.g. 0.95 or 0.99).
            horizon: Holding horizon of the return in periods (default 1).
            stride: Step size between consecutive evaluation points (default 1).

        Returns:
            VaRBacktestResult instance.
        """
        if not (0.0 < confidence_level < 1.0):
            raise ValueError(f"Confidence level must be in (0, 1), got {confidence_level}.")

        # Convert to numpy arrays while preserving index if Series
        if isinstance(realized_losses, pd.Series):
            idx = realized_losses.index
            l_arr = realized_losses.to_numpy(dtype=np.float64)
        else:
            idx = np.arange(len(realized_losses))
            l_arr = np.asarray(realized_losses, dtype=np.float64)

        v_arr = np.asarray(var_forecasts, dtype=np.float64)

        if len(l_arr) != len(v_arr):
            raise ValueError(
                f"Length mismatch: {len(l_arr)} realized losses vs {len(v_arr)} VaR forecasts."
            )

        # Drop joint NaNs
        valid_mask = ~np.isnan(l_arr) & ~np.isnan(v_arr)
        clean_losses = l_arr[valid_mask]
        clean_var = v_arr[valid_mask]
        clean_idx = np.asarray(idx)[valid_mask]

        T = len(clean_losses)
        if T == 0:
            raise ValueError("No valid overlapping observations between realized losses and VaR forecasts.")

        warnings = []

        # 1. Overlapping Horizon Warning
        if horizon > 1 and stride < horizon:
            warnings.append(
                f"Methodological Warning: Overlapping horizon detected (horizon={horizon}, stride={stride}). "
                f"Multi-period overlapping returns generate mechanical MA({horizon - 1}) serial correlation. "
                "This violates the independent trial assumption of Kupiec and Christoffersen tests. "
                "P-values should be treated as heuristic rather than rigorous statistical tests. "
                "Consider stride >= horizon for independent tests."
            )

        p = round(1.0 - confidence_level, 10)
        expected_exceptions = T * p

        if T < 100 or expected_exceptions < 5.0:
            warnings.append(
                f"Small sample warning: Sample size T={T} yields {expected_exceptions:.1f} expected exceptions. "
                "Asymptotic chi-square distribution approximations may be unreliable."
            )

        # 2. Exception Sequence
        hits = (clean_losses > clean_var).astype(int)
        x = int(np.sum(hits))
        p_hat = float(x / T) if T > 0 else 0.0
        ratio = (p_hat / p) if p > 0 else 0.0
        exception_indices = [clean_idx[i] for i in range(T) if hits[i] == 1]

        # 3. Kupiec POF Test
        lr_uc, p_uc = self._compute_kupiec_pof(T, x, p, p_hat)

        # 4. Christoffersen Independence Test
        lr_ind, p_ind, trans_counts = self._compute_christoffersen_ind(hits)
        if trans_counts["T11"] == 0 and x > 1:
            warnings.append(
                "Zero consecutive exceptions observed (T11=0). Independence test power is constrained."
            )

        # 5. Christoffersen Conditional Coverage Test
        lr_cc = lr_uc + lr_ind
        p_cc = float(1.0 - stats.chi2.cdf(lr_cc, df=2))

        # 6. Basel Zone Classification
        basel_zone = self._compute_basel_zone(T, x, p)

        return VaRBacktestResult(
            total_observations=T,
            confidence_level=confidence_level,
            expected_rate=p,
            observed_exceptions=x,
            expected_exceptions=expected_exceptions,
            observed_rate=p_hat,
            ratio_observed_to_expected=ratio,
            kupiec_pof_stat=float(lr_uc),
            kupiec_pof_pvalue=float(p_uc),
            kupiec_pof_reject_null=bool(p_uc < self.significance_level),
            christoffersen_ind_stat=float(lr_ind),
            christoffersen_ind_pvalue=float(p_ind),
            christoffersen_ind_reject_null=bool(p_ind < self.significance_level),
            transition_counts=trans_counts,
            christoffersen_cc_stat=float(lr_cc),
            christoffersen_cc_pvalue=float(p_cc),
            christoffersen_cc_reject_null=bool(p_cc < self.significance_level),
            basel_zone=basel_zone,
            warnings=warnings,
            exception_indices=exception_indices,
        )

    def _compute_kupiec_pof(
        self,
        T: int,
        x: int,
        p: float,
        p_hat: float,
    ) -> Tuple[float, float]:
        """Compute Kupiec POF test statistic and p-value."""
        if x == 0:
            # Under empirical model: (1 - 0)^T = 1.0, ln(1) = 0
            # Under null: (1 - p)^T
            lr_uc = -2.0 * T * np.log(1.0 - p)
        elif x == T:
            lr_uc = -2.0 * T * np.log(p)
        else:
            # Standard Kupiec formula
            term_null = (T - x) * np.log(1.0 - p) + x * np.log(p)
            term_alt = (T - x) * np.log(1.0 - p_hat) + x * np.log(p_hat)
            lr_uc = -2.0 * (term_null - term_alt)

        lr_uc = max(0.0, float(lr_uc))
        p_val = float(1.0 - stats.chi2.cdf(lr_uc, df=1))
        return lr_uc, p_val

    def _compute_christoffersen_ind(
        self,
        hits: np.ndarray,
    ) -> Tuple[float, float, Dict[str, int]]:
        """Compute Christoffersen independence likelihood ratio test."""
        T = len(hits)
        if T < 2:
            return 0.0, 1.0, {"T00": 0, "T01": 0, "T10": 0, "T11": 0}

        # Transition counts
        t00 = int(np.sum((hits[:-1] == 0) & (hits[1:] == 0)))
        t01 = int(np.sum((hits[:-1] == 0) & (hits[1:] == 1)))
        t10 = int(np.sum((hits[:-1] == 1) & (hits[1:] == 0)))
        t11 = int(np.sum((hits[:-1] == 1) & (hits[1:] == 1)))

        trans_counts = {"T00": t00, "T01": t01, "T10": t10, "T11": t11}

        # If zero exceptions occurred across all pairs, independence cannot be rejected
        total_exceptions = t01 + t11
        if total_exceptions == 0 or (t00 + t10) == 0:
            return 0.0, 1.0, trans_counts

        pi0 = t01 / (t00 + t01) if (t00 + t01) > 0 else 0.0
        pi1 = t11 / (t10 + t11) if (t10 + t11) > 0 else 0.0
        pi = (t01 + t11) / (t00 + t01 + t10 + t11)

        # Helper for p * ln(p) with convention 0 * ln(0) = 0
        def safe_log(val: float) -> float:
            return np.log(val) if val > 1e-12 else 0.0

        # Null log-likelihood (independence): L(pi)
        n0 = t00 + t10
        n1 = t01 + t11
        ln_l_null = n0 * safe_log(1.0 - pi) + n1 * safe_log(pi)

        # Alternative log-likelihood (first-order Markov): L(pi01, pi11)
        ln_l_alt = (
            t00 * safe_log(1.0 - pi0)
            + t01 * safe_log(pi0)
            + t10 * safe_log(1.0 - pi1)
            + t11 * safe_log(pi1)
        )

        lr_ind = -2.0 * (ln_l_null - ln_l_alt)
        lr_ind = max(0.0, float(lr_ind))
        p_val = float(1.0 - stats.chi2.cdf(lr_ind, df=1))

        return lr_ind, p_val, trans_counts

    def _compute_basel_zone(self, T: int, x: int, p: float) -> str:
        """
        Classify backtest performance into Basel Green, Yellow, or Red regulatory zones.
        """
        if T == 250 and abs(p - 0.01) < 1e-4:
            # Exact classic Basel 99% VaR 250-day boundary:
            if x <= 4:
                return "GREEN"
            elif x <= 9:
                return "YELLOW"
            else:
                return "RED"

        # Generalized via Binomial CDF:
        # Green zone: x such that Binomial(T, p) cumulative probability < 95%
        # Yellow zone: 95% <= Binomial cumulative < 99.99%
        # Red zone: >= 99.99%
        cum_prob = float(stats.binom.cdf(x - 1, T, p)) if x > 0 else 0.0
        if cum_prob < 0.95:
            return "GREEN"
        elif cum_prob < 0.9999:
            return "YELLOW"
        else:
            return "RED"

    def evaluate_portfolio_and_assets(
        self,
        asset_losses: pd.DataFrame,
        asset_vars: pd.DataFrame,
        portfolio_losses: pd.Series,
        portfolio_var: pd.Series,
        confidence_level: float = 0.95,
        horizon: int = 1,
        stride: int = 1,
    ) -> Dict[str, Any]:
        """
        Run backtests on both portfolio and individual asset series.

        Returns:
            Dictionary with 'portfolio' -> VaRBacktestResult and
            'assets' -> Dict[asset_name, VaRBacktestResult].
        """
        port_res = self.evaluate(
            portfolio_losses,
            portfolio_var,
            confidence_level=confidence_level,
            horizon=horizon,
            stride=stride,
        )

        asset_results = {}
        for col in asset_losses.columns:
            if col in asset_vars.columns:
                asset_results[col] = self.evaluate(
                    asset_losses[col],
                    asset_vars[col],
                    confidence_level=confidence_level,
                    horizon=horizon,
                    stride=stride,
                )

        return {
            "portfolio": port_res,
            "assets": asset_results,
        }


def _validate_exception_inputs(
    exceptions: int,
    total_observations: int,
    confidence_level: float,
) -> Tuple[int, int, float]:
    """Validate exception counts and return the expected exception rate."""
    exceptions = int(exceptions)
    total_observations = int(total_observations)

    if total_observations <= 0:
        raise ValueError(f"total_observations must be positive, got {total_observations}.")
    if not (0 <= exceptions <= total_observations):
        raise ValueError(
            f"exceptions must lie in [0, {total_observations}], got {exceptions}."
        )
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"Confidence level must be in (0, 1), got {confidence_level}.")

    return exceptions, total_observations, round(1.0 - confidence_level, 10)


def evaluate_basel_traffic_light(
    exceptions: int,
    total_observations: int,
    confidence_level: float = 0.99,
) -> BaselTrafficLightResult:
    """
    Classify an exception count into the Basel Green / Yellow / Red zone.

    Uses the classic 250-day boundary at 99% VaR (0-4 Green, 5-9 Yellow, 10+ Red)
    and the generalized binomial cumulative-probability rule otherwise.

    Args:
        exceptions: Number of realized VaR exceptions.
        total_observations: Number of evaluated observations.
        confidence_level: VaR confidence level (default 0.99).

    Returns:
        BaselTrafficLightResult carrying the zone and the underlying statistics.
    """
    exceptions, total_observations, p = _validate_exception_inputs(
        exceptions, total_observations, confidence_level
    )

    zone_label = VaRBacktester()._compute_basel_zone(total_observations, exceptions, p)
    zone = TrafficLightZone(zone_label.capitalize())

    cumulative_prob = (
        float(stats.binom.cdf(exceptions - 1, total_observations, p))
        if exceptions > 0
        else 0.0
    )

    return BaselTrafficLightResult(
        zone=zone,
        exceptions=exceptions,
        total_observations=total_observations,
        expected_rate=p,
        observed_rate=exceptions / total_observations,
        cumulative_probability=cumulative_prob,
    )


def run_kupiec_pof_test(
    exceptions: int,
    total_observations: int,
    confidence_level: float = 0.99,
) -> Tuple[float, float]:
    """
    Run the Kupiec (1995) Proportion of Failures unconditional coverage test.

    Args:
        exceptions: Number of realized VaR exceptions.
        total_observations: Number of evaluated observations.
        confidence_level: VaR confidence level (default 0.99).

    Returns:
        Tuple of (likelihood ratio statistic, p-value).
    """
    exceptions, total_observations, p = _validate_exception_inputs(
        exceptions, total_observations, confidence_level
    )

    p_hat = exceptions / total_observations
    return VaRBacktester()._compute_kupiec_pof(total_observations, exceptions, p, p_hat)
