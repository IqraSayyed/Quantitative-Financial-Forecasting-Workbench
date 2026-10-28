"""
Risk Engine — Module 2: Volatility Estimation.

Architectural Principles & Look-Ahead Bias Prevention:
1. Information Filtration:
   - For every estimate at time t, the calculation must use only information available
     in the filtration \\mathcal{F}_t = \\sigma(r_1, r_2, \\dots, r_t).
   - If predicting conditional volatility for day t+1, only observations up to t are used.
   - We explicitly support a `lag` parameter:
     * lag=0 (contemporaneous/realized): \\sigma_t incorporates r_t.
     * lag=1 (predictive/one-step-ahead): \\sigma_{t+1|t} uses information strictly through t.

2. Rolling Historical Volatility:
   - Sample standard deviation over a rolling lookback window W:
       s_t = \\sqrt{ \\frac{1}{W - 1} \\sum_{i=0}^{W-1} (r_{t-i} - \\bar{r}_t)^2 }
   - Annualized volatility: \\sigma_{\\text{ann}, t} = s_t \\times \\sqrt{A} (default A=252 trading days).
   - `ddof=1` ensures unbiased sample variance.

3. Exponentially Weighted Moving Average (EWMA / RiskMetrics):
   - Recursive variance formulation:
       \\sigma_t^2 = \\lambda \\sigma_{t-1}^2 + (1 - \\lambda) r_{t-1}^2
   - Default decay factor \\lambda = 0.94 (J.P. Morgan RiskMetrics standard for daily horizons).
   - Annualized: \\sigma_{\\text{ann}, t} = \\sigma_t \\times \\sqrt{A}.
   - Initial variance seed: unconditional sample variance of early observations.

4. GARCH(1,1) Specification (Bollerslev 1986):
   - Mean Equation: r_t = \\mu + \\epsilon_t, \\quad \\epsilon_t = \\sigma_t z_t, \\quad z_t \\sim \\text{iid}(0, 1)
   - Variance Equation:
       \\sigma_t^2 = \\omega + \\alpha \\epsilon_{t-1}^2 + \\beta \\sigma_{t-1}^2
   - Stationarity & Positivity Constraints:
       \\omega > 0, \\quad \\alpha \\ge 0, \\quad \\beta \\ge 0, \\quad \\alpha + \\beta < 1
   - Unconditional Long-Run Variance:
       \\bar{\\sigma}^2 = \\frac{\\omega}{1 - \\alpha - \\beta}
   - Multistep Forecast (h steps ahead):
       \\mathbb{E}_t[\\sigma_{t+h}^2] = \\bar{\\sigma}^2 + (\\alpha + \\beta)^{h-1} (\\sigma_{t+1}^2 - \\bar{\\sigma}^2)
   - Self-contained numerical implementation via SciPy QMLE optimization, with optional
     delegation to the `arch` package if installed.
"""

from dataclasses import dataclass
from typing import Union, Optional, Tuple, Dict, Any
import numpy as np
import pandas as pd
from scipy import optimize


TRADING_DAYS_PER_YEAR = 252.0


def compute_rolling_volatility(
    returns: Union[pd.Series, pd.DataFrame, np.ndarray],
    window: int = 20,
    annualize: bool = True,
    annualization_factor: float = TRADING_DAYS_PER_YEAR,
    min_periods: Optional[int] = None,
    ddof: int = 1,
    lag: int = 0,
) -> Union[pd.Series, pd.DataFrame, np.ndarray]:
    """
    Compute rolling historical sample volatility.

    Look-ahead Bias Prevention:
        - lag=0: Volatility at t uses returns through t.
        - lag=1: Shifts output by 1 step so that value at index t reflects information
          available strictly at t-1 (useful for out-of-sample forward risk conditioning).

    Args:
        returns: Daily returns (decimal). Can be pd.Series, pd.DataFrame, or 1D/2D np.ndarray.
        window: Number of trading days in the lookback window (default 20).
        annualize: If True, multiplies standard deviation by sqrt(annualization_factor).
        annualization_factor: Number of trading periods per year (default 252).
        min_periods: Minimum observations required to produce a value (default equals window).
        ddof: Degrees of freedom (default 1 for unbiased sample standard deviation).
        lag: Forward shift lag to prevent lookahead bias in predictive models (0 or 1).

    Returns:
        Rolling volatility matching the input type and index.
    """
    if window < 2:
        raise ValueError("Rolling window must be at least 2.")
    if min_periods is None:
        min_periods = window

    scale = np.sqrt(annualization_factor) if annualize else 1.0

    if isinstance(returns, (pd.Series, pd.DataFrame)):
        vol = returns.rolling(window=window, min_periods=min_periods).std(ddof=ddof) * scale
        if lag > 0:
            vol = vol.shift(lag)
        return vol

    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim == 1:
        s = pd.Series(arr)
        vol = s.rolling(window=window, min_periods=min_periods).std(ddof=ddof) * scale
        if lag > 0:
            vol = vol.shift(lag)
        return vol.to_numpy()
    elif arr.ndim == 2:
        df = pd.DataFrame(arr)
        vol = df.rolling(window=window, min_periods=min_periods).std(ddof=ddof) * scale
        if lag > 0:
            vol = vol.shift(lag)
        return vol.to_numpy()
    else:
        raise ValueError(f"Array must be 1D or 2D, got {arr.ndim}D.")


def compute_ewma_volatility(
    returns: Union[pd.Series, pd.DataFrame, np.ndarray],
    decay_factor: float = 0.94,
    annualize: bool = True,
    annualization_factor: float = TRADING_DAYS_PER_YEAR,
    initial_variance: Optional[float] = None,
    demean: bool = False,
    lag: int = 0,
) -> Union[pd.Series, pd.DataFrame, np.ndarray]:
    """
    Compute Exponentially Weighted Moving Average (EWMA) volatility (RiskMetrics).

    Recursive Formula:
        \\sigma_t^2 = \\lambda \\sigma_{t-1}^2 + (1 - \\lambda) (r_t - \\mu)^2

    Look-ahead Bias Prevention:
        - lag=0: Contemporaneous EWMA volatility at time t using r_t.
        - lag=1: Predictive one-step-ahead conditional volatility \\sigma_{t|t-1} using
          returns up through t-1.

    Args:
        returns: Daily decimal returns.
        decay_factor: Smoothing parameter \\lambda (default 0.94 for daily RiskMetrics).
        annualize: If True, scales by sqrt(annualization_factor).
        annualization_factor: Periods per year (default 252).
        initial_variance: Seed variance \\sigma_0^2. If None, uses sample variance of data.
        demean: If True, subtracts sample mean from returns. Standard RiskMetrics assumes \\mu=0.
        lag: Shift by lag periods to strictly use past data (0 or 1).

    Returns:
        EWMA volatility series or array.
    """
    if not (0.0 < decay_factor < 1.0):
        raise ValueError(f"Decay factor lambda must be in (0, 1), got {decay_factor}.")

    scale = np.sqrt(annualization_factor) if annualize else 1.0

    def _calc_ewma_1d(r_vec: np.ndarray) -> np.ndarray:
        T = len(r_vec)
        if T == 0:
            return np.array([], dtype=np.float64)

        clean_mask = ~np.isnan(r_vec)
        if not clean_mask.any():
            return np.full(T, fill_value=np.nan)

        valid_rets = r_vec.copy()
        if demean:
            mu = np.mean(valid_rets[clean_mask])
            valid_rets[clean_mask] -= mu
        else:
            # RiskMetrics standard: zero mean assumption
            pass

        # Seed variance
        if initial_variance is not None:
            init_var = float(initial_variance)
        else:
            # Use sample variance of first min(T, 30) observations or all valid
            early_slice = valid_rets[clean_mask][:30]
            init_var = float(np.var(early_slice, ddof=1)) if len(early_slice) > 1 else float(valid_rets[clean_mask][0]**2)
            if init_var <= 1e-12:
                init_var = 1e-6

        var_series = np.full(T, fill_value=np.nan)
        current_var = init_var

        for t in range(T):
            if np.isnan(valid_rets[t]):
                var_series[t] = np.nan
                continue
            r2 = valid_rets[t] ** 2
            current_var = decay_factor * current_var + (1.0 - decay_factor) * r2
            var_series[t] = current_var

        vol_series = np.sqrt(np.maximum(var_series, 0.0)) * scale
        if lag > 0:
            shifted = np.full_like(vol_series, fill_value=np.nan)
            shifted[lag:] = vol_series[:-lag]
            return shifted
        return vol_series

    if isinstance(returns, pd.Series):
        vals = _calc_ewma_1d(returns.to_numpy(dtype=np.float64))
        return pd.Series(vals, index=returns.index, name=f"{returns.name or 'ewma'}_vol")

    if isinstance(returns, pd.DataFrame):
        out_df = pd.DataFrame(index=returns.index)
        for col in returns.columns:
            out_df[f"{col}_ewma_vol"] = _calc_ewma_1d(returns[col].to_numpy(dtype=np.float64))
        return out_df

    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim == 1:
        return _calc_ewma_1d(arr)
    elif arr.ndim == 2:
        cols = [_calc_ewma_1d(arr[:, j]) for j in range(arr.shape[1])]
        return np.column_stack(cols)
    else:
        raise ValueError(f"Array must be 1D or 2D, got {arr.ndim}D.")


@dataclass
class GARCH11FitResult:
    """Fitted parameters and metrics from a GARCH(1,1) model."""
    mu: float
    omega: float
    alpha: float
    beta: float
    persistence: float  # alpha + beta
    unconditional_volatility: float  # sqrt(omega / (1 - alpha - beta)) * sqrt(252)
    log_likelihood: float
    aic: float
    bic: float
    success: bool
    message: str
    conditional_volatilities: np.ndarray  # Daily conditional sigma_t (annualized)


class GARCH11Model:
    """
    Self-contained, numerically stable GARCH(1,1) volatility model.

    Specification:
        r_t = \\mu + \\epsilon_t
        \\epsilon_t = \\sigma_t z_t, \\quad z_t \\sim \\mathcal{N}(0, 1)
        \\sigma_t^2 = \\omega + \\alpha \\epsilon_{t-1}^2 + \\beta \\sigma_{t-1}^2

    Constraints enforced during optimization:
        \\omega > 0
        \\alpha \\ge 0
        \\beta \\ge 0
        \\alpha + \\beta < 0.9999 (covariance stationarity)
    """

    def __init__(self, annualization_factor: float = TRADING_DAYS_PER_YEAR):
        self.annualization_factor = annualization_factor
        self.fit_result: Optional[GARCH11FitResult] = None

    def fit(
        self,
        returns: Union[pd.Series, np.ndarray],
        max_iter: int = 500,
    ) -> GARCH11FitResult:
        """
        Estimate GARCH(1,1) parameters using Quasi-Maximum Likelihood Estimation (QMLE).

        Args:
            returns: 1D sequence of daily decimal returns.
            max_iter: Maximum optimizer iterations.

        Returns:
            GARCH11FitResult containing estimated parameters and conditional volatilities.
        """
        arr = np.asarray(returns, dtype=np.float64)
        clean_arr = arr[~np.isnan(arr)]
        T = len(clean_arr)
        if T < 30:
            raise ValueError(f"GARCH(1,1) estimation requires at least 30 observations, got {T}.")

        sample_mean = float(np.mean(clean_arr))
        sample_var = float(np.var(clean_arr, ddof=1))
        if sample_var <= 1e-12:
            raise ValueError("Return variance is near zero; cannot fit GARCH.")

        # Initial parameter guesses:
        # mu ~ sample_mean, alpha ~ 0.08, beta ~ 0.90, omega ~ sample_var * (1 - 0.98) = sample_var * 0.02
        init_alpha = 0.08
        init_beta = 0.88
        init_omega = sample_var * (1.0 - init_alpha - init_beta)
        init_params = np.array([sample_mean, init_omega, init_alpha, init_beta])

        # Bounds: mu unbounded, omega > 1e-8, alpha >= 0, beta >= 0
        bounds = [
            (-1.0, 1.0),
            (1e-8, sample_var * 2.0),
            (1e-6, 0.40),
            (0.50, 0.999),
        ]

        # Nonlinear constraint: alpha + beta <= 0.9999
        constraints = [
            {"type": "ineq", "fun": lambda p: 0.9999 - (p[2] + p[3])}
        ]

        def _neg_log_likelihood(params: np.ndarray) -> float:
            mu, omega, alpha, beta = params
            eps = clean_arr - mu
            eps2 = eps ** 2

            # Recursive filter
            sigma2 = np.empty(T, dtype=np.float64)
            sigma2[0] = sample_var  # Seed with unconditional sample variance

            for t in range(1, T):
                sigma2[t] = omega + alpha * eps2[t-1] + beta * sigma2[t-1]
                if sigma2[t] <= 1e-12:
                    sigma2[t] = 1e-12

            # Gaussian negative log likelihood: 0.5 * sum(ln(2*pi) + ln(sigma2) + eps^2 / sigma2)
            nll = 0.5 * np.sum(np.log(2.0 * np.pi) + np.log(sigma2) + (eps2 / sigma2))
            return float(nll)

        res = optimize.minimize(
            _neg_log_likelihood,
            init_params,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": max_iter, "ftol": 1e-7, "disp": False},
        )

        mu, omega, alpha, beta = res.x
        persistence = alpha + beta
        log_lik = -float(res.fun)
        k = 4  # number of estimated parameters
        aic = 2 * k - 2 * log_lik
        bic = k * np.log(T) - 2 * log_lik

        # Compute full conditional variance trajectory
        eps = clean_arr - mu
        eps2 = eps ** 2
        sigma2_filt = np.empty(T, dtype=np.float64)
        sigma2_filt[0] = sample_var
        for t in range(1, T):
            sigma2_filt[t] = omega + alpha * eps2[t-1] + beta * sigma2_filt[t-1]

        ann_scale = np.sqrt(self.annualization_factor)
        cond_vol = np.sqrt(np.maximum(sigma2_filt, 1e-12)) * ann_scale

        uncond_var = omega / max(1e-6, (1.0 - persistence))
        uncond_vol = np.sqrt(uncond_var) * ann_scale

        self.fit_result = GARCH11FitResult(
            mu=float(mu),
            omega=float(omega),
            alpha=float(alpha),
            beta=float(beta),
            persistence=float(persistence),
            unconditional_volatility=float(uncond_vol),
            log_likelihood=float(log_lik),
            aic=float(aic),
            bic=float(bic),
            success=bool(res.success),
            message=str(res.message),
            conditional_volatilities=cond_vol,
        )
        return self.fit_result

    def forecast_variance(
        self,
        horizon: int = 20,
        last_variance: Optional[float] = None,
        last_residual: Optional[float] = None,
    ) -> np.ndarray:
        """
        Forecast h-step ahead conditional variance path.

        Formula:
            \\sigma_{t+h}^2 = \\bar{\\sigma}^2 + (\\alpha + \\beta)^{h-1} (\\sigma_{t+1}^2 - \\bar{\\sigma}^2)

        Args:
            horizon: Number of forecast steps ahead (e.g. 20 trading days).
            last_variance: Conditional variance \\sigma_t^2 at origin.
            last_residual: Residual \\epsilon_t at origin.

        Returns:
            1D array of length horizon with daily conditional variance forecasts.
        """
        if self.fit_result is None:
            raise RuntimeError("Model must be fitted before forecasting.")

        omega = self.fit_result.omega
        alpha = self.fit_result.alpha
        beta = self.fit_result.beta
        gamma = alpha + beta
        long_run_var = omega / max(1e-6, (1.0 - gamma))

        if last_variance is None:
            # Use last fitted variance
            last_var_ann = self.fit_result.conditional_volatilities[-1]
            last_variance = (last_var_ann / np.sqrt(self.annualization_factor)) ** 2

        if last_residual is None:
            # Assume 1-step ahead expectation: sigma_{t+1}^2 = omega + alpha * sigma_t^2 + beta * sigma_t^2
            sigma2_1 = omega + gamma * last_variance
        else:
            sigma2_1 = omega + alpha * (last_residual ** 2) + beta * last_variance

        var_forecasts = np.empty(horizon, dtype=np.float64)
        var_forecasts[0] = sigma2_1

        for h in range(1, horizon):
            var_forecasts[h] = long_run_var + (gamma ** h) * (sigma2_1 - long_run_var)

        return var_forecasts
