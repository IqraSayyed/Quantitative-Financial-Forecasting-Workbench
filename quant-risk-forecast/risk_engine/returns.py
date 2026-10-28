"""
Risk Engine — Module 1: Return and Portfolio Calculations.

Mathematical Conventions and Architectural Principles:
1. Return Definitions:
   - Simple Return (Discrete):
       R_t = (P_t - P_{t-1}) / P_{t-1} = P_t / P_{t-1} - 1
   - Log Return (Continuously Compounded):
       r_t = ln(P_t / P_{t-1}) = ln(1 + R_t)
   - Inverses:
       R_t = exp(r_t) - 1
       r_t = ln(1 + R_t)

2. Cumulative Compounding:
   - Simple Returns:
       R_{0,T} = \\prod_{t=1}^T (1 + R_t) - 1
   - Log Returns:
       r_{0,T} = \\sum_{t=1}^T r_t
       R_{0,T} = exp(r_{0,T}) - 1

3. Portfolio Aggregation and Non-Additivity of Log Returns:
   - Portfolio simple return is linear in asset weights:
       R_{p,t} = \\sum_{i=1}^N w_{i,t} R_{i,t}
   - CRITICAL ECONOMETRIC RULE: Log returns are NOT linearly additive across assets:
       ln(\\sum_i w_i P_{i,t} / P_{i,t-1}) != \\sum_i w_i ln(P_{i,t} / P_{i,t-1})
     Therefore, multi-asset portfolio returns are always aggregated in simple-return
     space. If portfolio log returns are needed, they are computed from the portfolio
     simple return via r_{p,t} = ln(1 + R_{p,t}).

4. Loss Convention:
   - Portfolio Loss L_t is defined as the negative of portfolio return:
       L_t = -R_{p,t}
   - Positive L_t denotes a financial loss (e.g., R_{p,t} = -0.04 -> L_t = +0.04).
   - Negative L_t denotes a financial gain (e.g., R_{p,t} = +0.03 -> L_t = -0.03).
   - This convention aligns with standard Value-at-Risk (VaR) literature where positive
     quantiles correspond to loss magnitudes.

5. Decimal vs Percentage Representation:
   - All internal mathematical states and calculations are strictly in decimal units
     (e.g., 0.05 represents a 5% return).
   - Formatting helpers are provided strictly for display/presentation purposes.

6. Assumptions on Rebalancing and Missing Data:
   - Fixed weights assume end-of-period rebalancing back to initial target weights w.
   - Dynamic weight matrices W_{t,i} allow time-varying or buy-and-hold simulations.
   - Missing data handling enforces strict alignment across assets, with explicit
     strategies ('raise', 'drop', 'ffill').
"""

from typing import Union, Dict, Sequence, Optional, Literal
import numpy as np
import pandas as pd


MissingDataPolicy = Literal["raise", "drop", "ffill"]


def compute_simple_returns(
    prices: Union[pd.Series, pd.DataFrame, np.ndarray],
) -> Union[pd.Series, pd.DataFrame, np.ndarray]:
    """
    Compute daily simple (discrete) returns from a price series or DataFrame.

    Formula:
        R_t = (P_t - P_{t-1}) / P_{t-1}

    Args:
        prices: Series, DataFrame, or 1D/2D numpy array of positive asset prices.

    Returns:
        Returns in decimal form (same type as input). The first observation is NaN
        for pandas types, or dropped/NaN for arrays.

    Raises:
        ValueError: If prices contain zero or negative values.
    """
    if isinstance(prices, pd.DataFrame):
        if (prices <= 0).any().any():
            raise ValueError("Prices must be strictly positive to compute returns.")
        return prices.pct_change()

    if isinstance(prices, pd.Series):
        if (prices <= 0).any():
            raise ValueError("Prices must be strictly positive to compute returns.")
        return prices.pct_change()

    arr = np.asarray(prices, dtype=np.float64)
    if (arr <= 0).any():
        raise ValueError("Prices must be strictly positive to compute returns.")

    if arr.ndim == 1:
        out = np.full_like(arr, fill_value=np.nan)
        out[1:] = (arr[1:] - arr[:-1]) / arr[:-1]
        return out
    elif arr.ndim == 2:
        out = np.full_like(arr, fill_value=np.nan)
        out[1:, :] = (arr[1:, :] - arr[:-1, :]) / arr[:-1, :]
        return out
    else:
        raise ValueError(f"Array must be 1D or 2D, got {arr.ndim}D.")


def compute_log_returns(
    prices: Union[pd.Series, pd.DataFrame, np.ndarray],
) -> Union[pd.Series, pd.DataFrame, np.ndarray]:
    """
    Compute daily log (continuously compounded) returns from a price series or DataFrame.

    Formula:
        r_t = ln(P_t / P_{t-1})

    Args:
        prices: Series, DataFrame, or 1D/2D numpy array of positive asset prices.

    Returns:
        Log returns in decimal form. First row is NaN.

    Raises:
        ValueError: If prices contain zero or negative values.
    """
    if isinstance(prices, pd.DataFrame):
        if (prices <= 0).any().any():
            raise ValueError("Prices must be strictly positive to compute log returns.")
        return np.log(prices / prices.shift(1))

    if isinstance(prices, pd.Series):
        if (prices <= 0).any():
            raise ValueError("Prices must be strictly positive to compute log returns.")
        return np.log(prices / prices.shift(1))

    arr = np.asarray(prices, dtype=np.float64)
    if (arr <= 0).any():
        raise ValueError("Prices must be strictly positive to compute log returns.")

    if arr.ndim == 1:
        out = np.full_like(arr, fill_value=np.nan)
        out[1:] = np.log(arr[1:] / arr[:-1])
        return out
    elif arr.ndim == 2:
        out = np.full_like(arr, fill_value=np.nan)
        out[1:, :] = np.log(arr[1:, :] / arr[:-1, :])
        return out
    else:
        raise ValueError(f"Array must be 1D or 2D, got {arr.ndim}D.")


def simple_to_log_returns(
    simple_returns: Union[pd.Series, pd.DataFrame, np.ndarray],
) -> Union[pd.Series, pd.DataFrame, np.ndarray]:
    """
    Convert simple returns to log returns.

    Formula:
        r_t = ln(1 + R_t)

    Raises:
        ValueError: If any simple return <= -1.0 (total loss or bankruptcy).
    """
    if isinstance(simple_returns, (pd.Series, pd.DataFrame)):
        valid = simple_returns.dropna()
        if (valid <= -1.0).any().any() if isinstance(valid, pd.DataFrame) else (valid <= -1.0).any():
            raise ValueError("Simple return must be > -1.0 for real-valued log return.")
        return np.log1p(simple_returns)

    arr = np.asarray(simple_returns, dtype=np.float64)
    valid_mask = ~np.isnan(arr)
    if (arr[valid_mask] <= -1.0).any():
        raise ValueError("Simple return must be > -1.0 for real-valued log return.")
    return np.log1p(arr)


def log_to_simple_returns(
    log_returns: Union[pd.Series, pd.DataFrame, np.ndarray],
) -> Union[pd.Series, pd.DataFrame, np.ndarray]:
    """
    Convert log returns to simple returns.

    Formula:
        R_t = exp(r_t) - 1
    """
    if isinstance(log_returns, (pd.Series, pd.DataFrame)):
        return np.expm1(log_returns)
    return np.expm1(np.asarray(log_returns, dtype=np.float64))


def compound_simple_returns(
    simple_returns: Union[pd.Series, np.ndarray, Sequence[float]],
) -> float:
    """
    Calculate the exact geometric cumulative return from a sequence of simple returns.

    Formula:
        R_{0,T} = \\prod_{t=1}^T (1 + R_t) - 1

    Args:
        simple_returns: 1D sequence of decimal simple returns. NaNs are rejected or ignored.

    Returns:
        Scalar cumulative simple return in decimal form.
    """
    arr = np.asarray(simple_returns, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return 0.0
    return float(np.prod(1.0 + arr) - 1.0)


def compound_log_returns(
    log_returns: Union[pd.Series, np.ndarray, Sequence[float]],
    as_simple_cumulative: bool = True,
) -> float:
    """
    Calculate the exact cumulative return from a sequence of log returns.

    Formula:
        r_{0,T} = \\sum_{t=1}^T r_t
        If as_simple_cumulative is True: R_{0,T} = exp(r_{0,T}) - 1

    Args:
        log_returns: 1D sequence of decimal log returns.
        as_simple_cumulative: If True, converts the sum to discrete cumulative return.

    Returns:
        Scalar cumulative return in decimal form.
    """
    arr = np.asarray(log_returns, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return 0.0
    sum_log = float(np.sum(arr))
    return float(np.expm1(sum_log)) if as_simple_cumulative else sum_log


def align_asset_returns(
    returns_df: pd.DataFrame,
    missing_policy: MissingDataPolicy = "drop",
) -> pd.DataFrame:
    """
    Align multi-asset returns and enforce a consistent missing-data policy.

    Args:
        returns_df: DataFrame where each column is an asset's return series,
                    indexed by timestamp/date.
        missing_policy:
            - 'raise': Raises ValueError if any NaN or Inf exists.
            - 'drop': Drops any row containing at least one NaN or Inf.
            - 'ffill': Forward-fills missing values (up to 3 consecutive days),
                       then drops remaining NaNs.

    Returns:
        Cleaned and strictly aligned DataFrame of asset returns.

    Raises:
        ValueError: If 'raise' policy encounters missing data or cleaned DataFrame is empty.
    """
    if not isinstance(returns_df, pd.DataFrame):
        raise TypeError("returns_df must be a pandas DataFrame.")

    df = returns_df.copy()

    # Replace inf with nan
    df = df.replace([np.inf, -np.inf], np.nan)

    if missing_policy == "raise":
        if df.isna().any().any():
            bad_cols = df.columns[df.isna().any()].tolist()
            raise ValueError(
                f"Missing observations encountered in assets: {bad_cols} under 'raise' policy."
            )
        return df

    elif missing_policy == "ffill":
        # Forward fill up to 3 days (e.g. holiday or stale day)
        df = df.ffill(limit=3).dropna(how="any")
        if df.empty:
            raise ValueError("All rows were dropped after forward-filling missing values.")
        return df

    elif missing_policy == "drop":
        df = df.dropna(how="any")
        if df.empty:
            raise ValueError("All rows were dropped due to missing values under 'drop' policy.")
        return df

    else:
        raise ValueError(f"Unknown missing_policy: '{missing_policy}'")


def normalize_weights(
    weights: Union[Dict[str, float], pd.Series, np.ndarray, Sequence[float]],
    asset_names: Optional[Sequence[str]] = None,
    tolerance: float = 1e-4,
) -> np.ndarray:
    """
    Validate and normalize portfolio asset weights so they sum to 1.0.

    Args:
        weights: Dictionary mapping asset -> weight, pd.Series, or 1D array/sequence.
        asset_names: Optional sequence of asset names to align dictionary/Series keys.
        tolerance: Allowed discrepancy from 1.0 before raising ValueError.

    Returns:
        1D float64 numpy array of normalized weights summing to 1.0.

    Raises:
        ValueError: If weights contain negative values (when long-only), NaNs,
                    or do not sum to 1.0 within tolerance.
    """
    if isinstance(weights, dict):
        if asset_names is None:
            asset_names = list(weights.keys())
        w_list = [weights[name] for name in asset_names]
        w_arr = np.asarray(w_list, dtype=np.float64)
    elif isinstance(weights, pd.Series):
        if asset_names is not None:
            w_arr = weights.reindex(asset_names).to_numpy(dtype=np.float64)
        else:
            w_arr = weights.to_numpy(dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)

    if np.isnan(w_arr).any() or np.isinf(w_arr).any():
        raise ValueError("Portfolio weights contain NaN or Inf values.")

    total_weight = float(np.sum(w_arr))
    if abs(total_weight - 1.0) > tolerance:
        raise ValueError(
            f"Portfolio weights sum to {total_weight:.6f}, which violates unity constraint (tol={tolerance})."
        )

    # Normalize slight floating point imprecisions to exact 1.0
    return w_arr / total_weight


def compute_portfolio_return(
    asset_returns: pd.DataFrame,
    weights: Union[Dict[str, float], pd.Series, np.ndarray, Sequence[float], pd.DataFrame],
    missing_policy: MissingDataPolicy = "drop",
) -> pd.Series:
    """
    Aggregate individual asset simple returns into a single portfolio simple return series.

    Assumptions:
    1. Asset returns must be simple (discrete) returns in decimal format.
    2. Fixed weights: If a 1D vector or dict is provided, daily rebalancing is assumed
       (i.e. portfolio is rebalanced back to target weights w at the start of each period t).
    3. Time-varying weights: If a 2D DataFrame of weights is provided, its index must
       match asset_returns and columns must match assets.
    4. Asset alignment: Missing values are handled per `missing_policy`.

    Formula:
        R_{p,t} = \\sum_{i=1}^N w_{i,t} R_{i,t}

    Args:
        asset_returns: DataFrame where each column is an asset's daily simple return.
        weights: Target weights (dict, Series, 1D array, or 2D DataFrame).
        missing_policy: Handling policy for missing values ('raise', 'drop', 'ffill').

    Returns:
        pd.Series of portfolio daily simple returns, indexed by timestamp/date.
    """
    clean_returns = align_asset_returns(asset_returns, missing_policy=missing_policy)
    assets = list(clean_returns.columns)
    num_assets = len(assets)

    if isinstance(weights, pd.DataFrame):
        # Time-varying weights
        w_df = weights.reindex(index=clean_returns.index, columns=assets)
        if w_df.isna().any().any():
            raise ValueError("Time-varying weight DataFrame has missing values after alignment.")
        # Check sum of weights per row
        row_sums = w_df.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-3):
            raise ValueError("Time-varying weights do not sum to 1.0 on all dates.")
        port_ret = (clean_returns * w_df).sum(axis=1)
        port_ret.name = "portfolio_return"
        return port_ret

    w_vec = normalize_weights(weights, asset_names=assets)
    if len(w_vec) != num_assets:
        raise ValueError(
            f"Weight dimension mismatch: received {len(w_vec)} weights for {num_assets} assets."
        )

    # Linear matrix multiplication: R_p = R * w
    port_values = clean_returns.to_numpy(dtype=np.float64) @ w_vec
    port_series = pd.Series(port_values, index=clean_returns.index, name="portfolio_return")
    return port_series


def compute_portfolio_loss(
    portfolio_returns: Union[pd.Series, np.ndarray, Sequence[float]],
) -> Union[pd.Series, np.ndarray]:
    """
    Compute portfolio loss from portfolio simple returns.

    Loss Convention:
        L_t = -R_{p,t}

    A negative return (-0.05) produces a positive loss (+0.05).
    A positive return (+0.02) produces a negative loss (-0.02).

    Args:
        portfolio_returns: Portfolio simple returns in decimal format.

    Returns:
        Portfolio loss series or array in decimal format.
    """
    if isinstance(portfolio_returns, pd.Series):
        loss = -portfolio_returns
        loss.name = "portfolio_loss"
        return loss

    arr = np.asarray(portfolio_returns, dtype=np.float64)
    return -arr


def to_percent(
    value: Union[float, np.ndarray, pd.Series],
    precision: int = 2,
    include_sign: bool = False,
) -> Union[str, np.ndarray, pd.Series]:
    """
    Format decimal returns/losses into human-readable percentage strings.

    Args:
        value: Scalar float, numpy array, or pandas Series in decimal format (e.g. 0.052).
        precision: Number of decimal places (default 2 -> '5.20%').
        include_sign: If True, prefixes positive numbers with '+' (e.g. '+5.20%').

    Returns:
        Formatted percentage string, numpy array of strings, or pandas Series of strings.
    """
    fmt = f"{{:{'+' if include_sign else ''}.{precision}f}}%"

    if isinstance(value, pd.Series):
        return value.map(lambda x: fmt.format(x * 100.0) if pd.notna(x) else "NaN")

    if isinstance(value, np.ndarray):
        vectorized_fmt = np.vectorize(
            lambda x: fmt.format(x * 100.0) if not np.isnan(x) else "NaN"
        )
        return vectorized_fmt(value)

    if pd.isna(value):
        return "NaN"

    return fmt.format(float(value) * 100.0)
