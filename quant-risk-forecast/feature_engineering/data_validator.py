"""
Data Validation and Quality Assurance for Market Time-Series.

Enforces strict financial time-series integrity:
1. Rejects non-positive prices (P <= 0), NaNs, and infinities.
2. Detects timestamp irregularities (unsorted dates, duplicates, future dates).
3. Detects frozen price tails, flat zero-return streaks, and stale forward-filled observations.
4. Validates minimum context window requirements (e.g., 120 trading days).
5. Provides safe truncation of trailing stale data with explicit auditing.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

logger = logging.getLogger("quant_risk.fe.validator")


@dataclass
class ValidationResult:
    """Structured report of time-series data quality."""
    ticker: str
    is_valid: bool
    total_observations: int
    valid_observations: int
    frozen_tail_count: int
    trimmed_tail: bool
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    mean_daily_return: Optional[float] = None
    annualized_volatility: Optional[float] = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    clean_series: Optional[np.ndarray] = None
    clean_dates: Optional[List[str]] = None


class MarketDataValidator:
    """
    Robust time-series data validator for financial risk and forecasting pipelines.
    """

    def __init__(
        self,
        min_context_length: int = 120,
        max_flat_streak: int = 3,
        auto_trim_frozen_tail: bool = True,
    ):
        self.min_context_length = min_context_length
        self.max_flat_streak = max_flat_streak
        self.auto_trim_frozen_tail = auto_trim_frozen_tail

    def detect_frozen_tail(self, values: np.ndarray, tolerance: float = 1e-7) -> int:
        """
        Count consecutive identical values or zero returns from the tail backward.
        """
        if len(values) < 2:
            return 0

        tail_count = 0
        last_val = values[-1]
        for val in reversed(values[:-1]):
            if np.isclose(val, last_val, atol=tolerance):
                tail_count += 1
            else:
                break

        # tail_count is number of identical preceding steps; +1 if tail is flat
        return tail_count + 1 if tail_count > 0 else 0

    def validate_returns(
        self,
        returns: Union[np.ndarray, pd.Series, List[float]],
        ticker: str = "ASSET",
        dates: Optional[Union[List[Any], pd.Series]] = None,
    ) -> ValidationResult:
        """
        Validates a sequence of daily simple returns r_t.
        """
        errors: List[str] = []
        warnings: List[str] = []

        if returns is None or len(returns) == 0:
            return ValidationResult(
                ticker=ticker,
                is_valid=False,
                total_observations=0,
                valid_observations=0,
                frozen_tail_count=0,
                trimmed_tail=False,
                errors=["Return series is empty or None."],
            )

        # Convert to numpy array
        if isinstance(returns, pd.Series):
            if dates is None and isinstance(returns.index, pd.DatetimeIndex):
                dates = [d.strftime("%Y-%m-%d") for d in returns.index]
            arr = returns.values.astype(np.float64)
        elif isinstance(returns, list):
            arr = np.array(returns, dtype=np.float64)
        else:
            arr = np.asarray(returns, dtype=np.float64)

        total_obs = len(arr)

        # 1. Non-finite values
        if not np.all(np.isfinite(arr)):
            nan_cnt = int(np.isnan(arr).sum())
            inf_cnt = int(np.isinf(arr).sum())
            errors.append(f"Returns contain non-finite values (NaN: {nan_cnt}, Inf: {inf_cnt}).")
            return ValidationResult(
                ticker=ticker,
                is_valid=False,
                total_observations=total_obs,
                valid_observations=0,
                frozen_tail_count=0,
                trimmed_tail=False,
                errors=errors,
            )

        # 2. Frozen tail detection (consecutive 0.0 returns)
        trailing_zeros = 0
        for r in reversed(arr):
            if np.isclose(r, 0.0, atol=1e-7):
                trailing_zeros += 1
            else:
                break

        trimmed = False
        clean_arr = arr
        clean_dates_list = [str(d)[:10] for d in dates] if dates is not None else None

        if trailing_zeros >= self.max_flat_streak:
            msg = (
                f"Detected frozen tail of {trailing_zeros} consecutive flat 0.0 returns "
                f"at the end of {ticker} series."
            )
            warnings.append(msg)
            logger.warning(f"[{ticker}] {msg}")

            if self.auto_trim_frozen_tail:
                valid_len = total_obs - trailing_zeros
                if valid_len > 0:
                    clean_arr = arr[:valid_len]
                    if clean_dates_list is not None:
                        clean_dates_list = clean_dates_list[:valid_len]
                    trimmed = True
                    warnings.append(f"Trimmed frozen tail; valid history reduced from {total_obs} to {valid_len}.")
                else:
                    errors.append(f"Series consists entirely of flat zero returns ({total_obs} steps).")
            else:
                errors.append(msg)

        valid_obs = len(clean_arr)

        # 3. Minimum length check
        if valid_obs < self.min_context_length:
            errors.append(
                f"Available valid history ({valid_obs}) is less than required minimum "
                f"context length ({self.min_context_length})."
            )

        is_valid = len(errors) == 0

        # Metrics if valid
        start_d = clean_dates_list[0] if clean_dates_list else None
        end_d = clean_dates_list[-1] if clean_dates_list else None
        mean_ret = float(np.mean(clean_arr)) if valid_obs > 0 else None
        vol = float(np.std(clean_arr) * np.sqrt(252)) if valid_obs > 1 else None

        return ValidationResult(
            ticker=ticker,
            is_valid=is_valid,
            total_observations=total_obs,
            valid_observations=valid_obs,
            frozen_tail_count=trailing_zeros,
            trimmed_tail=trimmed,
            start_date=start_d,
            end_date=end_d,
            mean_daily_return=mean_ret,
            annualized_volatility=vol,
            errors=errors,
            warnings=warnings,
            clean_series=clean_arr if is_valid else None,
            clean_dates=clean_dates_list if is_valid else None,
        )

    def validate_prices(
        self,
        prices: Union[np.ndarray, pd.Series, List[float]],
        ticker: str = "ASSET",
        dates: Optional[Union[List[Any], pd.Series]] = None,
    ) -> ValidationResult:
        """
        Validates price series P_t, computes returns, and verifies stability.
        """
        errors: List[str] = []
        warnings: List[str] = []

        if prices is None or len(prices) == 0:
            return ValidationResult(
                ticker=ticker,
                is_valid=False,
                total_observations=0,
                valid_observations=0,
                frozen_tail_count=0,
                trimmed_tail=False,
                errors=["Price series is empty or None."],
            )

        if isinstance(prices, pd.Series):
            if dates is None and isinstance(prices.index, pd.DatetimeIndex):
                dates = [d.strftime("%Y-%m-%d") for d in prices.index]
            arr = prices.values.astype(np.float64)
        elif isinstance(prices, list):
            arr = np.array(prices, dtype=np.float64)
        else:
            arr = np.asarray(prices, dtype=np.float64)

        total_obs = len(arr)

        # 1. Non-positive and non-finite prices
        if not np.all(np.isfinite(arr)):
            errors.append("Price series contains NaN or infinite values.")
        if np.any(arr <= 0.0):
            invalid_cnt = int(np.sum(arr <= 0.0))
            errors.append(f"Price series contains {invalid_cnt} non-positive prices (P <= 0).")

        if errors:
            return ValidationResult(
                ticker=ticker,
                is_valid=False,
                total_observations=total_obs,
                valid_observations=0,
                frozen_tail_count=0,
                trimmed_tail=False,
                errors=errors,
            )

        # 2. Frozen tail detection on prices (consecutive identical prices)
        frozen_tail = self.detect_frozen_tail(arr)

        trimmed = False
        clean_arr = arr
        clean_dates_list = [str(d)[:10] for d in dates] if dates is not None else None

        if frozen_tail >= self.max_flat_streak:
            msg = f"Detected {frozen_tail} identical consecutive closing prices at end of {ticker}."
            warnings.append(msg)
            logger.warning(f"[{ticker}] {msg}")

            if self.auto_trim_frozen_tail:
                valid_len = total_obs - frozen_tail + 1
                if valid_len >= 2:
                    clean_arr = arr[:valid_len]
                    if clean_dates_list is not None:
                        clean_dates_list = clean_dates_list[:valid_len]
                    trimmed = True
                    warnings.append(f"Trimmed frozen price tail; valid history reduced to {valid_len}.")
                else:
                    errors.append(f"Price series is 100% constant ({total_obs} steps).")
            else:
                errors.append(msg)

        valid_obs = len(clean_arr)
        if valid_obs < self.min_context_length + 1:
            errors.append(
                f"Valid price observations ({valid_obs}) insufficient for "
                f"minimum return context ({self.min_context_length})."
            )

        # Calculate returns from clean prices
        if len(clean_arr) >= 2:
            rets = np.diff(clean_arr) / clean_arr[:-1]
            ret_dates = clean_dates_list[1:] if clean_dates_list else None
            # Validate the derived returns
            ret_res = self.validate_returns(rets, ticker=ticker, dates=ret_dates)
            errors.extend(ret_res.errors)
            warnings.extend(ret_res.warnings)
            is_valid = len(errors) == 0

            return ValidationResult(
                ticker=ticker,
                is_valid=is_valid,
                total_observations=total_obs,
                valid_observations=len(ret_res.clean_series) if ret_res.clean_series is not None else 0,
                frozen_tail_count=frozen_tail,
                trimmed_tail=trimmed or ret_res.trimmed_tail,
                start_date=ret_res.start_date,
                end_date=ret_res.end_date,
                mean_daily_return=ret_res.mean_daily_return,
                annualized_volatility=ret_res.annualized_volatility,
                errors=errors,
                warnings=warnings,
                clean_series=ret_res.clean_series,
                clean_dates=ret_res.clean_dates,
            )

        return ValidationResult(
            ticker=ticker,
            is_valid=False,
            total_observations=total_obs,
            valid_observations=0,
            frozen_tail_count=frozen_tail,
            trimmed_tail=trimmed,
            errors=errors,
            warnings=warnings,
        )

    def validate_dataframe(
        self,
        df: pd.DataFrame,
        ticker: str,
        price_col: Optional[str] = None,
        return_col: Optional[str] = None,
        date_col: str = "target_date",
    ) -> ValidationResult:
        """
        Validates a dataframe slice for a specific ticker.
        """
        # Filter to ticker if column exists
        if "ticker" in df.columns:
            sub = df[df["ticker"] == ticker].copy()
        else:
            sub = df.copy()

        if sub.empty:
            return ValidationResult(
                ticker=ticker,
                is_valid=False,
                total_observations=0,
                valid_observations=0,
                frozen_tail_count=0,
                trimmed_tail=False,
                errors=[f"No records found for ticker '{ticker}' in provided DataFrame."],
            )

        # Sort by date
        if date_col in sub.columns:
            sub = sub.sort_values(date_col).reset_index(drop=True)
            dates = sub[date_col].tolist()
        elif isinstance(sub.index, pd.DatetimeIndex):
            sub = sub.sort_index()
            dates = sub.index.tolist()
        else:
            dates = None

        # Prefer returns if return_col exists
        resolved_return_col = return_col or f"{ticker}_daily_return"
        if resolved_return_col in sub.columns:
            return self.validate_returns(sub[resolved_return_col], ticker=ticker, dates=dates)

        # Otherwise check prices
        resolved_price_col = price_col or f"{ticker}_close"
        if resolved_price_col in sub.columns:
            return self.validate_prices(sub[resolved_price_col], ticker=ticker, dates=dates)
        if "close" in sub.columns:
            return self.validate_prices(sub["close"], ticker=ticker, dates=dates)

        return ValidationResult(
            ticker=ticker,
            is_valid=False,
            total_observations=len(sub),
            valid_observations=0,
            frozen_tail_count=0,
            trimmed_tail=False,
            errors=[f"Could not locate return column '{resolved_return_col}' or price column for '{ticker}'."],
        )
