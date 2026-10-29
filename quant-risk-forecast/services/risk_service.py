"""
Risk Analysis Service for Quant Risk Forecast Platform.

Connects validated historical price observations directly to the Module 7 Risk Engine:
- Daily simple returns via risk_engine.returns
- Rolling historical volatility (20d, 60d, 252d) via risk_engine.volatility
- Peak and Underwater Drawdown Series via risk_engine
- Non-parametric Historical Value-at-Risk (95% & 99%) and Expected Shortfall (CVaR) via risk_engine.var_calculator
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import numpy as np
import pandas as pd

from schemas.risk import RiskAnalysis, VolatilityPoint, DrawdownPoint
from services.market_data_service import market_data_service, InsufficientDataError
from risk_engine.returns import compute_simple_returns
from risk_engine.volatility import compute_rolling_volatility
from risk_engine.var_calculator import compute_historical_var, compute_historical_es

logger = logging.getLogger("quant_risk.services.risk")


class RiskService:
    """
    Quantitative Risk Analysis Service backed by the verified Module 7 Risk Engine.
    """

    def analyze_risk(self, symbol: str) -> RiskAnalysis:
        """
        Compute real historical volatility, drawdowns, and tail risk metrics (VaR/ES).
        """
        clean_symbol = symbol.strip().upper()
        if not market_data_service.is_asset_supported(clean_symbol):
            raise ValueError(f"Asset '{clean_symbol}' not supported.")

        df = market_data_service.get_historical_df(clean_symbol)
        if len(df) < 60:
            raise InsufficientDataError(f"Insufficient history for {clean_symbol}: {len(df)} rows found, minimum 60 required.")

        # 1. Compute daily simple returns
        closes = pd.Series(df["close"].values, index=pd.to_datetime(df["date"]))
        returns = compute_simple_returns(closes).dropna()

        if len(returns) < 30:
            raise InsufficientDataError(f"Insufficient clean return observations for {clean_symbol}.")

        # 2. Compute rolling volatility series
        vol20_series = compute_rolling_volatility(returns, window=20, annualize=True)
        vol60_series = compute_rolling_volatility(returns, window=60, annualize=True)

        # Full sample or 252-day annualized volatility
        vol_window = min(252, len(returns))
        realized_vol_252 = float(returns.iloc[-vol_window:].std(ddof=1) * np.sqrt(252.0) * 100.0)
        realized_vol_20 = float(vol20_series.dropna().iloc[-1] * 100.0) if not vol20_series.dropna().empty else realized_vol_252
        realized_vol_60 = float(vol60_series.dropna().iloc[-1] * 100.0) if not vol60_series.dropna().empty else realized_vol_252

        # 3. Compute drawdown and peak series
        close_vals = df["close"].values
        dates = df["date"].values
        cum_max = np.maximum.accumulate(close_vals)
        drawdowns = (close_vals - cum_max) / cum_max

        drawdown_points: List[DrawdownPoint] = []
        volatility_points: List[VolatilityPoint] = []

        # Build chronological series for the last 180 days (or available length)
        display_length = min(180, len(df))
        start_idx = len(df) - display_length

        for i in range(start_idx, len(df)):
            d_str = str(dates[i])
            dd_pct = float(drawdowns[i] * 100.0)
            peak_val = float(cum_max[i])

            drawdown_points.append(DrawdownPoint(
                date=d_str,
                drawdown=round(dd_pct, 2),
                peak=round(peak_val, 2),
            ))

            v20_val = float(vol20_series.iloc[i - 1] * 100.0) if i - 1 < len(vol20_series) and pd.notna(vol20_series.iloc[i - 1]) else realized_vol_20
            v60_val = float(vol60_series.iloc[i - 1] * 100.0) if i - 1 < len(vol60_series) and pd.notna(vol60_series.iloc[i - 1]) else realized_vol_60

            volatility_points.append(VolatilityPoint(
                date=d_str,
                vol20d=round(v20_val, 2),
                vol60d=round(v60_val, 2),
            ))

        max_drawdown = float(np.min(drawdowns) * 100.0)
        current_drawdown = float(drawdowns[-1] * 100.0)

        # 4. Compute Historical VaR & Expected Shortfall (CVaR)
        # Loss convention in risk_engine is L = -R (positive when losing money)
        losses = -returns.values

        var95_loss, _, var95_warn = compute_historical_var(losses, confidence_level=0.95)
        var99_loss, _, var99_warn = compute_historical_var(losses, confidence_level=0.99)
        cvar95_loss, _, _, cvar95_warn = compute_historical_es(losses, confidence_level=0.95)
        cvar99_loss, _, _, cvar99_warn = compute_historical_es(losses, confidence_level=0.99)

        # Frontend expects return space negative percentages for red loss display
        var95_pct = round(-float(var95_loss) * 100.0, 2)
        var99_pct = round(-float(var99_loss) * 100.0, 2)
        cvar95_pct = round(-float(cvar95_loss) * 100.0, 2)
        cvar99_pct = round(-float(cvar99_loss) * 100.0, 2)

        warnings: List[str] = []
        warnings.extend(var95_warn)
        warnings.extend(var99_warn)
        warnings.append("Risk metrics evaluated using non-parametric 1-day historical simulation.")
        warnings.append("Metrics represent historical downside risk; they do not imply forecast-conditioned distributions.")

        last_date = str(df["date"].iloc[-1])

        return RiskAnalysis(
            asset=clean_symbol,
            realizedVol20d=round(realized_vol_20, 1),
            realizedVol60d=round(realized_vol_60, 1),
            realizedVol252d=round(realized_vol_252, 1),
            maxDrawdown=round(max_drawdown, 1),
            currentDrawdown=round(current_drawdown, 2),
            var95=var95_pct,
            var99=var99_pct,
            cvar95=cvar95_pct,
            cvar99=cvar99_pct,
            volatilitySeries=volatility_points,
            drawdownSeries=drawdown_points,
            isSimulated=False,
            calculationDate=last_date,
            observationCount=len(df),
            warnings=warnings,
        )


# Global singleton instance
risk_service = RiskService()
