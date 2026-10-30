"""
Risk Analysis Service for Quant Risk Forecast Platform.

Connects validated historical price observations to the independent Module 7
Risk Engine (`risk_engine/`) and formats the results for the API.

The engine is the source of truth for calculation semantics:

* returns              — daily simple returns, decimal units
* loss convention      — ``L_t = -R_t`` (positive = loss)
* volatility           — sample stdev of daily returns x sqrt(252), fraction
* VaR / ES             — positive loss thresholds, decimal
* backtesting          — Kupiec POF, Christoffersen independence, Basel zone

The API converts decimal losses to **negative return percentages**
(e.g. -2.5 means a 2.5% loss) and states that convention explicitly in
``RiskConventions`` so the frontend cannot misread the sign or unit.

Nothing is imputed: a metric that cannot be computed is returned as ``None``
and listed as unavailable with a reason.
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from risk_engine.backtest import VaRBacktester
from risk_engine.returns import compute_simple_returns
from risk_engine.var_calculator import (
    PortfolioRiskCalculator,
    compute_historical_es,
    compute_historical_var,
    compute_parametric_normal_var_es,
    compute_parametric_student_t_var_es,
)
from risk_engine.volatility import (
    GARCH11Model,
    compute_ewma_volatility,
    compute_rolling_volatility,
)
from schemas.risk import (
    DrawdownPoint,
    GarchSummary,
    ParametricRisk,
    RiskAnalysis,
    RiskConventions,
    RiskMethodStatus,
    RollingRiskPoint,
    VarBacktestSummary,
    VolatilityPoint,
)
from services.market_data_service import (
    AssetNotFoundError,
    InsufficientDataError,
    market_data_service,
)

logger = logging.getLogger("quant_risk.services.risk")

MIN_OBSERVATIONS = 60
SERIES_LENGTH = 180
ROLLING_RISK_WINDOW = 250
RISK_FREE_CONFIDENCE = 0.95
# Heavy methods run on a bounded recent sample so requests stay responsive on
# multi-decade histories; historical VaR/ES still uses the full sample.
GARCH_MAX_OBSERVATIONS = 2500
ROLLING_RISK_MAX_OBSERVATIONS = 750


class RiskService:
    """Historical risk analytics backed by the Module 7 Risk Engine."""

    @staticmethod
    def _to_loss_percent(positive_loss_decimal: float) -> float:
        """Engine loss (positive decimal) -> negative return percentage."""
        return round(-float(positive_loss_decimal) * 100.0, 4)

    def analyze_risk(self, symbol: str) -> RiskAnalysis:
        clean_symbol = symbol.strip().upper()
        if not market_data_service.is_asset_supported(clean_symbol):
            raise AssetNotFoundError(
                f"Asset '{clean_symbol}' is not in the supported asset universe."
            )

        df = market_data_service.get_historical_df(clean_symbol)
        if len(df) < MIN_OBSERVATIONS:
            raise InsufficientDataError(
                f"Insufficient history for {clean_symbol}: {len(df)} observations, "
                f"minimum {MIN_OBSERVATIONS} required."
            )

        closes = pd.Series(
            df["close"].to_numpy(dtype=np.float64),
            index=pd.to_datetime(df["date"]),
        )
        returns = compute_simple_returns(closes).dropna()
        if len(returns) < 30:
            raise InsufficientDataError(
                f"Insufficient clean return observations for {clean_symbol}."
            )

        warnings: List[str] = []
        methods: List[RiskMethodStatus] = []

        # -------------------------------------------------------------
        # Volatility
        # -------------------------------------------------------------
        vol20 = compute_rolling_volatility(returns, window=20, annualize=True)
        vol60 = compute_rolling_volatility(returns, window=60, annualize=True)
        ewma = compute_ewma_volatility(returns, decay_factor=0.94, annualize=True)

        realized_vol_20 = self._last_valid_percent(vol20)
        realized_vol_60 = self._last_valid_percent(vol60)
        ewma_vol = self._last_valid_percent(ewma)
        sample = returns.iloc[-min(252, len(returns)):]
        realized_vol_252 = (
            round(float(np.std(sample.to_numpy(), ddof=1) * np.sqrt(252.0) * 100.0), 4)
            if len(sample) > 1
            else None
        )
        methods.append(
            RiskMethodStatus(id="rolling_volatility", name="Rolling volatility (20d/60d/252d)", status="computed")
        )
        methods.append(
            RiskMethodStatus(id="ewma_volatility", name="EWMA volatility (lambda=0.94)", status="computed")
        )

        # -------------------------------------------------------------
        # Drawdowns
        # -------------------------------------------------------------
        close_values = df["close"].to_numpy(dtype=np.float64)
        dates = df["date"].to_numpy()
        peaks = np.maximum.accumulate(close_values)
        drawdowns = (close_values - peaks) / peaks

        display_start = max(0, len(df) - SERIES_LENGTH)
        drawdown_points = [
            DrawdownPoint(
                date=str(dates[i]),
                drawdown=round(float(drawdowns[i] * 100.0), 4),
                peak=round(float(peaks[i]), 2),
            )
            for i in range(display_start, len(df))
        ]

        # Volatility and rolling-risk series share the return dates.
        display_returns = returns.iloc[-SERIES_LENGTH:]
        volatility_points: List[VolatilityPoint] = []
        for date, ret in display_returns.items():
            vol20_value = vol20.get(date)
            vol60_value = vol60.get(date)
            volatility_points.append(
                VolatilityPoint(
                    date=pd.Timestamp(date).strftime("%Y-%m-%d"),
                    vol20d=(
                        round(float(vol20_value) * 100.0, 4)
                        if pd.notna(vol20_value)
                        else None
                    ),
                    vol60d=(
                        round(float(vol60_value) * 100.0, 4)
                        if pd.notna(vol60_value)
                        else None
                    ),
                )
            )

        # -------------------------------------------------------------
        # Historical VaR / ES (full sample)
        # -------------------------------------------------------------
        losses = -returns.to_numpy(dtype=np.float64)

        var95_loss, _, var95_warnings = compute_historical_var(losses, confidence_level=0.95)
        var99_loss, tail99, var99_warnings = compute_historical_var(losses, confidence_level=0.99)
        cvar95_loss, _, tail95, cvar95_warnings = compute_historical_es(losses, confidence_level=0.95)
        cvar99_loss, _, _, cvar99_warnings = compute_historical_es(losses, confidence_level=0.99)

        warnings.extend(
            dict.fromkeys(var95_warnings + var99_warnings + cvar95_warnings + cvar99_warnings)
        )
        methods.append(
            RiskMethodStatus(
                id="historical_var",
                name="Historical simulation VaR / ES (95%, 99%)",
                status="computed",
            )
        )

        # -------------------------------------------------------------
        # Parametric VaR / ES
        # -------------------------------------------------------------
        parametric_normal: Optional[ParametricRisk] = None
        try:
            normal_var95, normal_es95 = compute_parametric_normal_var_es(
                returns.to_numpy(), confidence_level=0.95
            )
            normal_var99, normal_es99 = compute_parametric_normal_var_es(
                returns.to_numpy(), confidence_level=0.99
            )
            parametric_normal = ParametricRisk(
                var95=self._to_loss_percent(normal_var95),
                var99=self._to_loss_percent(normal_var99),
                cvar95=self._to_loss_percent(normal_es95),
                cvar99=self._to_loss_percent(normal_es99),
            )
            methods.append(
                RiskMethodStatus(id="parametric_normal", name="Parametric Gaussian VaR / ES", status="computed")
            )
        except Exception as exc:  # noqa: BLE001 - optional method
            methods.append(
                RiskMethodStatus(
                    id="parametric_normal",
                    name="Parametric Gaussian VaR / ES",
                    status="unavailable",
                    reason=str(exc),
                )
            )

        parametric_student_t: Optional[ParametricRisk] = None
        try:
            t_var95, t_es95 = compute_parametric_student_t_var_es(
                returns.to_numpy(), confidence_level=0.95
            )
            t_var99, t_es99 = compute_parametric_student_t_var_es(
                returns.to_numpy(), confidence_level=0.99
            )
            parametric_student_t = ParametricRisk(
                var95=self._to_loss_percent(t_var95),
                var99=self._to_loss_percent(t_var99),
                cvar95=self._to_loss_percent(t_es95),
                cvar99=self._to_loss_percent(t_es99),
            )
            methods.append(
                RiskMethodStatus(id="parametric_student_t", name="Parametric Student-t VaR / ES", status="computed")
            )
        except Exception as exc:  # noqa: BLE001
            methods.append(
                RiskMethodStatus(
                    id="parametric_student_t",
                    name="Parametric Student-t VaR / ES",
                    status="unavailable",
                    reason=str(exc),
                )
            )

        # -------------------------------------------------------------
        # GARCH(1,1)
        # -------------------------------------------------------------
        garch_summary: Optional[GarchSummary] = None
        try:
            garch = GARCH11Model()
            garch_sample = returns.iloc[-GARCH_MAX_OBSERVATIONS:].to_numpy(dtype=np.float64)
            fit = garch.fit(garch_sample)
            garch_summary = GarchSummary(
                alpha=round(fit.alpha, 6),
                beta=round(fit.beta, 6),
                persistence=round(fit.persistence, 6),
                unconditionalVolAnnualized=round(fit.unconditional_volatility * 100.0, 4),
                currentConditionalVolAnnualized=round(
                    float(fit.conditional_volatilities[-1]) * 100.0, 4
                ),
                logLikelihood=round(fit.log_likelihood, 4),
                converged=bool(fit.success),
            )
            methods.append(
                RiskMethodStatus(id="garch_11", name="GARCH(1,1) conditional volatility", status="computed")
            )
            if not fit.success:
                warnings.append(f"GARCH(1,1) optimizer did not converge: {fit.message}")
        except Exception as exc:  # noqa: BLE001 - engine raises ValueError on short data
            logger.info("GARCH unavailable for %s: %s", clean_symbol, exc)
            methods.append(
                RiskMethodStatus(
                    id="garch_11",
                    name="GARCH(1,1) conditional volatility",
                    status="unavailable",
                    reason=str(exc),
                )
            )

        # -------------------------------------------------------------
        # Rolling VaR / ES and VaR backtest
        # -------------------------------------------------------------
        rolling_risk_series: List[RollingRiskPoint] = []
        backtest_summary: Optional[VarBacktestSummary] = None
        try:
            calculator = PortfolioRiskCalculator(
                confidence_levels=(RISK_FREE_CONFIDENCE,), missing_policy="drop"
            )
            rolling_losses = pd.Series(losses, index=returns.index).iloc[
                -ROLLING_RISK_MAX_OBSERVATIONS:
            ]
            rolling = calculator.compute_rolling_risk(
                rolling_losses, window=ROLLING_RISK_WINDOW
            )
            # Drop the leading undefined part of the rolling window so the
            # series never starts with a run of all-null points.
            defined = rolling.dropna(subset=["var_95"])
            rolling_tail = defined.iloc[-SERIES_LENGTH:]
            for date, row in rolling_tail.iterrows():
                rolling_risk_series.append(
                    RollingRiskPoint(
                        date=pd.Timestamp(date).strftime("%Y-%m-%d"),
                        var95=(
                            round(-float(row["var_95"]) * 100.0, 4)
                            if pd.notna(row["var_95"])
                            else None
                        ),
                        es95=(
                            round(-float(row["es_95"]) * 100.0, 4)
                            if pd.notna(row["es_95"])
                            else None
                        ),
                    )
                )

            aligned = pd.DataFrame(
                {
                    "loss": rolling_losses,
                    "var": rolling["var_95"],
                }
            ).dropna()
            if len(aligned) >= 30:
                result = VaRBacktester().evaluate(
                    aligned["loss"],
                    aligned["var"],
                    confidence_level=RISK_FREE_CONFIDENCE,
                )
                backtest_summary = VarBacktestSummary(
                    confidenceLevel=RISK_FREE_CONFIDENCE,
                    observations=result.total_observations,
                    exceptions=result.observed_exceptions,
                    expectedExceptions=round(result.expected_exceptions, 2),
                    observedRate=round(result.observed_rate, 4),
                    kupiecPValue=round(result.kupiec_pof_pvalue, 4),
                    christoffersenPValue=round(result.christoffersen_ind_pvalue, 4),
                    baselZone=str(result.basel_zone),
                    window=ROLLING_RISK_WINDOW,
                    warnings=result.warnings,
                )
                warnings.extend(result.warnings)
                methods.append(
                    RiskMethodStatus(
                        id="var_backtest",
                        name="Rolling VaR backtest (Kupiec / Christoffersen / Basel)",
                        status="computed",
                    )
                )
            else:
                methods.append(
                    RiskMethodStatus(
                        id="var_backtest",
                        name="Rolling VaR backtest (Kupiec / Christoffersen / Basel)",
                        status="unavailable",
                        reason="Fewer than 30 overlapping rolling-VaR observations.",
                    )
                )
        except Exception as exc:  # noqa: BLE001
            logger.info("Rolling VaR backtest unavailable for %s: %s", clean_symbol, exc)
            methods.append(
                RiskMethodStatus(
                    id="var_backtest",
                    name="Rolling VaR backtest (Kupiec / Christoffersen / Basel)",
                    status="unavailable",
                    reason=str(exc),
                )
            )

        max_drawdown = float(np.min(drawdowns) * 100.0)
        current_drawdown = float(drawdowns[-1] * 100.0)

        first_date = str(df["date"].iloc[0])
        last_date = str(df["date"].iloc[-1])

        return RiskAnalysis(
            asset=clean_symbol,
            calculationDate=last_date,
            observationCount=int(len(df)),
            conventions=RiskConventions(
                confidenceLevels=[0.95, 0.99],
                samplePeriod=f"{first_date} to {last_date}",
                observationCount=int(len(returns)),
            ),
            realizedVol20d=realized_vol_20,
            realizedVol60d=realized_vol_60,
            realizedVol252d=realized_vol_252,
            ewmaVolAnnualized=ewma_vol,
            maxDrawdown=round(max_drawdown, 4),
            currentDrawdown=round(current_drawdown, 4),
            var95=self._to_loss_percent(var95_loss),
            var99=self._to_loss_percent(var99_loss),
            cvar95=self._to_loss_percent(cvar95_loss),
            cvar99=self._to_loss_percent(cvar99_loss),
            parametricNormal=parametric_normal,
            parametricStudentT=parametric_student_t,
            garch=garch_summary,
            backtest=backtest_summary,
            volatilitySeries=volatility_points,
            drawdownSeries=drawdown_points,
            rollingRiskSeries=rolling_risk_series,
            methods=methods,
            isSimulated=False,
            warnings=list(dict.fromkeys(
                warnings
                + [
                    "All metrics are computed from observed historical daily closes; "
                    "no forward-looking distribution is assumed.",
                    f"Historical 99% VaR is estimated from {tail99} tail observations; "
                    f"the 95% tail contains {tail95} observations.",
                    f"GARCH(1,1) and rolling VaR use the most recent "
                    f"{min(GARCH_MAX_OBSERVATIONS, len(returns))} and "
                    f"{min(ROLLING_RISK_MAX_OBSERVATIONS, len(returns))} returns "
                    "respectively; historical VaR/ES use the full sample.",
                ]
            )),
        )

    @staticmethod
    def _last_valid_percent(series: pd.Series) -> Optional[float]:
        cleaned = series.dropna()
        if cleaned.empty:
            return None
        return round(float(cleaned.iloc[-1]) * 100.0, 4)


# Global singleton instance.
risk_service = RiskService()
