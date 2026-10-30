"""
Report service.

Composes a report from the application's own services: portfolio analytics and
risk (Risk Engine), a real forecast (the model service, which may report that
TimesFM is unavailable), the descriptive HMM regime and genuine out-of-sample
model-comparison metrics.

Every section is produced by the same code path the interactive workspaces use,
so a report cannot disagree with the dashboard. A failing section is reported as
``available: false`` with its reason; the report still renders.
"""

import logging
import time
from datetime import datetime, timezone
from typing import List, Optional

from schemas.compare import MultiModelCompareRequest
from schemas.forecast import ForecastRequest
from schemas.reports import (
    ReportComparisonSection,
    ReportDocument,
    ReportForecastSection,
    ReportModelRow,
    ReportProvenance,
    ReportRegimeSection,
)
from services.market_data_service import market_data_service
from services.model_service import model_service
from services.portfolio_service import portfolio_service
from services.regime_service import regime_service
from services.market_data_service import AssetNotFoundError, InsufficientDataError

logger = logging.getLogger("quant_risk.services.reports")

DEFAULT_HORIZON_DAYS = 30
MAX_COMPARISON_MODELS = 4
# Model ids attempted in a report when the caller does not choose.
PREFERRED_COMPARISON_MODELS = (
    "timesfm-base",
    "timesfm-shrunk-0.2",
    "hist-mean-baseline",
    "zero-baseline",
)


class ReportService:
    def build(
        self,
        portfolio_id: int,
        horizon_days: int = DEFAULT_HORIZON_DAYS,
        forecast_model_id: Optional[str] = None,
        comparison_model_ids: Optional[List[str]] = None,
    ) -> ReportDocument:
        # Raises PortfolioNotFoundError / InsufficientDataError for the whole
        # report: without a valued portfolio there is nothing to report on.
        analytics = portfolio_service.analyze(portfolio_id)
        risk = None
        risk_reason = None
        try:
            risk = portfolio_service.analyze_risk(portfolio_id)
        except Exception as exc:  # noqa: BLE001 - risk is optional in the report
            logger.warning("Portfolio risk unavailable for report: %s", exc)
            risk_reason = str(exc)

        focus_asset = self._focus_asset(analytics)
        history_start, history_end = self._history_window(analytics)

        forecast = self._forecast_section(
            focus_asset, history_start, history_end, horizon_days, forecast_model_id
        )
        regime = self._regime_section(focus_asset)
        comparison = self._comparison_section(
            focus_asset, history_start, history_end, horizon_days, comparison_model_ids
        )

        coverage = market_data_service.get_data_coverage()
        warnings: List[str] = list(
            dict.fromkeys(
                list(analytics.warnings)
                + (list(risk.warnings) if risk else [])
                + list(forecast.warnings)
                + list(regime.warnings)
                + list(comparison.warnings)
            )
        )

        limitations = [
            "This report contains no investment recommendation and makes no claim of "
            "trading profitability; it summarises computed historical statistics and "
            "model outputs only.",
            "Forecasts are statistical projections from a zero-shot foundation model "
            "(or a labelled deterministic baseline), not price targets.",
            "HMM regimes are descriptive latent-state classifications produced with "
            "causal filtering; they are independent of the forecasting model and are "
            "not used to select it.",
            "VaR/ES are historical-sample loss thresholds for a 1-day horizon and do "
            "not bound future losses.",
        ]
        if coverage.isStale:
            limitations.append(
                f"Served market data ends {coverage.asOf} and is a historical snapshot, "
                "not live pricing."
            )
        if regime.trainingPeriod:
            limitations.append(
                f"The HMM artifacts were trained on {regime.trainingPeriod}; regime labels "
                "for the served window are out-of-sample."
            )

        return ReportDocument(
            reportId=f"report_{portfolio_id}_{int(time.time())}",
            generatedAt=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            title=f"Portfolio Report — {analytics.portfolio.name}",
            portfolio=analytics,
            risk=risk,
            riskUnavailableReason=risk_reason,
            forecast=forecast,
            regime=regime,
            comparison=comparison,
            provenance=ReportProvenance(
                dataSource=coverage.source,
                dataAsOf=coverage.asOf,
                isStale=coverage.isStale,
                databaseConfigured=coverage.databaseConfigured,
                observationCount=coverage.observationCount,
                assetCount=coverage.assetCount,
                marketDataWarnings=coverage.warnings,
            ),
            warnings=warnings,
            limitations=limitations,
        )

    # ------------------------------------------------------------------

    @staticmethod
    def _focus_asset(analytics) -> Optional[str]:
        """Largest holding: the asset a portfolio-level report focuses on."""
        if not analytics.holdings:
            return None
        return max(analytics.holdings, key=lambda holding: holding.marketValue).symbol

    @staticmethod
    def _history_window(analytics) -> tuple:
        import pandas as pd

        performance = analytics.performance
        # Two calendar years before the valuation date, clamped to the portfolio window.
        end = performance.valuationDate
        start = (pd.Timestamp(end) - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
        if start < performance.inceptionDate:
            start = performance.inceptionDate
        return start, end

    def _forecast_section(
        self,
        asset: Optional[str],
        start: str,
        end: str,
        horizon: int,
        model_id: Optional[str],
    ) -> ReportForecastSection:
        if not asset:
            return ReportForecastSection(
                available=False, reason="The portfolio has no holdings to forecast."
            )

        explicit_model = model_id is not None
        requested = model_id or self._preferred_model()
        if requested is None:
            return ReportForecastSection(
                available=False,
                asset=asset,
                reason="No forecasting method is registered in this backend.",
            )

        def run(requested_model: str):
            return model_service.run_forecast(
                ForecastRequest(
                    asset=asset,
                    historicalStart=start,
                    historicalEnd=end,
                    horizonDays=horizon,
                    modelId=requested_model,
                    includeConfidenceIntervals=True,
                    includeBacktestGroundTruth=False,
                    allowSimulatedFallback=False,
                )
            )

        fallback_reason = None
        try:
            result = run(requested)
        except Exception as exc:  # noqa: BLE001 - report must still render
            # The preferred neural model may be unavailable. A deterministic,
            # clearly labelled method keeps the report usable; the fallback and
            # its cause are part of the response, never silent. An explicitly
            # requested model is never substituted.
            if explicit_model:
                return ReportForecastSection(
                    available=False, asset=asset, modelId=requested, reason=str(exc)
                )
            alternative = next(
                (
                    candidate
                    for candidate in ("timesfm-shrunk-0.2", "hist-mean-baseline", "zero-baseline")
                    if candidate != requested and model_service.is_model_available(candidate)
                ),
                None,
            )
            if alternative is None:
                logger.info("Report forecast unavailable for %s: %s", asset, exc)
                return ReportForecastSection(
                    available=False,
                    asset=asset,
                    modelId=requested,
                    reason=str(exc),
                )
            fallback_reason = (
                f"{requested} could not run ({exc}); the labelled deterministic "
                f"method {alternative} was used instead."
            )
            logger.info(fallback_reason)
            result = run(alternative)

        return ReportForecastSection(
            available=True,
            asset=result.asset,
            modelId=result.modelId,
            modelName=result.modelName,
            methodKind=result.methodKind,
            horizonDays=result.horizonDays,
            lastObservedValue=result.lastObservedValue,
            forecastEndpoint=result.forecastEndpoint,
            percentChange=result.percentChange,
            historicalStart=result.historicalStart,
            historicalEnd=result.historicalEnd,
            runTimestamp=result.runTimestamp,
            isSimulated=result.isSimulated,
            fallbackReason=fallback_reason,
            warnings=list(result.warnings or []),
        )

    @staticmethod
    def _preferred_model() -> Optional[str]:
        """Real TimesFM inference first; the caller falls back explicitly."""
        capabilities = model_service.get_capabilities()
        if any(model.id == "timesfm-base" for model in capabilities):
            return "timesfm-base"
        for model in capabilities:
            if model.status != "not_available":
                return model.id
        return None

    def _regime_section(self, asset: Optional[str]) -> ReportRegimeSection:
        if not asset:
            return ReportRegimeSection(
                available=False, reason="The portfolio has no holdings to classify."
            )
        try:
            analysis = regime_service.analyze_regime(asset)
        except Exception as exc:  # noqa: BLE001
            logger.info("Report regime unavailable for %s: %s", asset, exc)
            return ReportRegimeSection(available=False, asset=asset, reason=str(exc))

        return ReportRegimeSection(
            available=True,
            asset=analysis.asset,
            currentRegime=analysis.currentRegime,
            currentStateLabel=analysis.currentStateLabel,
            confidence=analysis.confidence,
            probabilities={
                "bull": analysis.probabilities.bull,
                "bear": analysis.probabilities.bear,
                "crisis": analysis.probabilities.crisis,
            },
            durationDays=analysis.durationDays,
            modelVersion=analysis.modelVersion,
            trainingPeriod=analysis.trainingPeriod,
            dataTimestamp=analysis.dataTimestamp,
            warnings=list(analysis.warnings or []),
        )

    def _comparison_section(
        self,
        asset: Optional[str],
        start: str,
        end: str,
        horizon: int,
        requested_ids: Optional[List[str]],
    ) -> ReportComparisonSection:
        if not asset:
            return ReportComparisonSection(
                available=False, reason="The portfolio has no holdings to compare models on."
            )

        registered = {model.id for model in model_service.get_capabilities()}
        if requested_ids:
            model_ids = list(dict.fromkeys(requested_ids))[:MAX_COMPARISON_MODELS]
        else:
            # Include the neural model even when it is unavailable so the report
            # states its real status instead of omitting it.
            model_ids = [mid for mid in PREFERRED_COMPARISON_MODELS if mid in registered]
            if not model_ids:
                model_ids = sorted(registered)[:MAX_COMPARISON_MODELS]

        if not model_ids:
            return ReportComparisonSection(
                available=False,
                asset=asset,
                reason="No forecasting methods are registered in this backend.",
            )

        try:
            result = model_service.compare_models(
                MultiModelCompareRequest(
                    asset=asset,
                    historicalStart=start,
                    historicalEnd=end,
                    horizonDays=horizon,
                    modelIds=model_ids,
                    evaluationMode="tail_holdout",
                    allowSimulatedFallback=False,
                )
            )
        except (AssetNotFoundError, InsufficientDataError) as exc:
            return ReportComparisonSection(available=False, asset=asset, reason=str(exc))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Report comparison failed for %s: %s", asset, exc)
            return ReportComparisonSection(available=False, asset=asset, reason=str(exc))

        rows = [
            ReportModelRow(
                modelId=model.modelId,
                modelName=model.modelName,
                status=model.status,
                metrics=model.metrics,
                unavailableReason=model.metricsUnavailableReason or model.errorMessage,
            )
            for model in result.models
        ]

        return ReportComparisonSection(
            available=any(row.status == "completed" for row in rows),
            asset=asset,
            evaluationMode=result.evaluationMode,
            evaluationOriginDate=result.evaluationOriginDate,
            horizonDays=result.horizonDays,
            models=rows,
            warnings=list(result.warnings or []),
        )


report_service = ReportService()
