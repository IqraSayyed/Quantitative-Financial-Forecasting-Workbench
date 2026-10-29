"""
Quant Risk Forecast — Risk Engine (Module 7).

A decoupled, mathematically rigorous quantitative risk management and backtesting engine.

Modules:
- returns: Simple and log return calculations, geometric compounding, portfolio aggregation,
           missing data policies, and loss convention (L = -R).
- volatility: Rolling historical volatility, EWMA (RiskMetrics), and GARCH(1,1) estimation
              with strict look-ahead bias prevention.
- var_calculator: Historical Simulation, Parametric Normal, and Student-t VaR and Expected Shortfall
                  at 95% and 99% confidence levels, plus portfolio diversification benefit.
- forecast_interface: Decoupled interface for TimesFM conditional drift, volatility scaling,
                      and Filtered Historical Simulation (FHS) using out-of-sample residuals.
- backtest: VaR exception backtesting, Kupiec POF unconditional coverage, Christoffersen
            independence and conditional coverage tests, Basel traffic light zones,
            and overlapping horizon diagnostics.
- result: Standard machine-readable, timestamped result schema with provenance tracking.
"""

from risk_engine.returns import (
    compute_simple_returns,
    compute_log_returns,
    simple_to_log_returns,
    log_to_simple_returns,
    compound_simple_returns,
    compound_log_returns,
    align_asset_returns,
    normalize_weights,
    compute_portfolio_return,
    compute_portfolio_loss,
    to_percent,
)

from risk_engine.volatility import (
    compute_rolling_volatility,
    compute_ewma_volatility,
    GARCH11Model,
    GARCH11FitResult,
)

from risk_engine.var_calculator import (
    RiskMetricResult,
    AssetRiskReport,
    compute_historical_var,
    compute_historical_es,
    compute_parametric_normal_var_es,
    compute_parametric_student_t_var_es,
    compute_asset_risk_summary,
    PortfolioRiskCalculator,
)

from risk_engine.forecast_interface import (
    RiskForecastInput,
    FHSResult,
    FilteredHistoricalSimulator,
)

from risk_engine.backtest import (
    VaRBacktestResult,
    VaRBacktester,
    TrafficLightZone,
    BaselTrafficLightResult,
    evaluate_basel_traffic_light,
    run_kupiec_pof_test,
)

from risk_engine.result import (
    RiskEngineResult,
    ENGINE_VERSION,
)

__version__ = ENGINE_VERSION

__all__ = [
    # Module 1
    "compute_simple_returns",
    "compute_log_returns",
    "simple_to_log_returns",
    "log_to_simple_returns",
    "compound_simple_returns",
    "compound_log_returns",
    "align_asset_returns",
    "normalize_weights",
    "compute_portfolio_return",
    "compute_portfolio_loss",
    "to_percent",
    # Module 2
    "compute_rolling_volatility",
    "compute_ewma_volatility",
    "GARCH11Model",
    "GARCH11FitResult",
    # Module 3
    "RiskMetricResult",
    "AssetRiskReport",
    "compute_historical_var",
    "compute_historical_es",
    "compute_parametric_normal_var_es",
    "compute_parametric_student_t_var_es",
    "compute_asset_risk_summary",
    "PortfolioRiskCalculator",
    # Module 4
    "RiskForecastInput",
    "FHSResult",
    "FilteredHistoricalSimulator",
    # Module 5
    "VaRBacktestResult",
    "VaRBacktester",
    "TrafficLightZone",
    "BaselTrafficLightResult",
    "evaluate_basel_traffic_light",
    "run_kupiec_pof_test",
    # Module 6
    "RiskEngineResult",
    "ENGINE_VERSION",
]
