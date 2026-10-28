"""
Quant Risk Forecast — Risk Engine: End-to-End Reproducible Example.

DISCLAIMER:
All data generated and processed within this script is purely SYNTHETIC for demonstration,
unit validation, and interface testing. These results DO NOT represent real-market
performance or actual trading risk.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

# Add repository root to path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from risk_engine import (
    compute_simple_returns,
    compute_log_returns,
    compute_portfolio_return,
    compute_portfolio_loss,
    to_percent,
    compute_rolling_volatility,
    compute_ewma_volatility,
    GARCH11Model,
    compute_historical_var,
    compute_historical_es,
    compute_parametric_normal_var_es,
    compute_parametric_student_t_var_es,
    PortfolioRiskCalculator,
    RiskForecastInput,
    FilteredHistoricalSimulator,
    VaRBacktester,
    RiskEngineResult,
)


def run_example() -> RiskEngineResult:
    print("=" * 80)
    print("      QUANT RISK FORECAST — RISK ENGINE REPRODUCIBLE DEMO (SYNTHETIC)    ")
    print("=" * 80)
    print("DISCLAIMER: This script uses SYNTHETIC data for pipeline verification.")
    print("It does NOT represent real-world financial market performance.\n")

    # ------------------------------------------------------------------
    # Step 1: Synthetic Multi-Asset Return & Portfolio Generation
    # ------------------------------------------------------------------
    print("--- [Module 1] Return & Portfolio Calculations ---")
    np.random.seed(42)
    T = 500  # ~2 trading years
    dates = pd.date_range("2024-01-02", periods=T, freq="B")

    # Simulate 3 synthetic equities with realistic correlation and volatility
    cov_matrix = np.array([
        [0.000400, 0.000220, 0.000180],
        [0.000220, 0.000350, 0.000160],
        [0.000180, 0.000160, 0.000300],
    ])
    mean_vec = np.array([0.0004, 0.0003, 0.0002])  # slight positive daily drift
    synth_returns = np.random.multivariate_normal(mean_vec, cov_matrix, size=T)

    df_asset_returns = pd.DataFrame(
        synth_returns,
        index=dates,
        columns=["SYNTH_AAPL", "SYNTH_MSFT", "SYNTH_GOOG"],
    )

    weights = {"SYNTH_AAPL": 0.40, "SYNTH_MSFT": 0.35, "SYNTH_GOOG": 0.25}
    port_returns = compute_portfolio_return(df_asset_returns, weights=weights)
    port_losses = compute_portfolio_loss(port_returns)

    print(f"Generated {T} synthetic trading days across 3 assets.")
    print(f"Portfolio Weights: {weights}")
    print(f"Portfolio Mean Daily Return: {to_percent(float(port_returns.mean()))}")
    print(f"Portfolio Daily Loss (Max observed): {to_percent(float(port_losses.max()))}\n")

    # ------------------------------------------------------------------
    # Step 2: Volatility Estimation (Rolling, EWMA, GARCH)
    # ------------------------------------------------------------------
    print("--- [Module 2] Volatility Estimation ---")
    # Rolling 20-day historical volatility (annualized)
    rolling_vol = compute_rolling_volatility(port_returns, window=20, annualize=True)

    # EWMA RiskMetrics volatility (lambda = 0.94)
    ewma_vol = compute_ewma_volatility(port_returns, decay_factor=0.94, annualize=True)

    # GARCH(1,1) model estimation
    garch_model = GARCH11Model()
    garch_fit = garch_model.fit(port_returns)
    garch_forecast_var = garch_model.forecast_variance(horizon=20)
    garch_forecast_vol_ann = np.sqrt(garch_forecast_var) * np.sqrt(252.0)

    print(f"Latest 20-Day Rolling Volatility: {to_percent(float(rolling_vol.iloc[-1]))}")
    print(f"Latest EWMA (lambda=0.94) Volatility: {to_percent(float(ewma_vol.iloc[-1]))}")
    print(f"GARCH(1,1) Estimated Parameters: omega={garch_fit.omega:.2e}, "
          f"alpha={garch_fit.alpha:.4f}, beta={garch_fit.beta:.4f}, "
          f"persistence={garch_fit.persistence:.4f}")
    print(f"GARCH(1,1) Long-Run Unconditional Volatility: {to_percent(garch_fit.unconditional_volatility)}")
    print(f"GARCH(1,1) 20-Day Ahead Volatility Forecast: {to_percent(float(garch_forecast_vol_ann[-1]))}\n")

    # ------------------------------------------------------------------
    # Step 3: Value-at-Risk & Expected Shortfall
    # ------------------------------------------------------------------
    print("--- [Module 3] VaR & Expected Shortfall (Historical & Parametric) ---")
    port_calc = PortfolioRiskCalculator(confidence_levels=[0.95, 0.99])
    risk_summary = port_calc.calculate_portfolio_risk(df_asset_returns, weights=weights)

    var_95 = risk_summary["portfolio_metrics"][0.95].var
    es_95 = risk_summary["portfolio_metrics"][0.95].es
    var_99 = risk_summary["portfolio_metrics"][0.99].var
    es_99 = risk_summary["portfolio_metrics"][0.99].es

    # Parametric comparisons
    norm_var_95, norm_es_95 = compute_parametric_normal_var_es(port_returns, confidence_level=0.95)
    t_var_95, t_es_95 = compute_parametric_student_t_var_es(port_returns, confidence_level=0.95)

    print(f"Historical 95% VaR: {to_percent(var_95)}  |  95% ES: {to_percent(es_95)}")
    print(f"Historical 99% VaR: {to_percent(var_99)}  |  99% ES: {to_percent(es_99)}")
    print(f"Parametric Normal 95% VaR: {to_percent(norm_var_95)}  |  Parametric Student-t 95% VaR: {to_percent(t_var_95)}")

    div_benefit_95 = risk_summary["diversification_benefits"][0.95]
    print(f"95% Diversification Benefit: {to_percent(div_benefit_95['diversification_benefit_absolute'])} "
          f"({div_benefit_95['diversification_benefit_percent']:.1%} reduction vs standalone sum)\n")

    # ------------------------------------------------------------------
    # Step 4: Forecast Interface & Filtered Historical Simulation (FHS)
    # ------------------------------------------------------------------
    print("--- [Module 4] Forecast Interface & Filtered Historical Simulation ---")
    # Simulate a 20-step TimesFM mean forecast (e.g. slight positive momentum)
    simulated_mean_drift = np.full(20, 0.0005)
    # Simulate an out-of-sample residual pool (100 days)
    simulated_oos_residuals = np.random.normal(0, 0.012, size=100)

    f_input = RiskForecastInput(
        historical_returns=port_returns,
        forecast_mean=simulated_mean_drift,
        residuals=simulated_oos_residuals,
        residual_type="out_of_sample",
        volatility_forecast=np.sqrt(garch_forecast_var),
        weights=weights,
        horizon=20,
        provenance={"model": "TimesFM-2.5-Decoupled-Interface", "test_run": True},
    )

    fhs_engine = FilteredHistoricalSimulator(num_simulations=2000, random_seed=42)
    fhs_result = fhs_engine.simulate(f_input, confidence_levels=[0.95, 0.99])

    fhs_var_95 = fhs_result.metrics[0.95].var
    fhs_es_95 = fhs_result.metrics[0.95].es
    print(f"FHS 20-Day Cumulative 95% VaR: {to_percent(fhs_var_95)}")
    print(f"FHS 20-Day Cumulative 95% ES:  {to_percent(fhs_es_95)}")
    print(f"Calibration Status: is_calibrated = {fhs_result.is_calibrated}")
    print(f"FHS Disclaimer: \"{fhs_result.disclaimer}\"\n")

    # ------------------------------------------------------------------
    # Step 5: Risk Backtesting (Kupiec & Christoffersen Tests)
    # ------------------------------------------------------------------
    print("--- [Module 5] VaR Backtesting & Coverage Evaluation ---")
    # Backtest 95% VaR over the last 250 days using rolling 250-day window
    rolling_risk = port_calc.compute_rolling_risk(port_losses, window=250)
    test_slice_losses = port_losses.iloc[250:]
    test_slice_var_95 = rolling_risk["var_95"].iloc[250:]

    backtester = VaRBacktester(significance_level=0.05)
    bt_result = backtester.evaluate(
        realized_losses=test_slice_losses,
        var_forecasts=test_slice_var_95,
        confidence_level=0.95,
    )

    print(f"Evaluated Observations: {bt_result.total_observations}")
    print(f"Observed Exceptions: {bt_result.observed_exceptions} "
          f"(Rate: {to_percent(bt_result.observed_rate)}, Expected: {to_percent(bt_result.expected_rate)})")
    print(f"Kupiec POF Test: Stat = {bt_result.kupiec_pof_stat:.4f}, p-value = {bt_result.kupiec_pof_pvalue:.4f} "
          f"-> {'REJECT H0' if bt_result.kupiec_pof_reject_null else 'ACCEPT H0 (Correct Coverage)'}")
    print(f"Christoffersen Independence Test: Stat = {bt_result.christoffersen_ind_stat:.4f}, p-value = {bt_result.christoffersen_ind_pvalue:.4f} "
          f"-> {'REJECT H0 (Clustering)' if bt_result.christoffersen_ind_reject_null else 'ACCEPT H0 (Independent)'}")
    print(f"Basel Traffic Light Zone: {bt_result.basel_zone}\n")

    # ------------------------------------------------------------------
    # Step 6: Machine-Readable Output Generation
    # ------------------------------------------------------------------
    print("--- [Module 6] Machine-Readable Output Export ---")
    final_result = RiskEngineResult(
        method="integrated_risk_pipeline",
        confidence_levels=[0.95, 0.99],
        metrics={
            "historical_var_95": var_95,
            "historical_es_95": es_95,
            "historical_var_99": var_99,
            "historical_es_99": es_99,
            "garch_unconditional_vol": garch_fit.unconditional_volatility,
            "fhs_20d_var_95": fhs_var_95,
            "fhs_20d_es_95": fhs_es_95,
            "backtest_observed_rate": bt_result.observed_rate,
            "backtest_kupiec_pvalue": bt_result.kupiec_pof_pvalue,
            "backtest_basel_zone": bt_result.basel_zone,
        },
        provenance={
            "assets": list(df_asset_returns.columns),
            "weights": weights,
            "sample_size": T,
            "horizon": 20,
            "model_interface": "TimesFM-Decoupled",
        },
        data_type="synthetic",
        warnings=bt_result.warnings + fhs_result.warnings,
    )

    import tempfile
    output_dir = os.path.dirname(__file__)
    candidate_path = os.path.join(output_dir, "example_output.json")
    saved_path = candidate_path

    try:
        with open(candidate_path, "w") as f:
            f.write(final_result.to_json(indent=2))
    except (PermissionError, OSError):
        saved_path = os.path.join(tempfile.gettempdir(), "risk_engine_example_output.json")
        with open(saved_path, "w") as f:
            f.write(final_result.to_json(indent=2))

    print(f"Exported machine-readable result to: {saved_path}")
    print(f"Calculation Timestamp (UTC): {final_result.calculation_timestamp}")
    print(f"Engine Version: {final_result.engine_version}")
    print("=" * 80)
    print("DEMONSTRATION COMPLETED SUCCESSFULLY.")
    print("=" * 80)

    return final_result


if __name__ == "__main__":
    run_example()
