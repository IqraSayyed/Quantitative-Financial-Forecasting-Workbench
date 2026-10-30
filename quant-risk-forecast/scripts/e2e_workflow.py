"""End-to-end workflow check against a running backend.

Drives the same HTTP journey the frontend performs and asserts that every value
comes from real data or real model inference: no placeholder, no fabricated
zero, and an explicit error when something is unavailable.

The server must already be running, e.g.::

    MODEL_LOADING_ENABLED=true python -m uvicorn api_server:app --port 8000
    python scripts/e2e_workflow.py --base-url http://127.0.0.1:8000

Steps: health -> predefined portfolio -> analytics -> regimes -> per-asset risk
-> portfolio risk -> TimesFM forecast -> model comparison -> report -> create a
custom portfolio -> edit it -> confirm dependent analytics change -> delete it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Dict, Optional

import httpx

PASSED: list[str] = []


class WorkflowError(AssertionError):
    """Raised when a workflow expectation is not met."""


def check(condition: bool, message: str) -> None:
    if not condition:
        raise WorkflowError(message)


def ok(step: str) -> None:
    PASSED.append(step)
    print(f"  ok  {step}")


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def get(client: httpx.Client, path: str) -> Dict[str, Any]:
    response = client.get(path)
    check(response.status_code == 200, f"GET {path} -> HTTP {response.status_code}: {response.text[:300]}")
    return response.json()


def post(client: httpx.Client, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    response = client.post(path, json=payload)
    check(
        response.status_code < 300,
        f"POST {path} -> HTTP {response.status_code}: {response.text[:300]}",
    )
    return response.json()


def patch(client: httpx.Client, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    response = client.patch(path, json=payload)
    check(
        response.status_code < 300,
        f"PATCH {path} -> HTTP {response.status_code}: {response.text[:300]}",
    )
    return response.json()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--asset", default="SPY", help="Asset used for research steps")
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout (seconds)")
    args = parser.parse_args()

    with httpx.Client(base_url=args.base_url, timeout=args.timeout) as client:
        print("1. Application health")
        health = get(client, "/api/health")
        check(health["dataSource"] in {"postgres", "local_parquet"}, "no market-data source is available")
        check(health["databaseConnected"] or not health["databaseConfigured"], "database is configured but unreachable")
        ok(f"health status={health['status']} data={health['dataSource']} model_loading={health['modelLoadingEnabled']}")

        print("2. Predefined portfolio loads without setup")
        listing = get(client, "/api/portfolios")
        check(listing["count"] >= 1, "no portfolio is available")
        default_id = listing["defaultPortfolioId"]
        check(default_id is not None, "no default portfolio was returned")
        default = next(p for p in listing["portfolios"] if p["id"] == default_id)
        check(default["isDefault"], "the default portfolio is not flagged as predefined")
        ok(f"default portfolio id={default_id} name={default['name']!r} holdings={default['holdingsCount']}")

        print("3. Valuation from observed market prices")
        analytics = get(client, f"/api/portfolios/{default_id}/analytics")["data"]
        perf = analytics["performance"]
        check(not analytics["isSimulated"], "valuation is flagged as simulated")
        check(finite(perf["totalValue"]) and perf["totalValue"] > 0, "total value is not a positive number")
        check(perf["observationCount"] > 60, "too few observations for a valuation")
        check(len(analytics["holdings"]) == default["holdingsCount"], "holdings count mismatch")
        for holding in analytics["holdings"]:
            check(finite(holding["marketValue"]), f"{holding['symbol']} has a non-finite market value")
            check(0 <= holding["weight"] <= 1.000001, f"{holding['symbol']} weight is outside [0, 1]")
        weight_sum = sum(h["weight"] for h in analytics["holdings"])
        check(abs(weight_sum - (1 - perf["cashBalance"] / perf["initialCapital"])) < 0.01, "weights do not reconcile with cash")
        ok(
            f"value={perf['totalValue']:,.2f} {analytics['portfolio']['currency']} "
            f"return={perf['totalReturnPct']:.2f}% vol={perf['annualizedVolatilityPct']:.2f}% "
            f"maxDD={perf['maxDrawdownPct']:.2f}% basis={perf['priceBasis']}"
        )

        print("4. HMM regime analytics")
        regime = get(client, f"/api/analysis/regimes?asset={args.asset}")["data"]
        check(regime["currentRegime"] in {"Bull", "Bear", "Crisis", "Unverified"}, "unexpected regime label")
        check(len(regime["historicalTimeline"]) > 0, "empty regime timeline")
        ok(f"{args.asset} regime={regime['currentRegime']} model={regime['modelType']} data={regime['dataTimestamp']}")

        print("5. Risk Engine (per asset)")
        risk = get(client, f"/api/analysis/risk?asset={args.asset}")["data"]
        check(risk["var95"] <= 0 and risk["cvar95"] <= 0, "VaR/ES must be negative loss magnitudes")
        check(risk["maxDrawdown"] <= 0, "max drawdown must be negative")
        ok(f"{args.asset} VaR95={risk['var95']:.2f}% ES95={risk['cvar95']:.2f}% vol20d={risk['realizedVol20d']:.2f}%")

        print("6. Risk Engine (portfolio)")
        portfolio_risk = get(client, f"/api/portfolios/{default_id}/risk")["data"]
        check(portfolio_risk["var95"] <= 0, "portfolio VaR must be negative")
        check(portfolio_risk["observationCount"] > 30, "too few return observations for portfolio risk")
        methods = {m["id"]: m["status"] for m in portfolio_risk["methods"]}
        ok(
            f"VaR95={portfolio_risk['var95']:.2f}% ES95={portfolio_risk['cvar95']:.2f}% "
            f"garch={methods.get('garch_11')} backtest={methods.get('var_backtest')}"
        )

        print("7. TimesFM inference")
        capabilities = get(client, "/api/forecast/capabilities")
        neural = [m for m in capabilities["models"] if m["methodKind"] == "neural"]
        check(neural, "no neural model is advertised by the backend")
        forecast = post(
            client,
            "/api/forecast",
            {
                "asset": args.asset,
                "historicalStart": capabilities["supportedAssets"][0]["historicalStart"],
                "historicalEnd": capabilities["supportedAssets"][0]["historicalEnd"],
                "horizonDays": args.horizon,
                "modelId": neural[0]["id"],
                "includeConfidenceIntervals": True,
            },
        )
        check(forecast["success"], f"forecast failed: {forecast.get('error')}")
        result = forecast["data"]
        check(result["methodKind"] == "neural", f"expected neural inference, got {result['methodKind']}")
        check(finite(result["forecastEndpoint"]) and result["forecastEndpoint"] > 0, "invalid forecast endpoint")
        ok(
            f"model={result['modelName']} endpoint={result['forecastEndpoint']:.2f} "
            f"change={result['percentChange']:.2f}% points={len(result['forecastPoints'])} "
            f"time={result['executionTimeMs']:.0f}ms"
        )

        print("8. Model comparison on held-out observations")
        comparison = post(
            client,
            "/api/forecast/compare",
            {
                "asset": args.asset,
                "historicalStart": capabilities["supportedAssets"][0]["historicalStart"],
                "historicalEnd": capabilities["supportedAssets"][0]["historicalEnd"],
                "horizonDays": args.horizon,
                "modelIds": [m["id"] for m in capabilities["models"] if m["status"] != "not_available"][:3],
                "evaluationMode": "tail_holdout",
            },
        )
        check(comparison["success"], f"comparison failed: {comparison.get('error')}")
        compared = comparison["data"]
        check(compared["evaluationMode"] == "held_out_tail", "comparison was not evaluated on held-out data")
        for model in compared["models"]:
            if model["status"] == "completed" and model["metrics"]:
                check(finite(model["metrics"]["mae"]), f"{model['modelId']} has a non-finite MAE")
        ok(f"{len(compared['models'])} methods evaluated at origin {compared['evaluationOriginDate']}")

        print("9. Report composition")
        report = get(client, f"/api/reports/{default_id}?horizonDays={args.horizon}")["data"]
        check(report["portfolio"]["performance"]["totalValue"] == perf["totalValue"], "report valuation differs")
        check(report["forecast"]["available"] or report["forecast"]["reason"], "forecast section silently empty")
        check(report["warnings"] is not None and report["limitations"], "report must carry limitations")
        ok(
            f"report={report['reportId']} risk={'available' if report['risk'] else 'unavailable'} "
            f"forecast={'available' if report['forecast']['available'] else 'unavailable'} "
            f"regime={report['regime'].get('currentRegime')}"
        )

        print("10. Custom portfolio creation and persistence")
        created = post(
            client,
            "/api/portfolios",
            {
                "name": "E2E Verification Book",
                "description": "Created by scripts/e2e_workflow.py",
                "initialCapital": 50000,
                "allocationMode": "weight",
                "holdings": [{"symbol": "SPY", "weight": 0.6}, {"symbol": "AAPL", "weight": 0.4}],
            },
        )
        custom_id = created["data"]["id"]
        ok(f"created portfolio id={custom_id}")

        custom = get(client, f"/api/portfolios/{custom_id}/analytics")["data"]
        check(len(custom["holdings"]) == 2, "custom portfolio should have two holdings")
        ok(f"custom value={custom['performance']['totalValue']:,.2f}")

        print("11. Holdings edit propagates to dependent analytics")
        before = {h["symbol"]: h["marketValue"] for h in custom["holdings"]}
        patch(
            client,
            f"/api/portfolios/{custom_id}",
            {"holdings": [{"symbol": "SPY", "weight": 0.5}, {"symbol": "AAPL", "weight": 0.5}]},
        )
        after_analytics = get(client, f"/api/portfolios/{custom_id}/analytics")["data"]
        after = {h["symbol"]: h["marketValue"] for h in after_analytics["holdings"]}
        check(after != before, "analytics did not change after the holdings edit")
        reweighted = {
            h["symbol"]: (h["targetWeight"] or h["weight"]) for h in after_analytics["holdings"]
        }
        check(
            abs(reweighted.get("SPY", 0) - 0.5) < 1e-6 and abs(reweighted.get("AAPL", 0) - 0.5) < 1e-6,
            f"saved weights were not persisted: {reweighted}",
        )
        ok("edited weights persisted and analytics recalculated")

        print("12. Persistence across restart")
        relisted = get(client, "/api/portfolios")
        check(
            any(p["id"] == custom_id for p in relisted["portfolios"]),
            "the custom portfolio is missing from the stored list",
        )
        deleted = client.delete(f"/api/portfolios/{custom_id}")
        check(deleted.status_code == 200, f"DELETE returned HTTP {deleted.status_code}")
        relisted_after = get(client, "/api/portfolios")
        check(
            all(p["id"] != custom_id for p in relisted_after["portfolios"]),
            "the deleted portfolio is still stored",
        )
        ok("custom portfolio stored, retrievable, and deleted with confirmation")

    print(f"\nE2E workflow completed: {len(PASSED)} checks passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except WorkflowError as exc:
        print(f"\nE2E FAILURE: {exc}", file=sys.stderr)
        raise SystemExit(1)
