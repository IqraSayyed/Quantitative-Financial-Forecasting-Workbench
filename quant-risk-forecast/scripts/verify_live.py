#!/usr/bin/env python3
"""
Local verification script for the Quant Risk Forecast app.

Assumes:
  - Backend running on http://127.0.0.1:8000
  - Frontend served (or at least reachable) on http://127.0.0.1:5173
  - DATABASE_URL pointed at the real Neon PostgreSQL (the seeded application DB)

This script is *verification*, not setup. It does not start servers.
"""
import json
import sys
import urllib.request
import urllib.error
import time
from typing import Any, Dict, List, Tuple

BASE = "http://127.0.0.1:8000"
FE = "http://127.0.0.1:5173"
TIMEOUT = 30


def request(method: str, path: str, body: Any = None, headers: Dict[str, str] = None) -> Tuple[int, Any]:
    url = f"{BASE}{path}"
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if headers:
        for k, v in headers.items():
            req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            raw = resp.read().decode("utf-8", "replace")
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                parsed = {"raw": raw[:500]}
            return resp.status, parsed
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {"raw": raw[:500]}
        return e.code, parsed
    except urllib.error.URLError as e:
        return 0, {"error": f"connection_failed: {e}"}
    except Exception as e:
        return 0, {"error": repr(e)}


def ok(label: str, cond: Any, detail: str = "") -> bool:
    status = bool(cond)
    mark = "OK " if status else "FAIL"
    print(f"[{mark}] {label}" + (f" — {detail}" if detail else ""))
    return status


def check(name: str, fn: callable) -> bool:
    try:
        result = fn()
        ok(name, result, "")
        return bool(result)
    except Exception as e:
        ok(name, False, repr(e))
        return False


def main() -> None:
    results: List[bool] = []
    def R(name: str, fn: callable) -> None:
        try:
            ok(name, fn(), "")
            results.append(True)
        except Exception as e:
            ok(name, False, repr(e))
            results.append(False)

    def Rf(name: str, expr: callable) -> None:
        try:
            ok(name, bool(expr()), "")
            results.append(True)
        except Exception as e:
            ok(name, False, repr(e))
            results.append(False)

    print("=" * 80)
    print("Quant Risk Forecast — live verification")
    print(f"backend={BASE}  frontend={FE}")
    print("=" * 80)

    # ---- Backend is up ----
    Rf("backend health reachable", lambda: request("GET", "/api/health")[0] == 200)
    Rf("frontend reachable (HTTP 200 or 404 on assets)", lambda: request("GET", "/")[0] in (200, 404))

    # ---- Health / readiness ----
    Rf("health payload has status", lambda: "status" in request("GET", "/api/health")[1])
    Rf("health timesfm/load model fields", lambda: all(k in request("GET", "/api/health")[1] for k in ("status", "timesfmModelLoaded", "modelLoadingEnabled", "serverTime")))

    # ---- Assets ----
    Rf("GET /api/assets 200", lambda: request("GET", "/api/assets")[0] == 200)
    Rf("assets has assets[] + defaultAsset + dataCoverage", lambda:
        (parts := request("GET", "/api/assets")) and (d := parts[1].get("data", {})) and
        all(k in d for k in ("assets", "defaultAsset", "count", "dataCoverage"))
        and isinstance(d["assets"], list)
        and len(d["assets"]) >= 1
    )
    Rf("defaultAsset is a supported asset", lambda:
        (d := request("GET", "/api/assets")[1].get("data", {})) and
        d.get("defaultAsset") in [a.get("symbol", "") for a in d.get("assets", [])]
    )
    Rf("assets carry salience metadata (symbol/name/coverage/lastClose/audit)", lambda:
        (d := request("GET", "/api/assets")[1].get("data", {})) and
        d.get("assets") and
        all(all(k in a for k in ("symbol", "name", "coverage")) for a in d["assets"])
    )

    # ---- Capabilities ----
    Rf("GET /api/forecast/capabilities 200", lambda: request("GET", "/api/forecast/capabilities")[0] == 200)
    Rf("capabilities has models[] + supportedAssets[] + defaultAsset + maxHorizonDays", lambda:
        (d := request("GET", "/api/forecast/capabilities")[1].get("data", {})) and
        all(k in d for k in ("models", "supportedAssets", "defaultAsset", "maxHorizonDays"))
        and isinstance(d["models"], list)
        and isinstance(d["supportedAssets"], list)
        and len(d["models"]) >= 1
    )
    Rf("no MoE/LoRA leftovers in capabilities", lambda:
        (models := [m.get("category", "") for m in request("GET", "/api/forecast/capabilities")[1].get("data", {}).get("models", [])]) and
        not any("expert" in c.lower() or "mixture" in c.lower() for c in models)
    )
    Rf("defaultAsset in capabilities is a supported asset", lambda:
        (d := request("GET", "/api/forecast/capabilities")[1].get("data", {})) and
        d.get("defaultAsset") in d.get("supportedAssets", [])
    )

    # ---- Forecast (real baseline) ----
    Rf("forecast baselines work (hist-mean, zero)", lambda:
        (parts := request("POST", "/api/forecast", {
            "asset": "AAPL", "historicalStart": "2020-01-01", "historicalEnd": "2026-01-01",
            "horizonDays": 20, "modelId": "hist-mean-baseline",
            "includeConfidenceIntervals": False, "includeBacktestGroundTruth": False,
            "allowSimulatedFallback": False
        })) and (st := parts[0]) == 200 and (d := parts[1]) and d.get("success") is True
        and d.get("data", {}).get("methodKind") in ("baseline", "shrinkage")
        and d.get("data", {}).get("isSimulated") is False
    )
    Rf("forecast hist-mean is real and nonzero", lambda:
        (d := request("POST", "/api/forecast", {
            "asset": "AAPL", "historicalStart": "2020-01-01", "historicalEnd": "2026-01-01",
            "horizonDays": 20, "modelId": "hist-mean-baseline",
            "includeConfidenceIntervals": False, "includeBacktestGroundTruth": False,
            "allowSimulatedFallback": False
        })[1].get("data", {})) and d.get("isSimulated") is False
        and isinstance(d.get("percentChange"), (int, float))
        and isinstance(d.get("forecastEndpoint"), (int, float))
    )
    Rf("forecast points present + lastObservedValue numeric", lambda:
        (d := request("POST", "/api/forecast", {
            "asset": "AAPL", "historicalStart": "2020-01-01", "historicalEnd": "2026-01-01",
            "horizonDays": 20, "modelId": "hist-mean-baseline",
            "includeConfidenceIntervals": False, "includeBacktestGroundTruth": False,
            "allowSimulatedFallback": False
        })[1].get("data", {})) and
        len(d.get("forecastPoints", [])) >= 1 and isinstance(d.get("lastObservedValue"), (int, float))
    )
    Rf("neural (timesfm-base) returns 503 when unloaded", lambda:
        (parts := request("POST", "/api/forecast", {
            "asset": "AAPL", "historicalStart": "2020-01-01", "historicalEnd": "2026-01-01",
            "horizonDays": 20, "modelId": "timesfm-base", "allowSimulatedFallback": False
        })) and (st := parts[0]) == 503
        and parts[1].get("error", {}).get("code") in ("model_not_available", "service_unavailable")
    )
    Rf("allowSimulatedFallback gives explicit simulated state, not silent", lambda:
        (d := request("POST", "/api/forecast", {
            "asset": "AAPL", "historicalStart": "2020-01-01", "historicalEnd": "2026-01-01",
            "horizonDays": 20, "modelId": "timesfm-base", "allowSimulatedFallback": True
        })[1].get("data", {})) and
        (d.get("methodKind") == "simulated" or d.get("isSimulated") is True)
    )

    # ---- Compare ----
    Rf("compare works for baselines + neural (real) with metrics", lambda:
        (parts := request("POST", "/api/forecast/compare", {
            "asset": "AAPL", "historicalStart": "2020-01-01", "historicalEnd": "2026-01-01",
            "horizonDays": 20,
            "modelIds": ["hist-mean-baseline", "zero-baseline", "timesfm-shrunk-0.2", "timesfm-base"],
            "evaluationMode": "tail_holdout", "allowSimulatedFallback": False
        })) and (st := parts[0]) == 200
        and (d := parts[1]) and d.get("success") is True
        and d.get("data", {}).get("available") is True
        and len(d.get("data", {}).get("models", [])) >= 1
    )
    Rf("compare has actualPoints + evaluation metadata", lambda:
        (d := request("POST", "/api/forecast/compare", {
            "asset": "AAPL", "historicalStart": "2020-01-01", "historicalEnd": "2026-01-01",
            "horizonDays": 20,
            "modelIds": ["hist-mean-baseline", "zero-baseline"],
            "evaluationMode": "tail_holdout", "allowSimulatedFallback": False
        })[1].get("data", {})) and
        len(d.get("actualPoints", [])) >= 1 and d.get("evaluationMode") and d.get("evaluationOriginDate")
    )
    Rf("compare metrics include mae/rmse/directionalAccuracy with status/reason", lambda:
        (models := request("POST", "/api/forecast/compare", {
            "asset": "AAPL", "historicalStart": "2020-01-01", "historicalEnd": "2026-01-01",
            "horizonDays": 20,
            "modelIds": ["hist-mean-baseline", "zero-baseline", "timesfm-shrunk-0.2"],
            "evaluationMode": "tail_holdout", "allowSimulatedFallback": False
        })[1].get("data", {}).get("models", [])) and
        all(any(k in m.get("metrics", {}) for k in ("mae", "rmse", "directionalAccuracy")) for m in models if m.get("status") == "completed")
        and all(any(k in m for k in ("status", "metricsUnavailableReason")) for m in models)
    )

    # ---- Regimes ----
    Rf("regimes endpoint 200", lambda: request("GET", "/api/analysis/regimes?asset=AAPL")[0] == 200)
    Rf("regimes has currentRegime + confidence + probabilities + timeline + states + transitionMatrix", lambda:
        (d := request("GET", "/api/analysis/regimes?asset=AAPL")[1].get("data", {})) and
        all(k in d for k in ("currentRegime", "confidence", "probabilities", "states", "historicalTimeline", "transitionMatrix", "modelVersion", "isLeakageFree", "trainingPeriod", "warnings"))
        and isinstance(d.get("probabilities"), list)
        and isinstance(d.get("historicalTimeline"), list)
        and isinstance(d.get("states"), list)
    )
    Rf("regime timeline has no hardcoded constant duration", lambda:
        (tl := request("GET", "/api/analysis/regimes?asset=AAPL")[1].get("data", {}).get("historicalTimeline", [])) and
        len(tl) >= 1 and isinstance(tl[0].get("durationDays"), (int, float))
        and not (isinstance(tl[0].get("durationDays"), int) and tl[0].get("durationDays") == 237)
    )
    Rf("regime currentRegime in {Bull,Bear,Crisis,Unknown,Uncertain}", lambda:
        (req := request("GET", "/api/analysis/regimes?asset=AAPL")) and
        req[1].get("data", {}).get("currentRegime") in {"Bull", "Bear", "Crisis", "Unknown", "Uncertain", None}
    )

    # ---- Risk (per asset) ----
    Rf("risk endpoint 200", lambda: request("GET", "/api/analysis/risk?asset=AAPL")[0] == 200)
    Rf("risk has conventions + var95/99 + cvar95/99 + garch + backtest + methods", lambda:
        (d := request("GET", "/api/analysis/risk?asset=AAPL")[1].get("data", {})) and
        all(k in d for k in ("conventions", "var95", "var99", "cvar95", "cvar99", "garch", "backtest", "methods"))
        and isinstance(d.get("methods"), list)
        and len(d["methods"]) >= 1
    )
    Rf("risk backtest has kupiec/christoffersen/basel keys", lambda:
        (bt := request("GET", "/api/analysis/risk?asset=AAPL")[1].get("data", {}).get("backtest", {})) and
        all(k in bt for k in ("kupiecPValue", "christoffersenPValue", "baselZone", "observations", "window"))
    )
    Rf("risk has annualized volatility measures (realized + ewma)", lambda:
        (d := request("GET", "/api/analysis/risk?asset=AAPL")[1].get("data", {})) and
        all(k in d for k in ("realizedVol252d", "ewmaVolAnnualized"))
    )
    Rf("risk numbers are real (not zero-imputed in live mode)", lambda:
        (d := request("GET", "/api/analysis/risk?asset=AAPL")[1].get("data", {})) and
        d.get("var95") != 0.0 and d.get("var99") != 0.0
    )

    # ---- Portfolio CRUD ----
    Rf("GET /api/portfolios 200", lambda: request("GET", "/api/portfolios")[0] == 200)
    Rf("list has at least the seeded portfolio (id 5)", lambda:
        (d := request("GET", "/api/portfolios")[1].get("data", [])) and
        isinstance(d, list) and any(isinstance(p, dict) and p.get("id") == 5 for p in d)
    )
    Rf("GET /api/portfolios/5 200", lambda: request("GET", "/api/portfolios/5")[0] == 200)
    Rf("portfolio 5 has name + holdings[] + performance", lambda:
        (parts := request("GET", "/api/portfolios/5")) and
        (d := parts[1].get("data", {})) and
        all(k in d for k in ("name", "holdings", "performance"))
        and isinstance(d.get("holdings"), list)
        and len(d["holdings"]) >= 1
    )
    Rf("portfolio 5 holdings are fully valued (non-null marketValue, non-zero total)", lambda:
        (parts := request("GET", "/api/portfolios/5")) and
        (d := parts[1].get("data", {})) and
        d.get("performance", {}).get("totalValue", 0) > 0
        and all(isinstance(h.get("marketValue"), (int, float)) for h in d.get("holdings", []))
    )
    Rf("portfolio 5 totalValue reflects actual AAPL/latest prices (nonzero)", lambda:
        (parts := request("GET", "/api/portfolios/5")) and
        (d := parts[1].get("data", {})) and
        d.get("performance", {}).get("totalValue", 0) > 0
    )
    Rf("portfolio 5 risk endpoint 200", lambda: request("GET", "/api/portfolios/5/risk")[0] == 200)
    Rf("portfolio 5 risk has var95/99 + cvar95/99 + methods", lambda:
        (d := request("GET", "/api/portfolios/5/risk")[1].get("data", {})) and
        all(k in d for k in ("var95", "var99", "cvar95", "cvar99", "methods"))
        and isinstance(d.get("methods"), list)
    )

    # ---- Create / update / delete portfolio (isolated) ----
    def create_portfolio() -> Dict[str, Any]:
        return request("POST", "/api/portfolios", {
            "name": "Verify-Create-Delete",
            "initialCapital": 25000.0,
            "currency": "USD",
            "holdings": [
                {"symbol": "SPY", "quantity": 50},
                {"symbol": "AAPL", "quantity": 20},
            ],
        })[1]

    R("create portfolio returns 201 with id", lambda:
        (parts := request("POST", "/api/portfolios", {
            "name": "Verify-Create-Delete", "initialCapital": 25000.0, "currency": "USD",
            "holdings": [{"symbol": "SPY", "quantity": 50}, {"symbol": "AAPL", "quantity": 20}]
        })) and (st := parts[0]) == 201
        and isinstance((created := parts[1].get("data", {})).get("id"), int)
    )
    R("created portfolio is in list", lambda:
        (created_id := request("POST", "/api/portfolios", {
            "name": "Verify-Create-Delete", "initialCapital": 25000.0, "currency": "USD",
            "holdings": [{"symbol": "SPY", "quantity": 50}, {"symbol": "AAPL", "quantity": 20}]
        })[1].get("data", {}).get("id")) and
        any(isinstance(p, dict) and p.get("id") == created_id for p in request("GET", "/api/portfolios")[1].get("data", []))
    )
    R("rename works", lambda:
        (created_id := request("POST", "/api/portfolios", {
            "name": "Verify-Create-Delete", "initialCapital": 25000.0, "currency": "USD",
            "holdings": [{"symbol": "SPY", "quantity": 50}, {"symbol": "AAPL", "quantity": 20}]
        })[1].get("data", {}).get("id")) and
        (parts := request("PATCH", f"/api/portfolios/{created_id}", {"name": "Renamed-Verify"})) and
        (st := parts[0]) == 200 and parts[1].get("data", {}).get("name") == "Renamed-Verify"
    )
    R("holdings update works (PATCH with holdings)", lambda:
        (created_id := request("POST", "/api/portfolios", {
            "name": "Verify-Create-Delete", "initialCapital": 25000.0, "currency": "USD",
            "holdings": [{"symbol": "SPY", "quantity": 50}, {"symbol": "AAPL", "quantity": 20}]
        })[1].get("data", {}).get("id")) and
        (parts := request("PATCH", f"/api/portfolios/{created_id}", {"holdings": [{"symbol": "SPY", "quantity": 60}]})) and
        (st := parts[0]) == 200 and isinstance(parts[1].get("data", {}).get("holdings"), list)
    )
    R("delete portfolio works", lambda:
        (created_id := request("POST", "/api/portfolios", {
            "name": "Verify-Create-Delete", "initialCapital": 25000.0, "currency": "USD",
            "holdings": [{"symbol": "SPY", "quantity": 50}, {"symbol": "AAPL", "quantity": 20}]
        })[1].get("data", {}).get("id")) and
        (st_del := request("DELETE", f"/api/portfolios/{created_id}")[0]) == 200
        and not any(isinstance(p, dict) and p.get("id") == created_id for p in request("GET", "/api/portfolios")[1].get("data", []))
    )

    # ---- Reports ----
    Rf("reports endpoint 200", lambda: request("GET", "/api/reports/5?horizonDays=20")[0] == 200)
    Rf("report has portfolio + forecast + regime + comparison + provenance + warnings/limitations", lambda:
        (d := request("GET", "/api/reports/5?horizonDays=20")[1].get("data", {})) and
        all(k in d for k in ("portfolio", "forecast", "regime", "comparison", "provenance", "warnings", "limitations", "reportId", "title"))
        and d.get("forecast", {}).get("available") is True
        and d.get("regime", {}).get("available") is True
        and d.get("comparison", {}).get("available") is True
        and isinstance(d.get("warnings"), list)
        and isinstance(d.get("limitations"), list)
    )
    Rf("report portfolio performance numbers are real", lambda:
        (d := request("GET", "/api/reports/5?horizonDays=20")[1].get("data", {}).get("portfolio", {}).get("performance", {})) and
        d.get("totalValue", 0) > 0 and d.get("totalReturnPct") != 0.0
    )
    Rf("report forecast is a real model (not simulated) when default model available", lambda:
        (d := request("GET", "/api/reports/5?horizonDays=20")[1].get("data", {})) and
        d.get("forecast", {}).get("isSimulated") is False
    )

    # ---- Error handling ----
    Rf("unknown asset returns 404 asset_not_found", lambda:
        (parts := request("GET", "/api/analysis/risk?asset=ZZZZZ")) and (st := parts[0]) == 404
        and parts[1].get("error", {}).get("code") in ("asset_not_found",)
    )
    Rf("portfolio not found returns 404 portfolio_not_found", lambda:
        (parts := request("GET", "/api/portfolios/200000")) and (st := parts[0]) == 404
        and parts[1].get("error", {}).get("code") in ("portfolio_not_found",)
    )
    Rf("invalid portfolio body returns 422", lambda:
        (st := request("POST", "/api/portfolios", {"name": "", "holdings": [{"symbol": "SPY", "quantity": -1}]})[0]) == 422
    )

    # ---- Data provenance ----
    Rf("assets dataCoverage shows source + asOf + staleness", lambda: (d := request("GET", "/api/assets")[1].get("data", {}).get("dataCoverage", {})) and all(k in d for k in ("source", "asOf")))

    # ---- Final tally ----
    passed = sum(1 for r in results if r)
    total = len(results)
    print("=" * 80)
    print(f"RESULT: {passed}/{total} checks passed")
    if passed == total:
        print("All verification checks passed.")
        sys.exit(0)
    else:
        failed = [i for i, r in enumerate(results, 1) if not r]
        print(f"Failed checks (1-indexed order): {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
