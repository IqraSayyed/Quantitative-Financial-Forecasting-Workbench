"""
Portfolio service.

Owns portfolio persistence, valuation, performance and portfolio-level risk.
All market observations come from :mod:`services.market_data_service`; no price,
return or metric is ever invented. When a value cannot be computed it is returned
as ``None`` and a warning explains why.

Calculation basis
-----------------
Valuation and returns use the **corporate-action-adjusted close** (``adj_close``
when present, otherwise ``close`` with an explicit warning). Using unadjusted
closes would inject artificial losses on every split (e.g. NVDA 2021, AAPL 2020),
so adjusted prices are the only defensible basis for a portfolio value series.
The raw close is still reported per holding as ``price`` for display.

Quantities
----------
* ``weight`` portfolios size holdings at inception:
  ``qty_i = initial_capital * w_i / adj_close_i(inception)``.
* ``quantity`` portfolios take explicit share counts; the stated capital must
  cover their inception cost.

Cash is the unallocated remainder of ``initialCapital`` and earns no interest.
"""

import logging
import math
import os
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, delete, func, insert, select, update
from sqlalchemy.engine import Engine

from database.models import metadata, portfolio_holdings, portfolios
from risk_engine.backtest import VaRBacktester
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
from schemas.portfolio import (
    DiversificationSummary,
    Holding,
    HoldingInput,
    PortfolioAnalytics,
    PortfolioCreateRequest,
    PortfolioListResponse,
    PortfolioPerformance,
    PortfolioRiskAnalysis,
    PortfolioSummary,
    PortfolioUpdateRequest,
    PortfolioValuePoint,
    ReturnDistribution,
)
from services.market_data_service import (
    AssetNotFoundError,
    InsufficientDataError,
    market_data_service,
)

logger = logging.getLogger("quant_risk.services.portfolio")

TRADING_DAYS = 252
# Default history used to size the seeded portfolio: three calendar years of
# daily observations before the latest common date.
DEFAULT_LOOKBACK_YEARS = 3
# Minimum aligned observations required for portfolio analytics.
MIN_PORTFOLIO_OBSERVATIONS = 60
# Series delivery bounds.
MAX_SERIES_POINTS = 1000
MAX_SERIES_POINTS_RISK = 180
ROLLING_WINDOW = 250
ROLLING_MAX_OBSERVATIONS = 750
GARCH_MAX_OBSERVATIONS = 2500

# The requested predefined paper portfolio. Weights are example allocations,
# not claims about market prices or brokerage holdings.
DEFAULT_PORTFOLIO_NAME = "Core Growth Paper Portfolio"
DEFAULT_CAPITAL = 100_000.0
DEFAULT_ALLOCATION: Sequence[Tuple[str, float]] = (
    ("SPY", 0.30),
    ("QQQ", 0.25),
    ("NVDA", 0.15),
    ("MSFT", 0.15),
    ("AAPL", 0.10),
    ("GLD", 0.05),
)
# Used only when the requested symbol cannot be loaded from the verified
# universe. The substitution is recorded in the portfolio description.
DEFAULT_FALLBACKS: Dict[str, Tuple[str, ...]] = {
    "SPY": ("QQQ", "AAPL"),
    "QQQ": ("SPY", "MSFT"),
    "GLD": ("XOM", "GC=F"),
}


class PortfolioNotFoundError(LookupError):
    """Raised when a portfolio id does not exist."""


class PortfolioConflictError(ValueError):
    """Raised when a portfolio name already exists."""


class PortfolioValidationError(ValueError):
    """Raised when holdings or capital cannot produce a valid portfolio."""


class MarketDataUnavailable(RuntimeError):
    """Raised when the market-data source cannot value a portfolio."""


def _engine_for_portfolios() -> Engine:
    """Portfolio tables live in the application database.

    ``PORTFOLIO_DATABASE_URL`` isolates tests/CI from the production database;
    otherwise the configured application URL is used. Without either, a local
    SQLite file keeps portfolios persistent across restarts instead of the
    in-memory fallback used for individual queries.
    """
    override = os.environ.get("PORTFOLIO_DATABASE_URL", "").strip()
    if override:
        return create_engine(override, future=True)

    from config.database import get_database_url

    url = get_database_url()
    if url:
        return create_engine(url, future=True, pool_pre_ping=True)

    from config.settings import PROJECT_ROOT

    path = os.path.join(PROJECT_ROOT, "data", "app_state.db")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    logger.warning(
        "No DATABASE_URL configured; portfolio data is persisted to local SQLite at %s.",
        path,
    )
    return create_engine(f"sqlite:///{path}", future=True)


def _iso(value) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return str(value)


class PortfolioService:
    def __init__(self) -> None:
        self._engine: Optional[Engine] = None
        self._schema_ready = False
        self._seed_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------------

    @property
    def engine(self) -> Engine:
        if self._engine is None:
            self._engine = _engine_for_portfolios()
        return self._engine

    def ensure_schema(self) -> None:
        if self._schema_ready:
            return
        metadata.create_all(self.engine)
        self._schema_ready = True

    def reset_for_testing(self, engine: Engine) -> None:
        """Point the service at an isolated engine (used by the test suite)."""
        self._engine = engine
        metadata.create_all(engine)
        self._schema_ready = True

    # ------------------------------------------------------------------
    # Default portfolio
    # ------------------------------------------------------------------

    def resolve_default_allocation(self) -> Tuple[List[Tuple[str, float]], List[str]]:
        """Map the predefined allocation onto genuinely supported assets."""
        supported = {asset.symbol for asset in market_data_service.get_supported_assets()}
        resolved: List[Tuple[str, float]] = []
        notes: List[str] = []

        if not supported:
            raise MarketDataUnavailable(
                "No validated market data source is available, so the predefined "
                "portfolio cannot be valued."
            )

        for symbol, weight in DEFAULT_ALLOCATION:
            if symbol in supported:
                resolved.append((symbol, weight))
                continue
            replacement = next(
                (candidate for candidate in DEFAULT_FALLBACKS.get(symbol, ()) if candidate in supported),
                None,
            )
            if replacement:
                notes.append(
                    f"{symbol} is not available from the configured market-data source; "
                    f"{replacement} was substituted at the same {weight * 100:.0f}% allocation."
                )
                resolved.append((replacement, weight))
                continue
            notes.append(
                f"{symbol} is not available and no supported substitute exists; its "
                f"{weight * 100:.0f}% allocation is held as cash."
            )

        return resolved, notes

    def seed_default_portfolio(self) -> Optional[int]:
        """Create the predefined paper portfolio once, on first use."""
        self.ensure_schema()
        with self._seed_lock:
            with self.engine.begin() as conn:
                existing_default = conn.execute(
                    select(portfolios.c.id).where(portfolios.c.is_default.is_(True))
                ).first()
                if existing_default:
                    return int(existing_default.id)

                resolved, notes = self.resolve_default_allocation()
                description = (
                    "Predefined paper portfolio for immediate use. Allocations are "
                    "initial example weights, not brokerage holdings. Holdings are "
                    "sized at inception from real adjusted closes; metrics are computed "
                    "from observed market history."
                )
                if notes:
                    description += " " + " ".join(notes)

                portfolio_id = self._insert_portfolio(
                    conn,
                    name=DEFAULT_PORTFOLIO_NAME,
                    description=description,
                    currency="USD",
                    initial_capital=DEFAULT_CAPITAL,
                    allocation_mode="weight",
                    inception_date=None,
                    cash_weight=max(0.0, 1.0 - sum(weight for _, weight in resolved)),
                    is_default=True,
                )
                for symbol, weight in resolved:
                    conn.execute(
                        insert(portfolio_holdings).values(
                            portfolio_id=portfolio_id,
                            symbol=symbol,
                            weight=weight,
                            quantity=None,
                        )
                    )
                logger.info(
                    "Seeded default portfolio %s with %d holdings.",
                    portfolio_id,
                    len(resolved),
                )
                return portfolio_id

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    @staticmethod
    def _insert_portfolio(conn, **values) -> int:
        now = datetime.now(timezone.utc)
        values.setdefault("created_at", now)
        values["updated_at"] = now
        result = conn.execute(insert(portfolios).values(**values))
        return int(result.inserted_primary_key[0])

    @staticmethod
    def _validate_symbols(holdings: Sequence[HoldingInput]) -> List[str]:
        supported = {asset.symbol for asset in market_data_service.get_supported_assets()}
        if not supported:
            raise MarketDataUnavailable("No validated market data is available.")
        unknown = sorted({h.symbol.strip().upper() for h in holdings} - supported)
        if unknown:
            raise AssetNotFoundError(
                "Unsupported asset(s): "
                + ", ".join(unknown)
                + ". Supported assets: "
                + ", ".join(sorted(supported))
            )
        return sorted(supported)

    @staticmethod
    def _validate_inception(value: Optional[str], holdings: Sequence[HoldingInput]) -> Optional[str]:
        if not value:
            return None
        try:
            parsed = pd.to_datetime(value, errors="raise")
        except Exception as exc:  # noqa: BLE001
            raise PortfolioValidationError(f"Invalid inceptionDate '{value}': {exc}") from exc
        return parsed.strftime("%Y-%m-%d")

    def create_portfolio(self, req: PortfolioCreateRequest) -> PortfolioSummary:
        self.ensure_schema()
        self._validate_symbols(req.holdings)
        inception = self._validate_inception(req.inceptionDate, req.holdings)

        weight_total = (
            sum(float(h.weight or 0.0) for h in req.holdings)
            if req.allocationMode == "weight"
            else 0.0
        )
        cash_weight = max(0.0, 1.0 - weight_total) if req.allocationMode == "weight" else 0.0

        with self.engine.begin() as conn:
            duplicate = conn.execute(
                select(portfolios.c.id).where(
                    portfolios.c.name == req.name.strip()
                )
            ).first()
            if duplicate:
                raise PortfolioConflictError(
                    f"A portfolio named '{req.name.strip()}' already exists."
                )

            portfolio_id = self._insert_portfolio(
                conn,
                name=req.name.strip(),
                description=(req.description or "").strip() or None,
                currency=req.currency.strip().upper(),
                initial_capital=float(req.initialCapital),
                allocation_mode=req.allocationMode,
                inception_date=inception,
                cash_weight=cash_weight,
                is_default=False,
            )
            for holding in req.holdings:
                conn.execute(
                    insert(portfolio_holdings).values(
                        portfolio_id=portfolio_id,
                        symbol=holding.symbol.strip().upper(),
                        weight=(
                            float(holding.weight)
                            if req.allocationMode == "weight" and holding.weight is not None
                            else None
                        ),
                        quantity=(
                            float(holding.quantity)
                            if req.allocationMode == "quantity" and holding.quantity is not None
                            else None
                        ),
                    )
                )
        return self._summary(self.get_portfolio_row(portfolio_id))

    def get_portfolio_row(self, portfolio_id: int):
        self.ensure_schema()
        with self.engine.connect() as conn:
            row = conn.execute(
                select(portfolios).where(portfolios.c.id == int(portfolio_id))
            ).mappings().first()
        if row is None:
            raise PortfolioNotFoundError(f"Portfolio {portfolio_id} does not exist.")
        return row

    def get_summary(self, portfolio_id: int) -> PortfolioSummary:
        """Portfolio identity and configuration (no market valuation)."""
        return self._summary(self.get_portfolio_row(portfolio_id))

    def get_holdings_rows(self, portfolio_id: int) -> List[dict]:
        self.ensure_schema()
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(portfolio_holdings)
                .where(portfolio_holdings.c.portfolio_id == int(portfolio_id))
                .order_by(portfolio_holdings.c.symbol)
            ).mappings().all()
        return [dict(row) for row in rows]

    def list_portfolios(self) -> PortfolioListResponse:
        self.ensure_schema()
        with self.engine.connect() as conn:
            rows = conn.execute(
                select(portfolios).order_by(portfolios.c.is_default.desc(), portfolios.c.id)
            ).mappings().all()
            counts = {
                int(pid): int(count)
                for pid, count in conn.execute(
                    select(
                        portfolio_holdings.c.portfolio_id,
                        func.count(),
                    ).group_by(portfolio_holdings.c.portfolio_id)
                ).all()
            }
        summaries = [self._summary(row, counts.get(int(row["id"]), 0)) for row in rows]
        default_id = next((s.id for s in summaries if s.isDefault), None)
        supported = [asset.symbol for asset in market_data_service.get_supported_assets()]
        return PortfolioListResponse(
            portfolios=summaries,
            defaultPortfolioId=default_id or (summaries[0].id if summaries else None),
            count=len(summaries),
            supportedAssets=supported,
        )

    def update_portfolio(self, portfolio_id: int, req: PortfolioUpdateRequest) -> PortfolioSummary:
        row = self.get_portfolio_row(portfolio_id)

        if req.name is not None:
            new_name = req.name.strip()
            with self.engine.connect() as conn:
                clash = conn.execute(
                    select(portfolios.c.id).where(
                        portfolios.c.name == new_name, portfolios.c.id != int(portfolio_id)
                    )
                ).first()
            if clash:
                raise PortfolioConflictError(f"A portfolio named '{new_name}' already exists.")

        values: dict = {"updated_at": datetime.now(timezone.utc)}
        if req.name is not None:
            values["name"] = req.name.strip()
        if req.description is not None:
            values["description"] = req.description.strip() or None
        if req.initialCapital is not None:
            values["initial_capital"] = float(req.initialCapital)
        if req.inceptionDate is not None:
            values["inception_date"] = self._validate_inception(req.inceptionDate, [])

        mode = req.allocationMode or row["allocation_mode"]
        holdings = req.holdings
        if holdings is not None:
            self._validate_symbols(holdings)
            if mode == "weight":
                if any(h.weight is None for h in holdings):
                    raise PortfolioValidationError(
                        "Weight allocation mode requires a weight for every holding."
                    )
                total = sum(float(h.weight or 0.0) for h in holdings)
                if total <= 0 or total > 1.0 + 1e-9:
                    raise PortfolioValidationError(
                        "Allocation weights must be greater than 0 and at most 100%."
                    )
                values["cash_weight"] = max(0.0, 1.0 - total)
            else:
                if any(h.quantity is None for h in holdings):
                    raise PortfolioValidationError(
                        "Quantity allocation mode requires a quantity for every holding."
                    )
                values["cash_weight"] = 0.0

        if req.allocationMode is not None:
            values["allocation_mode"] = req.allocationMode

        with self.engine.begin() as conn:
            conn.execute(
                update(portfolios)
                .where(portfolios.c.id == int(portfolio_id))
                .values(**values)
            )
            if holdings is not None:
                conn.execute(
                    delete(portfolio_holdings).where(
                        portfolio_holdings.c.portfolio_id == int(portfolio_id)
                    )
                )
                for holding in holdings:
                    conn.execute(
                        insert(portfolio_holdings).values(
                            portfolio_id=int(portfolio_id),
                            symbol=holding.symbol.strip().upper(),
                            weight=float(holding.weight) if mode == "weight" else None,
                            quantity=float(holding.quantity) if mode == "quantity" else None,
                        )
                    )
        return self._summary(self.get_portfolio_row(portfolio_id))

    def delete_portfolio(self, portfolio_id: int) -> int:
        row = self.get_portfolio_row(portfolio_id)
        if row["is_default"]:
            raise PortfolioValidationError(
                "The predefined paper portfolio cannot be deleted. Rename or edit it "
                "instead so the application always opens with a usable portfolio."
            )
        with self.engine.begin() as conn:
            conn.execute(
                delete(portfolio_holdings).where(
                    portfolio_holdings.c.portfolio_id == int(portfolio_id)
                )
            )
            conn.execute(delete(portfolios).where(portfolios.c.id == int(portfolio_id)))
        return int(portfolio_id)

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def _summary(self, row, holdings_count: Optional[int] = None) -> PortfolioSummary:
        if holdings_count is None:
            holdings_count = len(self.get_holdings_rows(int(row["id"])))
        return PortfolioSummary(
            id=int(row["id"]),
            name=str(row["name"]),
            description=row["description"],
            currency=str(row["currency"]),
            initialCapital=float(row["initial_capital"]),
            allocationMode=str(row["allocation_mode"]),  # type: ignore[arg-type]
            inceptionDate=row["inception_date"],
            isDefault=bool(row["is_default"]),
            holdingsCount=int(holdings_count),
            createdAt=_iso(row["created_at"]),
            updatedAt=_iso(row["updated_at"]),
        )

    # ------------------------------------------------------------------
    # Valuation core
    # ------------------------------------------------------------------

    @staticmethod
    def _adjusted_series(df: pd.DataFrame, symbol: str) -> Tuple[pd.Series, pd.Series]:
        """Adjusted-close series plus a mask of dates lacking an adjusted close.

        The mask lets the caller report the fallback only if it actually affects
        the analysed window, instead of flagging the whole asset history.
        """
        dates = pd.to_datetime(df["date"])
        adj = pd.to_numeric(df.get("adj_close"), errors="coerce")
        close = pd.to_numeric(df["close"], errors="coerce")
        usable_adj = adj.where(np.isfinite(adj) & (adj > 0))
        series = usable_adj.fillna(close)
        if series.isna().any() or (series <= 0).any():
            raise InsufficientDataError(
                f"Asset '{symbol}' contains non-positive or missing prices in the "
                "requested valuation window."
            )
        index = dates.dt.strftime("%Y-%m-%d")
        series.index = index
        return series.astype(float), usable_adj.isna().set_axis(index)

    def _build_frame(self, row, holdings_rows: List[dict]):
        if not holdings_rows:
            raise PortfolioValidationError("The portfolio has no holdings.")

        warnings: List[str] = []
        symbols = [str(h["symbol"]) for h in holdings_rows]
        series_map: Dict[str, pd.Series] = {}
        adj_missing: Dict[str, pd.Series] = {}
        raw_close: Dict[str, pd.Series] = {}
        metadata_by_symbol: Dict[str, dict] = {}

        assets = {asset.symbol: asset for asset in market_data_service.get_supported_assets()}
        for symbol in symbols:
            asset = assets.get(symbol)
            if asset is None:
                raise AssetNotFoundError(
                    f"Asset '{symbol}' is no longer available from the market-data source."
                )
            df = market_data_service.get_historical_df(symbol)
            if len(df) < MIN_PORTFOLIO_OBSERVATIONS:
                raise InsufficientDataError(
                    f"Asset '{symbol}' has only {len(df)} observations; "
                    f"{MIN_PORTFOLIO_OBSERVATIONS} are required."
                )
            adjusted, missing_mask = self._adjusted_series(df, symbol)
            adj_missing[symbol] = missing_mask
            series_map[symbol] = adjusted
            raw = pd.to_numeric(df["close"], errors="coerce")
            raw.index = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            raw_close[symbol] = raw
            metadata_by_symbol[symbol] = {
                "name": asset.name,
                "assetClass": asset.assetClass,
                "currency": asset.currency,
                "dataStatus": asset.dataQualityAudit.verificationStatus,
            }

        prices = pd.concat(series_map, axis=1, join="inner").dropna(how="any")
        if prices.empty:
            raise InsufficientDataError(
                "Holdings share no common observation dates, so the portfolio cannot be valued."
            )
        if len(prices) < MIN_PORTFOLIO_OBSERVATIONS:
            raise InsufficientDataError(
                f"Holdings share only {len(prices)} common observations; "
                f"{MIN_PORTFOLIO_OBSERVATIONS} are required."
            )

        valuation_date = str(prices.index[-1])
        first_common = str(prices.index[0])

        inception = row["inception_date"]
        if inception:
            if inception < first_common:
                warnings.append(
                    f"Requested inception {inception} precedes the first common "
                    f"observation ({first_common}); inception was moved to {first_common}."
                )
                inception = first_common
            if inception >= valuation_date:
                raise PortfolioValidationError(
                    "inceptionDate must be earlier than the latest common observation date."
                )
        else:
            target = pd.to_datetime(valuation_date) - pd.DateOffset(years=DEFAULT_LOOKBACK_YEARS)
            target_iso = target.strftime("%Y-%m-%d")
            inception = target_iso if target_iso > first_common else first_common

        window = prices.loc[prices.index >= inception]
        raw_window = {
            symbol: raw_close[symbol].reindex(window.index).ffill().bfill()
            for symbol in symbols
        }

        for symbol in symbols:
            if bool(adj_missing[symbol].reindex(window.index).fillna(False).any()):
                warnings.append(
                    f"{symbol}: adjusted closes are missing for part of the analysis "
                    "window; unadjusted closes were used there, so its series may contain "
                    "corporate-action jumps."
                )

        # Ending dates can differ between holdings; flag any asset whose latest
        # observation predates the portfolio valuation date (carried forward).
        for symbol in symbols:
            asset_last = str(assets[symbol].historicalEnd)
            if asset_last < valuation_date:
                warnings.append(
                    f"{symbol}: latest observation is {asset_last}, earlier than the "
                    f"portfolio valuation date {valuation_date}; its last price was carried forward."
                )

        initial_capital = float(row["initial_capital"])
        mode = str(row["allocation_mode"])
        quantities: Dict[str, float] = {}
        inception_prices = window.iloc[0]

        if mode == "weight":
            if any(h["weight"] is None for h in holdings_rows):
                raise PortfolioValidationError("Weight portfolio is missing an allocation weight.")
            for holding in holdings_rows:
                symbol = str(holding["symbol"])
                weight = float(holding["weight"] or 0.0)
                if weight <= 0:
                    continue
                price = float(inception_prices[symbol])
                if price <= 0:
                    raise PortfolioValidationError(f"Invalid inception price for {symbol}.")
                quantities[symbol] = initial_capital * weight / price
            cash = initial_capital * max(
                0.0, 1.0 - sum(float(h["weight"] or 0.0) for h in holdings_rows)
            )
        else:
            if any(h["quantity"] is None for h in holdings_rows):
                raise PortfolioValidationError("Quantity portfolio is missing a share count.")
            for holding in holdings_rows:
                symbol = str(holding["symbol"])
                quantities[symbol] = float(holding["quantity"] or 0.0)
            cost = sum(
                quantities[symbol] * float(inception_prices[symbol]) for symbol in quantities
            )
            if cost > initial_capital + 1e-6:
                raise PortfolioValidationError(
                    f"Holdings cost {cost:,.2f} at inception {window.index[0]}, which "
                    f"exceeds the stated initial capital of {initial_capital:,.2f}."
                )
            cash = initial_capital - cost

        holdings_detail: List[Holding] = []
        invested = 0.0
        latest = window.iloc[-1]
        total_value = cash
        values: Dict[str, float] = {}
        for symbol, quantity in quantities.items():
            value = quantity * float(latest[symbol])
            values[symbol] = value
            invested += value
        total_value = invested + cash

        for symbol in sorted(quantities):
            info = metadata_by_symbol[symbol]
            value = values[symbol]
            holdings_detail.append(
                Holding(
                    symbol=symbol,
                    name=info["name"],
                    assetClass=info["assetClass"],
                    currency=info["currency"],
                    quantity=round(quantities[symbol], 6),
                    weight=round(value / total_value, 6) if total_value else 0.0,
                    targetWeight=(
                        float(next((h["weight"] for h in holdings_rows if h["symbol"] == symbol), 0.0) or 0.0)
                        if mode == "weight"
                        else None
                    ),
                    price=round(float(raw_window[symbol].iloc[-1]), 4),
                    valuationPrice=round(float(latest[symbol]), 4),
                    marketValue=round(value, 2),
                    priceDate=valuation_date,
                    dataStatus=info["dataStatus"],
                )
            )

        value_series = pd.Series(cash, index=window.index, dtype=float)
        for symbol, quantity in quantities.items():
            value_series = value_series + window[symbol] * quantity

        return {
            "window": window,
            "raw_window": raw_window,
            "quantities": quantities,
            "cash": cash,
            "holdings": holdings_detail,
            "value_series": value_series,
            "total_value": float(value_series.iloc[-1]),
            "inception": str(window.index[0]),
            "valuation_date": valuation_date,
            "initial_capital": initial_capital,
            "warnings": warnings,
            "metadata": metadata_by_symbol,
        }

    # ------------------------------------------------------------------
    # Analytics
    # ------------------------------------------------------------------

    def analyze(self, portfolio_id: int) -> PortfolioAnalytics:
        row = self.get_portfolio_row(portfolio_id)
        holdings_rows = self.get_holdings_rows(portfolio_id)
        frame = self._build_frame(row, holdings_rows)

        value_series: pd.Series = frame["value_series"]
        initial_capital = frame["initial_capital"]
        returns = value_series.pct_change().dropna()

        total_value = float(frame["total_value"])
        total_return_pct = (total_value / initial_capital - 1.0) * 100.0 if initial_capital else 0.0

        inception_dt = pd.to_datetime(frame["inception"])
        valuation_dt = pd.to_datetime(frame["valuation_date"])
        years = max((valuation_dt - inception_dt).days / 365.25, 1e-9)
        annualized = (
            ((total_value / initial_capital) ** (1.0 / years) - 1.0) * 100.0
            if initial_capital > 0 and total_value > 0 and years > 0
            else None
        )

        ann_vol = (
            float(np.std(returns.to_numpy(), ddof=1) * math.sqrt(TRADING_DAYS) * 100.0)
            if len(returns) > 1
            else None
        )
        peaks = value_series.cummax()
        drawdowns = (value_series / peaks - 1.0) * 100.0
        max_dd = float(drawdowns.min()) if len(drawdowns) else None

        series = value_series
        truncated = len(series) > MAX_SERIES_POINTS
        if truncated:
            series = series.iloc[-MAX_SERIES_POINTS:]
        base_value = float(value_series.iloc[0])
        points = [
            PortfolioValuePoint(
                date=str(date),
                value=round(float(value), 2),
                cumulativeReturnPct=round((float(value) / base_value - 1.0) * 100.0, 4)
                if base_value
                else 0.0,
            )
            for date, value in series.items()
        ]

        warnings = list(frame["warnings"])
        coverage = market_data_service.get_data_coverage()
        if coverage.isStale:
            warnings.append(
                f"Market data ends {coverage.asOf}; the portfolio is valued at the last "
                "available close, not at a live price."
            )
        if coverage.warnings:
            warnings.extend(coverage.warnings)
        if frame["cash"] > 0:
            warnings.append(
                f"{frame['cash']:,.2f} of the {initial_capital:,.2f} initial capital is "
                "unallocated cash earning 0% interest."
            )
        if str(row["allocation_mode"]) == "weight":
            warnings.append(
                "Holdings are sized from target weights at inception and are not "
                "rebalanced; current weights therefore drift with prices."
            )
        warnings.append(
            "Performance uses corporate-action-adjusted closes (total-return basis), so "
            "reported values are not directly comparable to a brokerage statement's "
            "unadjusted share prices."
        )

        performance = PortfolioPerformance(
            initialCapital=round(initial_capital, 2),
            cashBalance=round(float(frame["cash"]), 2),
            totalValue=round(total_value, 2),
            investedValue=round(total_value - float(frame["cash"]), 2),
            totalReturnPct=round(total_return_pct, 4),
            annualizedReturnPct=round(annualized, 4) if annualized is not None else None,
            annualizedVolatilityPct=round(ann_vol, 4) if ann_vol is not None else None,
            maxDrawdownPct=round(max_dd, 4) if max_dd is not None else None,
            bestDayPct=round(float(returns.max()) * 100.0, 4) if len(returns) else None,
            worstDayPct=round(float(returns.min()) * 100.0, 4) if len(returns) else None,
            inceptionDate=frame["inception"],
            valuationDate=frame["valuation_date"],
            observationCount=int(len(value_series)),
            seriesTruncated=truncated,
        )

        return PortfolioAnalytics(
            portfolio=self._summary(row, len(holdings_rows)),
            holdings=frame["holdings"],
            performance=performance,
            series=points,
            dataSource=coverage.source,
            dataAsOf=coverage.asOf,
            warnings=list(dict.fromkeys(warnings)),
            isSimulated=False,
        )

    # ------------------------------------------------------------------
    # Portfolio risk (Risk Engine)
    # ------------------------------------------------------------------

    @staticmethod
    def _loss_percent(positive_loss_decimal: float) -> float:
        return round(-float(positive_loss_decimal) * 100.0, 4)

    def analyze_risk(self, portfolio_id: int) -> PortfolioRiskAnalysis:
        row = self.get_portfolio_row(portfolio_id)
        holdings_rows = self.get_holdings_rows(portfolio_id)
        frame = self._build_frame(row, holdings_rows)

        value_series: pd.Series = frame["value_series"]
        returns = value_series.pct_change().dropna()
        if len(returns) < 30:
            raise InsufficientDataError(
                f"Portfolio has only {len(returns)} return observations; 30 are required."
            )

        warnings: List[str] = list(frame["warnings"])
        methods: List[dict] = []

        losses = -returns.to_numpy(dtype=np.float64)

        var95, _, w1 = compute_historical_var(losses, confidence_level=0.95)
        var99, tail99, w2 = compute_historical_var(losses, confidence_level=0.99)
        cvar95, _, tail95, w3 = compute_historical_es(losses, confidence_level=0.95)
        cvar99, _, _, w4 = compute_historical_es(losses, confidence_level=0.99)
        warnings.extend(dict.fromkeys(w1 + w2 + w3 + w4))
        methods.append(
            {"id": "historical_var", "name": "Historical simulation VaR / ES (95%, 99%)", "status": "computed"}
        )

        parametric_normal = None
        try:
            n95, e95 = compute_parametric_normal_var_es(returns.to_numpy(), confidence_level=0.95)
            n99, e99 = compute_parametric_normal_var_es(returns.to_numpy(), confidence_level=0.99)
            parametric_normal = {
                "var95": self._loss_percent(n95),
                "var99": self._loss_percent(n99),
                "cvar95": self._loss_percent(e95),
                "cvar99": self._loss_percent(e99),
            }
            methods.append(
                {"id": "parametric_normal", "name": "Parametric Gaussian VaR / ES", "status": "computed"}
            )
        except Exception as exc:  # noqa: BLE001 - optional method
            methods.append(
                {
                    "id": "parametric_normal",
                    "name": "Parametric Gaussian VaR / ES",
                    "status": "unavailable",
                    "reason": str(exc),
                }
            )

        parametric_t = None
        try:
            t95, te95 = compute_parametric_student_t_var_es(returns.to_numpy(), confidence_level=0.95)
            t99, te99 = compute_parametric_student_t_var_es(returns.to_numpy(), confidence_level=0.99)
            parametric_t = {
                "var95": self._loss_percent(t95),
                "var99": self._loss_percent(t99),
                "cvar95": self._loss_percent(te95),
                "cvar99": self._loss_percent(te99),
            }
            methods.append(
                {"id": "parametric_student_t", "name": "Parametric Student-t VaR / ES", "status": "computed"}
            )
        except Exception as exc:  # noqa: BLE001
            methods.append(
                {
                    "id": "parametric_student_t",
                    "name": "Parametric Student-t VaR / ES",
                    "status": "unavailable",
                    "reason": str(exc),
                }
            )

        vol20 = compute_rolling_volatility(returns, window=20, annualize=True)
        vol60 = compute_rolling_volatility(returns, window=60, annualize=True)
        ewma = compute_ewma_volatility(returns, decay_factor=0.94, annualize=True)
        methods.append({"id": "ewma_volatility", "name": "EWMA volatility (lambda=0.94)", "status": "computed"})

        def last_percent(series: pd.Series) -> Optional[float]:
            cleaned = series.dropna()
            return round(float(cleaned.iloc[-1]) * 100.0, 4) if not cleaned.empty else None

        sample = returns.iloc[-min(TRADING_DAYS, len(returns)):]
        realized252 = (
            round(float(np.std(sample.to_numpy(), ddof=1) * math.sqrt(TRADING_DAYS) * 100.0), 4)
            if len(sample) > 1
            else None
        )

        garch_summary = None
        try:
            fit = GARCH11Model().fit(returns.iloc[-GARCH_MAX_OBSERVATIONS:].to_numpy(dtype=np.float64))
            garch_summary = {
                "alpha": round(fit.alpha, 6),
                "beta": round(fit.beta, 6),
                "persistence": round(fit.persistence, 6),
                "unconditionalVolAnnualized": round(fit.unconditional_volatility * 100.0, 4),
                "currentConditionalVolAnnualized": round(
                    float(fit.conditional_volatilities[-1]) * 100.0, 4
                ),
                "logLikelihood": round(fit.log_likelihood, 4),
                "converged": bool(fit.success),
            }
            methods.append(
                {"id": "garch_11", "name": "GARCH(1,1) conditional volatility", "status": "computed"}
            )
        except Exception as exc:  # noqa: BLE001
            methods.append(
                {
                    "id": "garch_11",
                    "name": "GARCH(1,1) conditional volatility",
                    "status": "unavailable",
                    "reason": str(exc),
                }
            )

        backtest_summary = None
        rolling_points: List[dict] = []
        try:
            calculator = PortfolioRiskCalculator(confidence_levels=(0.95,), missing_policy="drop")
            rolling_losses = pd.Series(losses, index=returns.index).iloc[-ROLLING_MAX_OBSERVATIONS:]
            rolling = calculator.compute_rolling_risk(rolling_losses, window=ROLLING_WINDOW)
            defined = rolling.dropna(subset=["var_95"]).iloc[-MAX_SERIES_POINTS_RISK:]
            rolling_points = [
                {
                    "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
                    "var95": round(-float(item["var_95"]) * 100.0, 4) if pd.notna(item["var_95"]) else None,
                    "es95": round(-float(item["es_95"]) * 100.0, 4) if pd.notna(item["es_95"]) else None,
                }
                for date, item in defined.iterrows()
            ]
            aligned = pd.DataFrame({"loss": rolling_losses, "var": rolling["var_95"]}).dropna()
            if len(aligned) >= 30:
                result = VaRBacktester().evaluate(
                    aligned["loss"], aligned["var"], confidence_level=0.95
                )
                backtest_summary = {
                    "confidenceLevel": 0.95,
                    "observations": result.total_observations,
                    "exceptions": result.observed_exceptions,
                    "expectedExceptions": round(result.expected_exceptions, 2),
                    "observedRate": round(result.observed_rate, 4),
                    "kupiecPValue": round(result.kupiec_pof_pvalue, 4),
                    "christoffersenPValue": round(result.christoffersen_ind_pvalue, 4),
                    "baselZone": str(result.basel_zone),
                    "window": ROLLING_WINDOW,
                    "warnings": result.warnings,
                }
                warnings.extend(result.warnings)
                methods.append(
                    {
                        "id": "var_backtest",
                        "name": "Rolling VaR backtest (Kupiec / Christoffersen / Basel)",
                        "status": "computed",
                    }
                )
            else:
                methods.append(
                    {
                        "id": "var_backtest",
                        "name": "Rolling VaR backtest (Kupiec / Christoffersen / Basel)",
                        "status": "unavailable",
                        "reason": "Fewer than 30 overlapping rolling-VaR observations.",
                    }
                )
        except Exception as exc:  # noqa: BLE001
            methods.append(
                {
                    "id": "var_backtest",
                    "name": "Rolling VaR backtest (Kupiec / Christoffersen / Basel)",
                    "status": "unavailable",
                    "reason": str(exc),
                }
            )

        drawdowns = (value_series / value_series.cummax() - 1.0) * 100.0

        return_values = returns.to_numpy(dtype=np.float64) * 100.0
        counts, edges = np.histogram(return_values, bins=30)
        distribution = ReturnDistribution(
            minPct=round(float(return_values.min()), 4),
            maxPct=round(float(return_values.max()), 4),
            meanPct=round(float(return_values.mean()), 4),
            medianPct=round(float(np.median(return_values)), 4),
            skew=round(float(pd.Series(return_values).skew()), 4)
            if len(return_values) > 2
            else None,
            excessKurtosis=round(float(pd.Series(return_values).kurt()), 4)
            if len(return_values) > 3
            else None,
            positiveDays=int((return_values > 0).sum()),
            negativeDays=int((return_values < 0).sum()),
            zeroDays=int((return_values == 0).sum()),
            bins=[round(float(edge), 4) for edge in edges],
            counts=[int(count) for count in counts],
        )

        diversification = self._diversification(frame, returns)

        warnings.append(
            f"VaR/ES are estimated from {len(returns)} observed daily portfolio returns "
            f"({frame['inception']} to {frame['valuation_date']}); no synthetic "
            "distribution is assumed beyond the named parametric methods."
        )
        warnings.append(
            "Historical VaR is conditional on the sample period; it is not a maximum loss "
            "and does not forecast future losses."
        )

        return PortfolioRiskAnalysis(
            portfolioId=int(row["id"]),
            portfolioName=str(row["name"]),
            calculationDate=frame["valuation_date"],
            currency=str(row["currency"]),
            observationCount=int(len(returns)),
            samplePeriod=f"{frame['inception']} to {frame['valuation_date']}",
            realizedVol20d=last_percent(vol20),
            realizedVol60d=last_percent(vol60),
            realizedVol252d=realized252,
            ewmaVolAnnualized=last_percent(ewma),
            maxDrawdownPct=round(float(drawdowns.min()), 4),
            currentDrawdownPct=round(float(drawdowns.iloc[-1]), 4),
            var95=self._loss_percent(var95),
            var99=self._loss_percent(var99),
            cvar95=self._loss_percent(cvar95),
            cvar99=self._loss_percent(cvar99),
            parametricNormal=parametric_normal,
            parametricStudentT=parametric_t,
            garch=garch_summary,
            backtest=backtest_summary,
            distribution=distribution,
            diversification=diversification,
            rollingRiskSeries=rolling_points,
            methods=methods,
            warnings=list(dict.fromkeys(warnings)),
        )

    def _diversification(self, frame: dict, portfolio_returns: pd.Series) -> DiversificationSummary:
        window: pd.DataFrame = frame["window"]
        quantities: Dict[str, float] = frame["quantities"]
        latest = window.iloc[-1]
        total_invested = sum(qty * float(latest[symbol]) for symbol, qty in quantities.items())

        asset_returns = window.pct_change().dropna()
        asset_vols: Dict[str, float] = {}
        weights: Dict[str, float] = {}
        for symbol in quantities:
            series = asset_returns[symbol].dropna()
            if len(series) > 1:
                asset_vols[symbol] = float(np.std(series.to_numpy(), ddof=1) * math.sqrt(TRADING_DAYS) * 100.0)
            weights[symbol] = (
                quantities[symbol] * float(latest[symbol]) / total_invested
                if total_invested
                else 0.0
            )

        avg_corr: Optional[float] = None
        symbols = list(quantities)
        if len(symbols) > 1:
            corr = asset_returns[symbols].corr()
            pairs = []
            for i, a in enumerate(symbols):
                for b in symbols[i + 1:]:
                    value = corr.loc[a, b]
                    if pd.notna(value):
                        pairs.append(float(value))
            if pairs:
                avg_corr = round(float(np.mean(pairs)), 4)

        weighted_vol = (
            sum(weights[s] * asset_vols.get(s, 0.0) for s in weights) if asset_vols else None
        )
        portfolio_vol = (
            float(np.std(portfolio_returns.to_numpy(), ddof=1) * math.sqrt(TRADING_DAYS) * 100.0)
            if len(portfolio_returns) > 1
            else None
        )

        # Diversification is measured by the Risk Engine itself, not re-derived here.
        engine_div: dict = {}
        try:
            calculator = PortfolioRiskCalculator(
                confidence_levels=(0.95,), missing_policy="drop"
            )
            engine_result = calculator.calculate_portfolio_risk(
                asset_returns[symbols], pd.Series(weights)
            )
            engine_div = (engine_result.get("diversification_benefits") or {}).get(0.95, {})
        except Exception as exc:  # noqa: BLE001 - diversification is supplementary
            logger.info("Engine diversification unavailable: %s", exc)

        return DiversificationSummary(
            averagePairwiseCorrelation=avg_corr,
            weightedAverageAssetVolPct=round(weighted_vol, 4) if weighted_vol is not None else None,
            diversificationBenefitPct=(
                round(weighted_vol - portfolio_vol, 4)
                if weighted_vol is not None and portfolio_vol is not None
                else None
            ),
            weightedStandaloneVar95=(
                round(float(engine_div["weighted_standalone_var"]), 6)
                if "weighted_standalone_var" in engine_div
                else None
            ),
            portfolioVar95=(
                round(float(engine_div["portfolio_var"]), 6)
                if "portfolio_var" in engine_div
                else None
            ),
            diversificationBenefitVar95=(
                round(float(engine_div["diversification_benefit_absolute"]), 6)
                if "diversification_benefit_absolute" in engine_div
                else None
            ),
            largestWeight=round(max(weights.values()), 4) if weights else None,
            herfindahlIndex=round(sum(w * w for w in weights.values()), 4) if weights else None,
        )


portfolio_service = PortfolioService()
