"""
Market Data Service for Quant Risk Forecast Platform.

Provides unified, validated access to historical market observations.

Sources, in priority order:
1. Configured PostgreSQL database (DATABASE_URL) when it is reachable.
2. Local verified Parquet repository (quant-risk-forecast/data/market_data.parquet).

The local dataset is the offline operating mode. No network request is ever
issued per API call, and no synthetic or forward-filled prices are generated:
invalid observations are removed and reported, never fabricated.

Integrity guarantees applied on load:
- Required OHLCV columns present.
- Tickers normalised; dates parsed to ISO calendar days.
- Non-finite and non-positive closing prices removed (never interpolated).
- Duplicate (ticker, date) observations collapsed deterministically.
- Chronological ordering enforced.
- Frozen (constant) trailing price tails flagged.
- Provenance (source, coverage, as-of date, staleness) exposed to callers.
"""

import os
import logging
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timezone
import pandas as pd
import numpy as np

from config.settings import PROJECT_ROOT
from schemas.capabilities import AssetMetadata, DataQualityAudit, DataCoverage
from schemas.forecast import TimeSeriesPoint

logger = logging.getLogger("quant_risk.services.market_data")

# Path to local verified historical dataset
DEFAULT_PARQUET_PATH = os.path.join(PROJECT_ROOT, "data", "market_data.parquet")

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "ticker", "date", "open", "high", "low", "close", "adj_close", "volume",
)
PRICE_COLUMNS: Tuple[str, ...] = ("open", "high", "low", "close", "adj_close")

# A dataset whose last observation is older than this many calendar days is
# reported as a stale historical snapshot rather than current market data.
DEFAULT_STALE_AFTER_DAYS = 7

# Minimum observations required for any analytical window.
MIN_OBSERVATIONS = 30

# Canonical Asset Name & Class Registry. Display metadata only: the supported
# universe is discovered from the validated dataset, never from this mapping.
# Unknown tickers fall back to generic metadata at runtime.
ASSET_CATALOG: Dict[str, Dict[str, str]] = {
    "SPY": {"name": "SPDR S&P 500 ETF Trust", "class": "Equities", "currency": "USD"},
    "QQQ": {"name": "Invesco QQQ Trust (Nasdaq-100)", "class": "Index", "currency": "USD"},
    "AAPL": {"name": "Apple Inc.", "class": "Equities", "currency": "USD"},
    "MSFT": {"name": "Microsoft Corporation", "class": "Equities", "currency": "USD"},
    "NVDA": {"name": "NVIDIA Corporation", "class": "Equities", "currency": "USD"},
    "AMZN": {"name": "Amazon.com, Inc.", "class": "Equities", "currency": "USD"},
    "GOOGL": {"name": "Alphabet Inc. (Class A)", "class": "Equities", "currency": "USD"},
    "META": {"name": "Meta Platforms, Inc.", "class": "Equities", "currency": "USD"},
    "WMT": {"name": "Walmart Inc.", "class": "Equities", "currency": "USD"},
    "JPM": {"name": "JPMorgan Chase & Co.", "class": "Equities", "currency": "USD"},
    "BAC": {"name": "Bank of America Corporation", "class": "Equities", "currency": "USD"},
    "JNJ": {"name": "Johnson & Johnson", "class": "Equities", "currency": "USD"},
    "UNH": {"name": "UnitedHealth Group Inc.", "class": "Equities", "currency": "USD"},
    "XOM": {"name": "Exxon Mobil Corporation", "class": "Equities", "currency": "USD"},
    "CVX": {"name": "Chevron Corporation", "class": "Equities", "currency": "USD"},
    "CAT": {"name": "Caterpillar Inc.", "class": "Equities", "currency": "USD"},
    "AMD": {"name": "Advanced Micro Devices, Inc.", "class": "Equities", "currency": "USD"},
    "BTC-USD": {"name": "Bitcoin / USD Continuous", "class": "Crypto", "currency": "USD"},
    "^GSPC": {"name": "S&P 500 Index", "class": "Index", "currency": "USD"},
    "^NDX": {"name": "Nasdaq-100 Index", "class": "Index", "currency": "USD"},
    "^VIX": {"name": "CBOE Volatility Index", "class": "Index", "currency": "USD"},
}


class AssetNotFoundError(ValueError):
    """Raised when an unknown or unsupported asset is requested."""
    pass


class InsufficientDataError(ValueError):
    """Raised when historical observations are insufficient for forecasting or analysis."""
    pass


class MarketDataService:
    """
    Market Data Service providing validated historical prices and asset metadata.
    """

    def __init__(
        self,
        parquet_path: str = DEFAULT_PARQUET_PATH,
        stale_after_days: int = DEFAULT_STALE_AFTER_DAYS,
    ):
        self.parquet_path = parquet_path
        self.stale_after_days = stale_after_days
        self._df_cache: Optional[pd.DataFrame] = None
        self._metadata_cache: Optional[List[AssetMetadata]] = None
        self._source: str = "unavailable"
        self._load_warnings: List[str] = []
        self._raw_observation_count: int = 0
        self._dropped_rows: int = 0

    # ------------------------------------------------------------------
    # Loading and validation
    # ------------------------------------------------------------------

    def _load_raw_data(self) -> pd.DataFrame:
        """Load raw dataset from PostgreSQL or local parquet storage."""
        if self._df_cache is not None:
            return self._df_cache

        empty = self._empty_frame()
        self._source = "unavailable"
        self._load_warnings = []

        from config.database import get_database_url, test_connection, engine

        # MARKET_DATA_SOURCE=local pins the validated local snapshot (used by the
        # test suite so results do not depend on a reachable database).
        source_preference = os.environ.get("MARKET_DATA_SOURCE", "auto").strip().lower()
        db_url = get_database_url() if source_preference != "local" else ""
        if source_preference == "local":
            logger.info("MARKET_DATA_SOURCE=local: using the local Parquet snapshot.")
        if db_url and test_connection():
            try:
                logger.info("Loading market data from configured PostgreSQL database...")
                query = (
                    "SELECT ticker, date, open, high, low, close, adj_close, volume "
                    "FROM stock_prices ORDER BY ticker, date"
                )
                with engine.connect() as conn:
                    df = pd.read_sql(query, conn)
                cleaned = self._clean_and_validate(df, source="postgres")
                if not cleaned.empty:
                    self._source = "postgres"
                    self._df_cache = cleaned
                    return self._df_cache
                self._load_warnings.append(
                    "Configured database returned no usable observations; using local dataset."
                )
            except Exception as exc:
                logger.warning(f"Database query failed, falling back to local dataset: {exc}")
                self._load_warnings.append(f"Database query failed: {exc}")
        elif db_url:
            self._load_warnings.append(
                "DATABASE_URL is configured but the database is unreachable; using local dataset."
            )

        if os.path.exists(self.parquet_path):
            logger.info(f"Loading market data from local store: {self.parquet_path}")
            try:
                raw = pd.read_parquet(self.parquet_path)
            except Exception as exc:
                self._load_warnings.append(f"Failed to read local dataset: {exc}")
                logger.error(f"Failed to read local dataset {self.parquet_path}: {exc}")
                return empty

            cleaned = self._clean_and_validate(raw, source="local_parquet")
            if cleaned.empty:
                self._load_warnings.append("Local dataset contained no usable observations.")
                return empty

            self._source = "local_parquet"
            self._df_cache = cleaned
            return self._df_cache

        logger.error(f"No market data source available. Missing {self.parquet_path} and database.")
        self._load_warnings.append(
            f"No market data source available: DATABASE_URL unset/{'unreachable' if db_url else 'unset'} "
            f"and {self.parquet_path} is missing."
        )
        return empty

    @staticmethod
    def _empty_frame() -> pd.DataFrame:
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS))

    def _clean_and_validate(self, df: pd.DataFrame, source: str) -> pd.DataFrame:
        """
        Validate required OHLCV structure and remove unusable observations.

        Invalid rows are dropped and counted, never imputed. Raises no exception
        for data-quality problems: callers receive an empty frame and the
        reasons are recorded in ``_load_warnings``.
        """
        if df is None or df.empty:
            self._load_warnings.append(f"{source}: dataset is empty.")
            return self._empty_frame()

        missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing_columns:
            self._load_warnings.append(
                f"{source}: dataset is missing required columns: {', '.join(missing_columns)}."
            )
            return self._empty_frame()

        work = df.copy()
        self._raw_observation_count = len(work)

        work["ticker"] = work["ticker"].astype(str).str.strip().str.upper()
        parsed_dates = pd.to_datetime(work["date"], errors="coerce", utc=False)
        work["date"] = parsed_dates.dt.strftime("%Y-%m-%d")

        for col in PRICE_COLUMNS + ("volume",):
            work[col] = pd.to_numeric(work[col], errors="coerce")

        work = work.dropna(subset=["ticker", "date"])
        work = work[work["ticker"] != ""]

        # Reject non-finite and non-positive closes; other price fields may be
        # absent but must never be non-finite.
        close = work["close"].to_numpy(dtype=np.float64)
        usable = np.isfinite(close) & (close > 0)
        for col in ("open", "high", "low", "adj_close"):
            values = work[col].to_numpy(dtype=np.float64)
            non_finite = ~np.isfinite(values) & ~np.isnan(values)
            usable &= ~non_finite
            work.loc[~np.isfinite(values), col] = np.nan
        work = work[usable]

        work = work.sort_values(["ticker", "date"], kind="mergesort")
        work = work.drop_duplicates(subset=["ticker", "date"], keep="last")

        self._dropped_rows = self._raw_observation_count - len(work)
        if self._dropped_rows > 0:
            self._load_warnings.append(
                f"{source}: dropped {self._dropped_rows} unusable observation(s) "
                "(non-finite/non-positive prices, unparseable dates, or duplicates)."
            )

        work = work.reset_index(drop=True)

        for ticker, sub in work.groupby("ticker", sort=True):
            if len(sub) < MIN_OBSERVATIONS:
                logger.warning(
                    f"{ticker}: only {len(sub)} observations available; "
                    f"assets require {MIN_OBSERVATIONS}."
                )

        return work

    # ------------------------------------------------------------------
    # Provenance and freshness
    # ------------------------------------------------------------------

    def get_data_coverage(self) -> DataCoverage:
        """Explicit source, coverage, and freshness metadata for served data."""
        from config.database import get_database_url, test_connection

        df = self._load_raw_data()
        source_preference = os.environ.get("MARKET_DATA_SOURCE", "auto").strip().lower()
        db_url = get_database_url() if source_preference != "local" else ""
        db_reachable = bool(db_url) and self._source == "postgres" and test_connection()

        as_of = str(df["date"].max()) if not df.empty else None
        warnings = list(self._load_warnings)
        is_stale = False

        if as_of:
            as_of_date = pd.to_datetime(as_of).date()
            age_days = (datetime.now(timezone.utc).date() - as_of_date).days
            is_stale = age_days > self.stale_after_days
            if is_stale:
                warnings.append(
                    f"Served dataset is a historical snapshot ending {as_of} "
                    f"({age_days} days old); values are not live market prices."
                )
        else:
            warnings.append("No observations are available from any configured source.")

        return DataCoverage(
            source=self._source,  # type: ignore[arg-type]
            datasetPath=self.parquet_path if self._source == "local_parquet" else None,
            databaseConfigured=bool(db_url),
            databaseReachable=db_reachable,
            asOf=as_of,
            staleAfterDays=self.stale_after_days,
            isStale=is_stale,
            assetCount=int(df["ticker"].nunique()) if not df.empty else 0,
            observationCount=int(len(df)),
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Asset discovery
    # ------------------------------------------------------------------

    def get_supported_assets(self) -> List[AssetMetadata]:
        """Discover supported assets from validated data and compute fresh metadata."""
        if self._metadata_cache is not None:
            return self._metadata_cache

        df = self._load_raw_data()
        if df.empty:
            return []

        metadata_list = []
        tickers = sorted(df["ticker"].unique())

        for ticker in tickers:
            sub = df[df["ticker"] == ticker].sort_values("date").reset_index(drop=True)
            if sub.empty:
                continue

            catalog_info = ASSET_CATALOG.get(ticker, {
                "name": f"{ticker} Asset",
                "class": "Unknown",
                "currency": "USD",
            })

            start_date = sub["date"].iloc[0]
            end_date = sub["date"].iloc[-1]
            obs_count = len(sub)
            last_close = float(sub["close"].iloc[-1])

            # Audit checks derived from the served observations only.
            missing_bars = int(sub["close"].isna().sum())
            tail_zeros = self._count_trailing_frozen_days(sub["close"].values)
            has_adj_close = bool(sub["adj_close"].notna().any())
            adj_differs = False
            if has_adj_close:
                adj = sub["adj_close"].to_numpy(dtype=np.float64)
                raw = sub["close"].to_numpy(dtype=np.float64)
                adj_differs = bool(np.any(np.abs(adj - raw) > 1e-9))

            status = "VERIFIED"
            audit_notes: List[str] = []
            if obs_count < MIN_OBSERVATIONS:
                status = "UNVERIFIED"
                audit_notes.append(
                    f"Only {obs_count} observations; {MIN_OBSERVATIONS} required for analytics."
                )
            elif tail_zeros >= 5:
                status = "WARNING"
                audit_notes.append(
                    f"{tail_zeros} consecutive trailing identical closes detected."
                )
            audit_notes.append("Analytics use the raw `close` series, not `adj_close`.")
            if adj_differs:
                audit_notes.append(
                    "`adj_close` differs from `close`; served charts are unadjusted prices."
                )

            metadata_list.append(AssetMetadata(
                symbol=ticker,
                name=catalog_info["name"],
                assetClass=catalog_info["class"],  # type: ignore[arg-type]
                historicalStart=start_date,
                historicalEnd=end_date,
                observationCount=obs_count,
                frequency="1D (Daily Close)",
                lastClose=round(last_close, 2),
                currency=catalog_info["currency"],
                dataQualityAudit=DataQualityAudit(
                    missingBars=missing_bars,
                    splitAdjusted=has_adj_close,
                    dividendAdjusted=adj_differs,
                    verificationStatus=status,  # type: ignore[arg-type]
                    notes=audit_notes,
                ),
            ))

        self._metadata_cache = metadata_list
        return metadata_list

    def is_asset_supported(self, symbol: str) -> bool:
        """Verify if the asset is in the verified universe."""
        if not symbol:
            return False
        clean_symbol = symbol.strip().upper()
        supported = [m.symbol for m in self.get_supported_assets()]
        return clean_symbol in supported

    def get_default_asset(self) -> Optional[str]:
        """Default asset for the UI and for endpoints without an explicit symbol.

        ``DEFAULT_ASSET`` is honoured only when it is genuinely supported.
        Otherwise the first supported symbol with enough observations is used,
        so the default is never an invented ticker.
        """
        assets = self.get_supported_assets()
        if not assets:
            return None

        configured = os.environ.get("DEFAULT_ASSET", "").strip().upper()
        if configured:
            for asset in assets:
                if asset.symbol == configured:
                    return configured
            logger.warning(
                "DEFAULT_ASSET '%s' is not in the supported universe; falling back.",
                configured,
            )

        usable = [a for a in assets if a.observationCount >= MIN_OBSERVATIONS]
        candidates = usable or assets
        return sorted(candidates, key=lambda a: a.symbol)[0].symbol

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def get_historical_df(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Retrieve validated historical DataFrame for a symbol.

        Rows are chronologically sorted with duplicates removed by the loader.
        An invalid or unusable date window returns an empty frame so callers can
        raise a precise insufficiency error.
        """
        clean_symbol = symbol.strip().upper()
        if not self.is_asset_supported(clean_symbol):
            raise AssetNotFoundError(f"Asset '{clean_symbol}' is not in the verified universe.")

        df = self._load_raw_data()
        sub = df[df["ticker"] == clean_symbol].sort_values("date").reset_index(drop=True)

        if start_date:
            try:
                start_iso = pd.to_datetime(start_date, errors="raise").strftime("%Y-%m-%d")
            except Exception as exc:
                raise ValueError(f"Invalid historicalStart '{start_date}': {exc}") from exc
            sub = sub[sub["date"] >= start_iso]

        if end_date:
            try:
                end_iso = pd.to_datetime(end_date, errors="raise").strftime("%Y-%m-%d")
            except Exception as exc:
                raise ValueError(f"Invalid historicalEnd '{end_date}': {exc}") from exc
            sub = sub[sub["date"] <= end_iso]

        return sub.reset_index(drop=True)

    def get_time_series_points(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        max_points: Optional[int] = None,
    ) -> List[TimeSeriesPoint]:
        """Retrieve TimeSeriesPoint objects formatted for API responses."""
        df = self.get_historical_df(symbol, start_date=start_date, end_date=end_date)
        if df.empty:
            return []

        if max_points and len(df) > max_points:
            df = df.iloc[-max_points:].copy()

        points = []
        for _, row in df.iterrows():
            close_val = float(row["close"])
            if not np.isfinite(close_val) or close_val <= 0:
                continue

            def _opt(col: str) -> Optional[float]:
                value = row[col] if col in row else None
                if value is None or not np.isfinite(float(value)):
                    return None
                return round(float(value), 2)

            volume = row["volume"] if "volume" in row else None
            points.append(TimeSeriesPoint(
                date=str(row["date"]),
                value=round(close_val, 2),
                open=_opt("open"),
                high=_opt("high"),
                low=_opt("low"),
                close=round(close_val, 2),
                volume=float(volume) if volume is not None and np.isfinite(float(volume)) else None,
            ))
        return points

    def validate_window(self, symbol: str, lookback: int = 120) -> Tuple[pd.DataFrame, List[str]]:
        """
        Validate that symbol has at least ``lookback`` observations and check for
        frozen price tails. Returns the lookback DataFrame and any warnings.
        """
        df = self.get_historical_df(symbol)
        if len(df) < lookback:
            raise InsufficientDataError(
                f"Asset '{symbol}' has only {len(df)} historical observations; required minimum is {lookback} days."
            )

        window_df = df.iloc[-lookback:].copy().reset_index(drop=True)
        warnings: List[str] = []

        closes = window_df["close"].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(closes)) or np.any(closes <= 0):
            raise InsufficientDataError(
                f"Asset '{symbol}' window contains non-finite or non-positive prices."
            )
        if np.allclose(closes, closes[0]):
            raise InsufficientDataError(
                f"Asset '{symbol}' window has zero variance across {lookback} observations."
            )

        tail_zeros = self._count_trailing_frozen_days(closes)
        if tail_zeros >= 5:
            warnings.append(
                f"Data quality warning: Asset '{symbol}' exhibits {tail_zeros} consecutive trailing frozen/constant close prices."
            )

        return window_df, warnings

    @staticmethod
    def _count_trailing_frozen_days(prices: np.ndarray) -> int:
        """Count trailing identical prices (flat line error / frozen tail)."""
        if len(prices) < 2:
            return 0
        last_val = prices[-1]
        count = 0
        for p in reversed(prices):
            if np.isclose(p, last_val, atol=1e-6):
                count += 1
            else:
                break
        return count if count > 1 else 0


# Global singleton instance
market_data_service = MarketDataService()
