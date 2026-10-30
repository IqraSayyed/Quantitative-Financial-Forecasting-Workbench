"""Live PostgreSQL integration tests.

These run against the database configured by ``DATABASE_URL`` and are excluded
from the default run (``pytest -m database`` executes them). They verify that the
database actually exists, is reachable, holds the expected price tables with
usable data, and that portfolios persist through it.

They never modify price data. The persistence test writes one uniquely named
portfolio and deletes it in a ``finally`` block.
"""

import uuid

import pytest
from sqlalchemy import create_engine, inspect, text

from config.database import get_database_url
from schemas.portfolio import HoldingInput, PortfolioCreateRequest, PortfolioUpdateRequest
from services.portfolio_service import PortfolioService

pytestmark = pytest.mark.database

EXPECTED_TABLES = {
    "stock_prices",
    "index_prices",
    "volatility_data",
    "commodity_prices",
    "forex_prices",
}


def _database_url() -> str:
    url = get_database_url()
    if not url:
        pytest.skip(
            "DATABASE_URL is not configured. Set it to a PostgreSQL URL "
            "(postgresql+psycopg2://user:pass@host/db?sslmode=require) to run "
            "the live-database suite."
        )
    return url


@pytest.fixture(scope="module")
def engine():
    url = _database_url()
    eng = create_engine(url, future=True, pool_pre_ping=True)
    try:
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(
            f"DATABASE_URL is configured but the database is unreachable ({exc}). "
            "Start the instance or fix the connection string to run these tests."
        )
    yield eng
    eng.dispose()


def test_connection_and_schema(engine):
    with engine.connect() as conn:
        assert conn.execute(text("SELECT 1")).scalar() == 1

    tables = set(inspect(engine).get_table_names())
    missing = EXPECTED_TABLES - tables
    assert not missing, f"Missing required price tables: {sorted(missing)}"

    with engine.connect() as conn:
        for table in sorted(EXPECTED_TABLES):
            count = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            assert count and count > 0, f"{table} is empty"


def test_price_data_quality(engine):
    with engine.connect() as conn:
        duplicates = conn.execute(
            text(
                "SELECT COUNT(*) FROM ("
                "  SELECT ticker, date, COUNT(*) c FROM stock_prices"
                "  GROUP BY ticker, date HAVING COUNT(*) > 1"
                ") dup"
            )
        ).scalar()
        assert duplicates == 0

        bad_prices = conn.execute(
            text(
                "SELECT COUNT(*) FROM stock_prices "
                "WHERE close IS NULL OR close <= 0 OR high < low"
            )
        ).scalar()
        assert bad_prices == 0

        unadjusted = conn.execute(
            text("SELECT COUNT(*) FROM stock_prices WHERE adj_close IS NULL")
        ).scalar()
        assert unadjusted == 0, (
            "adj_close must be populated so corporate actions can be removed from "
            "portfolio returns"
        )

        future = conn.execute(
            text("SELECT COUNT(*) FROM stock_prices WHERE date > CURRENT_DATE")
        ).scalar()
        assert future == 0


def test_asset_universe_covers_the_predefined_portfolio(engine):
    with engine.connect() as conn:
        tickers = {
            row[0]
            for row in conn.execute(
                text("SELECT DISTINCT ticker FROM stock_prices")
            ).fetchall()
        }
        assert {"SPY", "QQQ", "GLD", "AAPL", "MSFT", "NVDA"} <= tickers

        for symbol in ("SPY", "QQQ", "GLD", "NVDA"):
            row = conn.execute(
                text(
                    "SELECT MIN(date), MAX(date), COUNT(*) FROM stock_prices "
                    "WHERE ticker = :t"
                ),
                {"t": symbol},
            ).one()
            assert row[2] > 250
            assert row[1] >= row[0]


def test_portfolio_persistence_round_trip(engine):
    service = PortfolioService()
    service.reset_for_testing(engine)

    name = f"__db_integration_{uuid.uuid4().hex[:8]}__"
    created_id = None
    try:
        summary = service.create_portfolio(
            PortfolioCreateRequest(
                name=name,
                initialCapital=12345.0,
                allocationMode="weight",
                holdings=[
                    HoldingInput(symbol="SPY", weight=0.5),
                    HoldingInput(symbol="QQQ", weight=0.5),
                ],
            )
        )
        created_id = summary.id

        # Read back through a *new* service instance: persistence, not an
        # in-process cache.
        fresh = PortfolioService()
        fresh.reset_for_testing(engine)
        loaded = fresh.get_summary(created_id)
        assert loaded.name == name
        assert loaded.initialCapital == pytest.approx(12345.0)
        assert loaded.holdingsCount == 2

        holdings = fresh.get_holdings_rows(created_id)
        assert {row["symbol"] for row in holdings} == {"SPY", "QQQ"}
        assert all(row["weight"] == pytest.approx(0.5) for row in holdings)

        renamed = fresh.update_portfolio(
            created_id, PortfolioUpdateRequest(name=f"{name}_renamed")
        )
        assert renamed.name == f"{name}_renamed"
    finally:
        if created_id is not None:
            service.delete_portfolio(created_id)
        with engine.connect() as conn:
            remaining = conn.execute(
                text("SELECT COUNT(*) FROM portfolios WHERE name LIKE :p"),
                {"p": f"__db_integration_%"},
            ).scalar()
        assert remaining == 0


def test_portfolio_tables_exist_after_use(engine):
    tables = set(inspect(engine).get_table_names())
    assert {"portfolios", "portfolio_holdings"} <= tables
