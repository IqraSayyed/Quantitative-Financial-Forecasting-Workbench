-- ============================================================
-- Quant Risk Forecast — Database Schema (US Market)
-- ============================================================
-- All tables use UNIQUE(ticker, date) constraints so the ETL
-- pipeline can perform idempotent UPSERT operations.
-- ============================================================

-- ----------------------------------------------------------
-- 1. stock_prices — Daily OHLCV for US equities
-- ----------------------------------------------------------
CREATE TABLE IF NOT EXISTS stock_prices (
    id            SERIAL PRIMARY KEY,
    ticker        VARCHAR(20)      NOT NULL,
    date          DATE             NOT NULL,
    open          DOUBLE PRECISION,
    high          DOUBLE PRECISION,
    low           DOUBLE PRECISION,
    close         DOUBLE PRECISION,
    adj_close     DOUBLE PRECISION,
    volume        BIGINT,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (ticker, date)
);

-- ----------------------------------------------------------
-- 2. index_prices — Daily OHLCV for market indices
--    (S&P 500, Nasdaq-100)
-- ----------------------------------------------------------
CREATE TABLE IF NOT EXISTS index_prices (
    id            SERIAL PRIMARY KEY,
    ticker        VARCHAR(20)      NOT NULL,
    date          DATE             NOT NULL,
    open          DOUBLE PRECISION,
    high          DOUBLE PRECISION,
    low           DOUBLE PRECISION,
    close         DOUBLE PRECISION,
    adj_close     DOUBLE PRECISION,
    volume        BIGINT,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (ticker, date)
);

-- ----------------------------------------------------------
-- 3. volatility_data — Daily OHLCV for volatility indices
--    (VIX, VXN)
-- ----------------------------------------------------------
CREATE TABLE IF NOT EXISTS volatility_data (
    id            SERIAL PRIMARY KEY,
    ticker        VARCHAR(20)      NOT NULL,
    date          DATE             NOT NULL,
    open          DOUBLE PRECISION,
    high          DOUBLE PRECISION,
    low           DOUBLE PRECISION,
    close         DOUBLE PRECISION,
    adj_close     DOUBLE PRECISION,
    volume        BIGINT,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (ticker, date)
);

-- ----------------------------------------------------------
-- 4. commodity_prices — Daily OHLCV for commodity futures
--    (Gold, Silver, WTI Crude Oil, Natural Gas)
-- ----------------------------------------------------------
CREATE TABLE IF NOT EXISTS commodity_prices (
    id            SERIAL PRIMARY KEY,
    ticker        VARCHAR(20)      NOT NULL,
    date          DATE             NOT NULL,
    open          DOUBLE PRECISION,
    high          DOUBLE PRECISION,
    low           DOUBLE PRECISION,
    close         DOUBLE PRECISION,
    adj_close     DOUBLE PRECISION,
    volume        BIGINT,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (ticker, date)
);

-- ----------------------------------------------------------
-- 5. forex_prices — Daily OHLCV for currency pairs
--    (EUR/USD, USD/JPY, GBP/USD)
-- ----------------------------------------------------------
CREATE TABLE IF NOT EXISTS forex_prices (
    id            SERIAL PRIMARY KEY,
    ticker        VARCHAR(20)      NOT NULL,
    date          DATE             NOT NULL,
    open          DOUBLE PRECISION,
    high          DOUBLE PRECISION,
    low           DOUBLE PRECISION,
    close         DOUBLE PRECISION,
    adj_close     DOUBLE PRECISION,
    volume        BIGINT,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (ticker, date)
);

-- ----------------------------------------------------------
-- Indexes for query performance
-- ----------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_stock_prices_ticker      ON stock_prices      (ticker);
CREATE INDEX IF NOT EXISTS idx_stock_prices_date        ON stock_prices      (date);
CREATE INDEX IF NOT EXISTS idx_index_prices_ticker      ON index_prices      (ticker);
CREATE INDEX IF NOT EXISTS idx_index_prices_date        ON index_prices      (date);
CREATE INDEX IF NOT EXISTS idx_volatility_data_ticker   ON volatility_data   (ticker);
CREATE INDEX IF NOT EXISTS idx_volatility_data_date     ON volatility_data   (date);
CREATE INDEX IF NOT EXISTS idx_commodity_prices_ticker  ON commodity_prices  (ticker);
CREATE INDEX IF NOT EXISTS idx_commodity_prices_date    ON commodity_prices  (date);
CREATE INDEX IF NOT EXISTS idx_forex_prices_ticker      ON forex_prices      (ticker);
CREATE INDEX IF NOT EXISTS idx_forex_prices_date        ON forex_prices      (date);
