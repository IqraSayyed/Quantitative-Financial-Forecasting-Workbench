-- ============================================================
-- Quant Risk Forecast — Database Schema
-- ============================================================
-- All tables use UNIQUE(ticker, date) constraints so the ETL
-- pipeline can perform idempotent UPSERT operations.
-- ============================================================

-- ----------------------------------------------------------
-- 1. stock_prices — Daily OHLCV for individual equities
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
-- 3. vix_data — India VIX daily values
-- ----------------------------------------------------------
CREATE TABLE IF NOT EXISTS vix_data (
    id            SERIAL PRIMARY KEY,
    ticker        VARCHAR(20)      NOT NULL,
    date          DATE             NOT NULL,
    open          DOUBLE PRECISION,
    high          DOUBLE PRECISION,
    low           DOUBLE PRECISION,
    close         DOUBLE PRECISION,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (ticker, date)
);

-- ----------------------------------------------------------
-- 4. macro_data — Macro-economic indicators
--    (USDINR, US10Y, Gold, Crude Oil)
-- ----------------------------------------------------------
CREATE TABLE IF NOT EXISTS macro_data (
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
CREATE INDEX IF NOT EXISTS idx_stock_prices_ticker  ON stock_prices  (ticker);
CREATE INDEX IF NOT EXISTS idx_stock_prices_date    ON stock_prices  (date);
CREATE INDEX IF NOT EXISTS idx_index_prices_ticker  ON index_prices  (ticker);
CREATE INDEX IF NOT EXISTS idx_index_prices_date    ON index_prices  (date);
CREATE INDEX IF NOT EXISTS idx_vix_data_ticker      ON vix_data      (ticker);
CREATE INDEX IF NOT EXISTS idx_vix_data_date        ON vix_data      (date);
CREATE INDEX IF NOT EXISTS idx_macro_data_ticker    ON macro_data    (ticker);
CREATE INDEX IF NOT EXISTS idx_macro_data_date      ON macro_data    (date);
