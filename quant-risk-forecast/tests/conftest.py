"""Shared fixtures for the API test suite.

Unit/integration tests run against the real FastAPI app and the verified local
Parquet dataset. They must not require PostgreSQL, external APIs, the Hugging
Face Hub, or the production TimesFM checkpoint.

Environment is pinned *before* importing the application so module-level
services see it: the local snapshot is authoritative for tests and neural
weight loading is disabled.
"""

import os
import tempfile

os.environ.setdefault("MARKET_DATA_SOURCE", "local")
os.environ["MODEL_LOADING_ENABLED"] = "false"
os.environ.pop("DEFAULT_ASSET", None)

# Portfolio storage is isolated from the configured application database so the
# suite never writes to production rows. A temporary SQLite file exercises the
# real persistence code path, including across service instances.
_PORTFOLIO_TMPDIR = tempfile.mkdtemp(prefix="qrf-portfolio-tests-")
os.environ.setdefault(
    "PORTFOLIO_DATABASE_URL",
    f"sqlite:///{os.path.join(_PORTFOLIO_TMPDIR, 'portfolios.db').replace(os.sep, '/')}",
)

import pytest
from fastapi.testclient import TestClient

from api_server import app


@pytest.fixture(scope="session")
def client():
    """FastAPI test client with lifespan events executed (startup/shutdown)."""
    with TestClient(app) as test_client:
        yield test_client


_INTEGRATION_TESTS = "integration"
_UNIT_TESTS = "unit"


def pytest_collection_modifyitems(config, items):
    """Tag suites so unit, integration, and live-model tests can be selected."""
    for item in items:
        normalized_path = item.path.as_posix()
        if "/tests/api/" in normalized_path or "/tests/integration/" in normalized_path:
            item.add_marker(getattr(pytest.mark, _INTEGRATION_TESTS))
        elif "/tests/risk_engine/" in normalized_path or "/tests/services/" in normalized_path:
            item.add_marker(getattr(pytest.mark, _UNIT_TESTS))
