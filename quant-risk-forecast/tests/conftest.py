"""Shared fixtures for the API test suite.

Unit/integration tests run against the real FastAPI app and the verified local
Parquet dataset. They must not require PostgreSQL, external APIs, or the
production TimesFM checkpoint; unavailable production weights are reported by
the service layer and exercised separately by `live_model` tests.
"""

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
        if "/tests/api/" in normalized_path:
            item.add_marker(getattr(pytest.mark, _INTEGRATION_TESTS))
        elif "/tests/risk_engine/" in normalized_path or "/tests/services/" in normalized_path:
            item.add_marker(getattr(pytest.mark, _UNIT_TESTS))
