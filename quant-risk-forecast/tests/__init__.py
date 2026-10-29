# Automated test suite package.
#
# This file is required: without it, pytest prepends `tests/` to sys.path and
# imports `tests/api` as a top-level package named `api`, which shadows the
# backend's own `api` package (api/health.py, api/forecast.py, ...).
